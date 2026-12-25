//! Deterministic submission capture and scripted output replay behind [`super::MockEngine`], aligned
//! with the `smg-project/bellwether#511` session-trace boundary.
//!
//! Records every ZMQ submission and abort in arrival order along with its DP rank, logical and
//! wire request IDs, `input_ids`, audio placeholder spans, tensor shapes/dtypes, `resumable` flag,
//! and optional final marker.

use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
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
            multimodal::{MmFeatureSpec, MmFieldElem, MmKwargValue},
            output::EngineCoreOutputs,
            request::{EngineCoreRequest, MmFeaturesPayload},
        },
    },
    Error, Result,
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

#[derive(Debug, Default)]
struct CaptureState {
    next_ordinal: u64,
    events: Vec<CapturedEngineEvent>,
}

/// Thread-safe, ordered capture shared across one or more [`CapturingMockEngine`] ranks.
#[derive(Debug, Default)]
pub struct SubmissionCapture {
    state: Mutex<CaptureState>,
}

impl SubmissionCapture {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&self, event: CapturedEngineEvent) {
        self.state.lock().events.push(event);
    }

    /// Snapshot all recorded events in arrival order.
    #[must_use]
    pub fn snapshot(&self) -> Vec<CapturedEngineEvent> {
        self.state.lock().events.clone()
    }

    /// Clear all recorded events without resetting the ordinal counter.
    pub fn clear(&self) {
        self.state.lock().events.clear();
    }

    /// Serialize all captured events as newline-delimited JSON.
    pub fn to_jsonl(&self) -> serde_json::Result<String> {
        let guard = self.state.lock();
        let mut out = String::new();
        for event in &guard.events {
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
        self.record_vllm_add_with_logical_id(dp_rank, req, is_final, None)
    }

    /// Record one vLLM `EngineCoreRequest` with an explicit fallback `logical_request_id` (used
    /// for resumable continuations whose flush marker omits `external_req_id`).
    pub fn record_vllm_add_with_logical_id(
        &self,
        dp_rank: u32,
        req: &EngineCoreRequest,
        is_final: Option<bool>,
        logical_request_id: Option<&str>,
    ) -> CapturedSubmission {
        let audio_spans = extract_vllm_audio_spans(req);
        let logical_request_id = logical_request_id
            .filter(|id| !id.is_empty())
            .map(str::to_owned)
            .or_else(|| req.external_req_id.clone().filter(|id| !id.is_empty()))
            .unwrap_or_else(|| req.request_id.clone());
        let mut sub = CapturedSubmission {
            submission_ordinal: 0,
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
        let mut state = self.state.lock();
        state.next_ordinal += 1;
        sub.submission_ordinal = state.next_ordinal;
        state.events.push(CapturedEngineEvent::Submit(sub.clone()));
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
        let mut sub = CapturedSubmission {
            submission_ordinal: 0,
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
        let mut state = self.state.lock();
        state.next_ordinal += 1;
        sub.submission_ordinal = state.next_ordinal;
        state.events.push(CapturedEngineEvent::Submit(sub.clone()));
        sub
    }

    /// Record an abort control for `engine`.
    pub fn record_abort(
        &self,
        engine: &str,
        dp_rank: u32,
        request_ids: Vec<String>,
    ) -> CapturedControl {
        let mut ctrl = CapturedControl {
            submission_ordinal: 0,
            engine: engine.to_string(),
            dp_rank,
            request_ids,
        };
        let mut state = self.state.lock();
        state.next_ordinal += 1;
        ctrl.submission_ordinal = state.next_ordinal;
        state.events.push(CapturedEngineEvent::Abort(ctrl.clone()));
        ctrl
    }
}

const PRIMARY_AUDIO_FEATURE_KEYS: &[&str] =
    &["input_features", "audio_features", "input_audio_features"];

fn audio_tensor_meta(spec: &MmFeatureSpec) -> (Option<Vec<u64>>, Option<String>) {
    let Some(data) = &spec.data else {
        return (None, None);
    };
    let extract = |elem: &MmFieldElem| {
        let Some(MmKwargValue::Tensor(tensor)) = &elem.data else {
            return None;
        };
        Some((
            Some(tensor.shape.iter().map(|&d| d as u64).collect()),
            Some(tensor.dtype.clone().into_owned()),
        ))
    };
    for &key in PRIMARY_AUDIO_FEATURE_KEYS {
        if let Some(meta) = data.get(key).and_then(extract) {
            return meta;
        }
    }
    for (key, elem) in data {
        if key.ends_with("_mask") || key.ends_with("_lengths") {
            continue;
        }
        if let Some(meta) = extract(elem) {
            return meta;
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
            let (feature_shape, feature_dtype) = audio_tensor_meta(spec);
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
    active_resumable_ids: HashMap<String, String>,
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
            active_resumable_ids: HashMap::new(),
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
                // (`prompt_token_ids = [0]`), preserving the utterance's logical request ID.
                let explicit_logical = req.external_req_id.as_deref().filter(|id| !id.is_empty());
                let (is_final, logical_id) = if req.resumable {
                    let logical = explicit_logical
                        .map(str::to_owned)
                        .or_else(|| self.active_resumable_ids.get(&req.request_id).cloned())
                        .unwrap_or_else(|| req.request_id.clone());
                    self.active_resumable_ids
                        .insert(req.request_id.clone(), logical.clone());
                    (Some(false), Some(logical))
                } else if let Some(stored) = self.active_resumable_ids.remove(&req.request_id) {
                    let logical = explicit_logical.map(str::to_owned).unwrap_or(stored);
                    (Some(true), Some(logical))
                } else {
                    (None, explicit_logical.map(str::to_owned))
                };
                self.capture.record_vllm_add_with_logical_id(
                    self.dp_rank,
                    req,
                    is_final,
                    logical_id.as_deref(),
                );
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
        let Some((type_frame, payload)) = frames.first().zip(frames.get(1)) else {
            return Err(Error::UnexpectedHandshakeMessage {
                message: format!("expected >=2 SGLang request frames, got {}", frames.len()),
            });
        };
        match SglangRequestType::from_frame(type_frame) {
            Some(SglangRequestType::Add) => {
                let req = decode_msgpack::<TokenizedGenerateReqInput>(payload)?;
                self.capture.record_sglang_add(self.dp_rank, &req, None);
            }
            Some(SglangRequestType::Abort) => {
                let ids = decode_msgpack::<Vec<String>>(payload)?;
                self.capture.record_abort("sglang", self.dp_rank, ids);
            }
            Some(SglangRequestType::Control) => {}
            None => {
                return Err(Error::UnexpectedHandshakeMessage {
                    message: format!(
                        "unknown SGLang request type frame {:?}",
                        type_frame.as_ref()
                    ),
                });
            }
        }
        Ok(frames)
    }
}

#[cfg(test)]
mod tests {
    use zeromq::{
        prelude::{Socket, SocketRecv, SocketSend},
        PushSocket, RouterSocket, ZmqMessage,
    };

    use super::*;
    use crate::{
        mock_engine::{IpcNamespace, MockEngineOutput},
        transport::EngineId,
    };

    #[tokio::test]
    async fn step_sglang_raw_propagates_decode_errors_and_skips_control() {
        let ns = IpcNamespace::new().unwrap();
        let input_ep = ns.input_endpoint();
        let mut router = RouterSocket::new();
        router.bind(&input_ep).await.unwrap();

        let id = EngineId::from_engine_index(0);
        let mut mock_in = super::super::redial_input(&input_ep, id.clone())
            .await
            .unwrap();
        // Send one frame so ROUTER registers the DEALER peer identity.
        mock_in.socket.send(ZmqMessage::from("hi")).await.unwrap();
        let _ = router.recv().await.unwrap();

        let capture = Arc::new(SubmissionCapture::new());
        let mut capturing = CapturingMockEngine::new(
            0,
            mock_in,
            MockEngineOutput {
                socket: PushSocket::new(),
            },
            Arc::clone(&capture),
        );

        async fn send_raw(
            router: &mut RouterSocket,
            id: &EngineId,
            type_byte: &'static [u8],
            payload: &'static [u8],
        ) {
            let mut msg = ZmqMessage::from(id.to_vec());
            msg.push_back(Bytes::from_static(type_byte));
            msg.push_back(Bytes::from_static(payload));
            router.send(msg).await.unwrap();
        }

        // Control frame is returned verbatim without recording.
        send_raw(
            &mut router,
            &id,
            &[SglangRequestType::Control as u8],
            b"\xc0",
        )
        .await;
        let frames = capturing.step_sglang_raw().await.unwrap();
        assert_eq!(frames.len(), 2);
        assert!(capture.snapshot().is_empty());

        // Malformed Add payload (not a msgpack array/struct) must error.
        send_raw(&mut router, &id, &[SglangRequestType::Add as u8], b"\x01").await;
        assert!(capturing.step_sglang_raw().await.is_err());

        // Malformed Abort payload must error.
        send_raw(&mut router, &id, &[SglangRequestType::Abort as u8], b"\x01").await;
        assert!(capturing.step_sglang_raw().await.is_err());

        // Unknown request type byte must error.
        send_raw(&mut router, &id, &[0x7f], b"\xc0").await;
        assert!(capturing.step_sglang_raw().await.is_err());
        assert!(capture.snapshot().is_empty());
    }
}
