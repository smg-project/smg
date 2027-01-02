//! vLLM EngineCore wire protocol, a clean-room port of vLLM's Apache-2.0 `vllm-engine-core-client`
//! (vllm-project/vllm, `rust/src/engine-core-client/src/protocol`). Struct shapes, field order and
//! `array_like` positional-tuple encoding are the wire contract with Python `EngineCoreProc`: do
//! not reorder fields.

pub mod logprobs;
pub mod lora;
pub mod multimodal;
pub mod output;
pub mod pooling;
pub mod request;
pub mod sampling;
pub mod stats;
pub mod structured_outputs;

use bytes::Bytes;
use tracing::warn;

use crate::{
    codec::{
        add_request_capacity, encode_msgpack, tensor::encode_with_aux_frames, FrameStr, OpaqueValue,
    },
    error::Result,
    protocol::{
        handshake::EngineCoreReadyResponse,
        vllm::{
            output::{
                decode_engine_core_outputs, decode_packed_engine_core_outputs, DpControlMessage,
                EngineCoreEventType, EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs,
            },
            request::{EngineCoreRequest, EngineCoreRequestType, UtilityCall},
            stats::SchedulerStats,
        },
        EngineBatch, EngineLoad, EngineOutput, EngineProtocol, UtilityReply, WaveEvent,
    },
};

/// vLLM V1 counts only referenced blocks in `kv_cache_usage` (unreferenced prefix-cache blocks sit
/// in the free queue), so a valid ratio is already the active one.
fn active_kv_ratio(usage: f64) -> Option<f64> {
    (0.0..=1.0)
        .contains(&usage)
        .then_some(if usage == 0.0 { 0.0 } else { usage })
}

impl From<SchedulerStats> for EngineLoad {
    fn from(stats: SchedulerStats) -> Self {
        Self {
            num_running: stats.num_running_reqs,
            num_waiting: stats.num_waiting_reqs,
            num_skipped_waiting: stats.num_skipped_waiting_reqs,
            kv_cache_usage: stats.kv_cache_usage,
            active_kv_usage: active_kv_ratio(stats.kv_cache_usage),
            ..Self::default()
        }
    }
}

impl EngineOutput for EngineCoreOutput {
    fn request_id(&self) -> &str {
        self.request_id.as_str()
    }

    fn own_request_id(&mut self, id: FrameStr) {
        self.request_id = id;
    }

    fn request_id_shared(&self) -> FrameStr {
        self.request_id.clone()
    }

    fn finished(&self) -> bool {
        EngineCoreOutput::finished(self)
    }

    fn completed_normally(&self) -> bool {
        match self.finish_reason {
            Some(
                EngineCoreFinishReason::Stop
                | EngineCoreFinishReason::Length
                | EngineCoreFinishReason::Repetition,
            ) => true,
            Some(EngineCoreFinishReason::Abort | EngineCoreFinishReason::Error) | None => false,
        }
    }

    fn generated_tokens(&self) -> bool {
        !self.new_token_ids.is_empty()
    }

    fn retains_kv_on_finish(&self) -> bool {
        self.kv_transfer_params.is_some()
    }
}

/// The engine's positional layouts, told by the release its ready response reports: how it reads
/// prompt token ids, and where it puts sample logprobs. A version naming no release keeps the list,
/// and one above 0.36 is served as 0.36.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum VllmLayout {
    #[default]
    TokenList,
    TokenArray,
    /// The array, and each batch's logprobs in its one `packed_logprobs`.
    PackedLogprobs,
}

impl VllmLayout {
    const NEWEST_READ: (u32, u32) = (0, 36);

    /// `None` for a version that names no release (a source tree reports `dev`).
    fn release(version: &str) -> Option<(u32, u32)> {
        let mut parts = version.split('.').map(str::parse::<u32>);
        match (parts.next(), parts.next()) {
            (Some(Ok(major)), Some(Ok(minor))) => Some((major, minor)),
            _ => None,
        }
    }

    fn of_release(version: &str) -> Self {
        match Self::release(version) {
            Some(release) if release >= (0, 36) => Self::PackedLogprobs,
            Some(release) if release >= (0, 34) => Self::TokenArray,
            _ => Self::TokenList,
        }
    }
}

/// The vLLM EngineCore protocol: drives [`EngineCoreRequest`] over the shared ZMQ transport and
/// decodes [`EngineCoreOutputs`] back.
pub struct VllmProtocol;

/// Whether a JSON object sets `"do_remote_prefill": true`, skipping other fields without
/// allocating a `serde_json::Value` DOM.
pub fn kv_transfer_json_has_remote_prefill(json: &str) -> bool {
    #[derive(serde::Deserialize)]
    struct RemotePrefillFlag {
        #[serde(default)]
        do_remote_prefill: bool,
    }
    json.trim_start().starts_with('{')
        && serde_json::from_str::<RemotePrefillFlag>(json).is_ok_and(|flag| flag.do_remote_prefill)
}

fn transfer_flag(request: &EngineCoreRequest, key: &str) -> bool {
    request
        .sampling_params
        .as_ref()
        .and_then(|params| params.extra_args.as_ref())
        .and_then(|args| args.get("kv_transfer_params"))
        .and_then(|params| params.get(key))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
}

fn count_preemptions(outputs: &[EngineCoreOutput]) -> u64 {
    outputs
        .iter()
        .filter_map(|output| output.events.as_deref())
        .flatten()
        .filter(|event| event.r#type == EngineCoreEventType::Preempted)
        .count() as u64
}

impl EngineProtocol for VllmProtocol {
    type Request = EngineCoreRequest;
    type Output = EngineCoreOutput;
    type Layout = VllmLayout;

    fn add_frame() -> Bytes {
        EngineCoreRequestType::Add.to_frame()
    }

    fn abort_frame() -> Bytes {
        EngineCoreRequestType::Abort.to_frame()
    }

    fn prompt_tokens(request: &Self::Request) -> u64 {
        if request.abort_immediately {
            return 0;
        }
        let len = request
            .prompt_token_ids
            .as_ref()
            .map_or(0, |ids| ids.len() as u64);
        let skips_kv = request.sampling_params.as_ref().is_some_and(|params| {
            params.prompt_logprobs.is_some() || params.skip_reading_prefix_cache == Some(true)
        });
        if transfer_flag(request, "do_remote_prefill") && !skips_kv {
            len.min(1)
        } else {
            len
        }
    }

    fn reported_every_step(_request: &Self::Request) -> bool {
        // The engine core reports every request it stepped on every step;
        // streaming is the frontend's affair and not on the request.
        true
    }

    fn retry_id_mut(request: &mut Self::Request) -> Option<&mut String> {
        Some(&mut request.request_id)
    }

    fn request_id(request: &Self::Request) -> &str {
        &request.request_id
    }

    fn data_parallel_rank(request: &Self::Request) -> Option<u32> {
        request.data_parallel_rank
    }

    fn retains_kv_on_finish(request: &Self::Request) -> bool {
        transfer_flag(request, "do_remote_decode")
    }

    fn retains_kv_on_abort(request: &Self::Request) -> bool {
        !request.abort_immediately && transfer_flag(request, "do_remote_prefill")
    }

    fn validate(request: &Self::Request) -> Result<()> {
        request.validate()
    }

    fn encode_add(request: &Self::Request, layout: &VllmLayout) -> Result<(Vec<u8>, Vec<Bytes>)> {
        let prompt_tokens = request.prompt_token_ids.as_ref().map_or(0, Vec::len);
        encode_with_aux_frames(
            &request.on_wire(*layout),
            add_request_capacity(prompt_tokens),
        )
    }

    fn read_layout(ready: &EngineCoreReadyResponse) -> VllmLayout {
        let version = ready.vllm_version.as_str();
        if VllmLayout::release(version).is_some_and(|release| release > VllmLayout::NEWEST_READ) {
            let (major, minor) = VllmLayout::NEWEST_READ;
            warn!(
                vllm_version = version,
                "the engine's vLLM release is above {major}.{minor}, the newest whose \
                 add-request and outputs this client was read against, and is served in the \
                 form of {major}.{minor}: if the release changed the add-request, the first \
                 request the engine cannot decode ends its input thread and every later request \
                 fails; if it moved an output field, no reply is read; serve it with a servicer \
                 release that knows it"
            );
        }
        VllmLayout::of_release(version)
    }

    fn encode_abort(request_id: &str) -> Result<Vec<u8>> {
        encode_msgpack(&[request_id])
    }

    fn encode_start_wave(wave: u64) -> Result<Option<(Bytes, Vec<u8>)>> {
        // Python unpacks this positionally as `new_wave, exclude_eng_index`; `nil` excludes no
        // rank, as vLLM's own DP coordinator sends.
        const NO_EXCLUDED_RANK: Option<u32> = None;
        Ok(Some((
            EngineCoreRequestType::StartDpWave.to_frame(),
            encode_msgpack(&(wave, NO_EXCLUDED_RANK))?,
        )))
    }

    fn encode_utility(
        call_id: i64,
        method: &str,
        args: &[OpaqueValue],
    ) -> Result<Option<(Bytes, Vec<u8>)>> {
        // Framed as vLLM's `AsyncMPClient._call_utility_async` sends it; this client has one output
        // socket, so `client_index` is 0.
        Ok(Some((
            EngineCoreRequestType::Utility.to_frame(),
            encode_msgpack(&UtilityCall {
                client_index: 0,
                call_id,
                method: method.to_string(),
                args: args.to_vec(),
            })?,
        )))
    }

    fn decode_batch(frames: &[Bytes], layout: &VllmLayout) -> Result<EngineBatch<Self::Output>> {
        let decoded = match layout {
            VllmLayout::PackedLogprobs => decode_packed_engine_core_outputs(frames)?,
            VllmLayout::TokenList | VllmLayout::TokenArray => decode_engine_core_outputs(frames)?,
        };
        match decoded {
            EngineCoreOutputs::RequestBatch(batch) => Ok(EngineBatch {
                engine_index: batch.engine_index,
                preemptions: count_preemptions(&batch.outputs),
                outputs: batch
                    .outputs
                    .into_iter()
                    .map(|mut output| {
                        output.batch_timestamp = Some(batch.timestamp);
                        output
                    })
                    .collect(),
                finished_request_ids: batch
                    .finished_requests
                    .map(|ids| ids.into_iter().map(FrameStr::from).collect())
                    .unwrap_or_default(),
                load: batch.scheduler_stats.map(EngineLoad::from),
                kv_transfer: batch.kv_transfer,
                cache_hits: batch.cache_hits,
                eager_step: batch.eager_step,
                wave: None,
                utility: None,
            }),
            EngineCoreOutputs::DpControl(control) => Ok(EngineBatch {
                engine_index: control.engine_index,
                wave: Some(match control.control {
                    DpControlMessage::WaveComplete(wave) => WaveEvent::Complete(wave),
                    DpControlMessage::StartWave(wave) => WaveEvent::Start(wave),
                }),
                ..EngineBatch::default()
            }),
            EngineCoreOutputs::Utility(reply) => Ok(EngineBatch {
                engine_index: reply.engine_index,
                utility: Some(UtilityReply {
                    call_id: reply.output.call_id,
                    outcome: reply.output.into_outcome(),
                }),
                ..EngineBatch::default()
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use rmpv::Value;

    use super::*;
    use crate::{
        codec::{
            decode_value, hex,
            tensor::{TensorFields, WireArrayData, TENSOR_AUX_MIN_BYTES},
        },
        mock_engine::default_ready_response,
        protocol::vllm::request::MmFeaturesPayload,
    };

    fn media_request() -> EngineCoreRequest {
        use std::collections::BTreeMap;

        use multimodal::{
            MmBatchedField, MmFeatureSpec, MmField, MmFieldElem, MmKwargValue, PlaceholderRange,
        };

        use crate::codec::tensor::WireTensor;

        let tensor = |n| WireTensor::from_raw("uint8", vec![n], vec![42; n]);
        EngineCoreRequest {
            request_id: "media".into(),
            prompt_token_ids: Some(vec![1, 2, 3]),
            mm_features: Some(
                vec![MmFeatureSpec {
                    data: Some(BTreeMap::from([(
                        "pixels".into(),
                        MmFieldElem {
                            data: Some(MmKwargValue::List(vec![
                                MmKwargValue::Tensor(tensor(4 * TENSOR_AUX_MIN_BYTES)),
                                MmKwargValue::List(vec![
                                    MmKwargValue::Tensor(tensor(255)),
                                    MmKwargValue::Int(3),
                                ]),
                            ])),
                            field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
                        },
                    )])),
                    modality: "image".into(),
                    identifier: "image-1".into(),
                    mm_position: PlaceholderRange {
                        offset: 0,
                        length: TENSOR_AUX_MIN_BYTES,
                        is_embed: Some(WireTensor::from_raw(
                            "bool",
                            vec![TENSOR_AUX_MIN_BYTES],
                            vec![1; TENSOR_AUX_MIN_BYTES],
                        )),
                    },
                    mm_hash: None,
                }]
                .into(),
            ),
            ..Default::default()
        }
    }

    #[test]
    fn typed_media_aux_frames_preserve_nested_tensors_and_masks_without_copying() {
        use crate::codec::{decode_msgpack, tensor::resolve_array_bytes};

        let request = media_request();
        let before = encode_msgpack(&request).unwrap();
        let (payload, aux) = VllmProtocol::encode_add(&request, &VllmLayout::TokenList).unwrap();
        assert_eq!(
            aux.iter().map(Bytes::len).collect::<Vec<_>>(),
            vec![4 * TENSOR_AUX_MIN_BYTES, TENSOR_AUX_MIN_BYTES]
        );
        assert!(payload.len() < 1024);
        assert_eq!(before, encode_msgpack(&request).unwrap());
        let mut pointers = Vec::new();
        request.for_each_tensor(&mut |data| {
            if let WireArrayData::RawView(bytes) = data {
                if bytes.len() >= TENSOR_AUX_MIN_BYTES {
                    pointers.push(bytes.as_ptr());
                }
            }
        });
        assert_eq!(
            pointers,
            aux.iter().map(|bytes| bytes.as_ptr()).collect::<Vec<_>>()
        );
        let mut decoded: EngineCoreRequest = decode_msgpack(&payload).unwrap();
        let mut frames = vec![Bytes::from(payload)];
        frames.extend(aux);
        decoded.for_each_tensor_mut(&mut |data| {
            *data =
                WireArrayData::RawView(resolve_array_bytes(data.clone(), "test", &frames).unwrap());
        });
        assert_eq!(decoded, request);
    }

    #[test]
    fn small_tensors_stay_inline() {
        use crate::codec::tensor::WireTensor;

        for size in [0, 255, 256, 4096, TENSOR_AUX_MIN_BYTES - 1] {
            let mut request = media_request();
            let Some(MmFeaturesPayload::Typed(features)) = &mut request.mm_features else {
                panic!()
            };
            let tensor = || WireTensor::from_raw("uint8", vec![size], vec![42; size]);
            features[0].mm_position.is_embed =
                Some(WireTensor::from_raw("bool", vec![size], vec![1; size]));
            features[0].mm_position.length = size;
            for field in features[0].data.as_mut().unwrap().values_mut() {
                field.data = Some(multimodal::MmKwargValue::List(vec![
                    multimodal::MmKwargValue::Tensor(tensor()),
                ]));
            }
            let (payload, aux) =
                VllmProtocol::encode_add(&request, &VllmLayout::TokenList).unwrap();
            assert!(aux.is_empty(), "size={size}");
            assert_eq!(payload, encode_msgpack(&request).unwrap());
        }
    }

    #[test]
    fn existing_aux_indices_and_raw_features_are_not_rebased() {
        let mut request = media_request();
        let Some(MmFeaturesPayload::Typed(features)) = &mut request.mm_features else {
            panic!()
        };
        features[0].mm_position.is_embed.as_mut().unwrap().data = WireArrayData::AuxIndex(1);
        let (payload, frames) = VllmProtocol::encode_add(&request, &VllmLayout::TokenList).unwrap();
        assert!(frames.is_empty());
        assert_eq!(payload, encode_msgpack(&request).unwrap());
        let raw = decode_value(&encode_msgpack(&request.mm_features).unwrap()).unwrap();
        request.mm_features = Some(MmFeaturesPayload::Raw(raw));
        let (payload, frames) = VllmProtocol::encode_add(&request, &VllmLayout::TokenList).unwrap();
        assert!(frames.is_empty());
        assert_eq!(payload, encode_msgpack(&request).unwrap());
    }

    #[test]
    fn text_request_wire_is_unchanged() {
        let request = EngineCoreRequest::default();
        let (payload, frames) = VllmProtocol::encode_add(&request, &VllmLayout::TokenList).unwrap();
        assert_eq!(payload, encode_msgpack(&request).unwrap());
        assert!(frames.is_empty());
    }

    #[test]
    fn scheduler_load_excludes_deferred_waiting_from_runnable_queue() {
        for (runnable, deferred) in [(0, 4), (3, 4), (3, 0), (0, 0), (u64::MAX, 1)] {
            let load = EngineLoad::from(SchedulerStats {
                num_running_reqs: 2,
                num_waiting_reqs: runnable,
                num_skipped_waiting_reqs: deferred,
                kv_cache_usage: 0.5,
            });
            assert_eq!(load.num_waiting, runnable);
            assert_eq!(load.num_skipped_waiting, deferred);
            assert_eq!(load.num_running, 2);
            assert_eq!(load.kv_cache_usage, 0.5);
            assert_eq!(load.active_kv_usage, Some(0.5));
        }
    }

    #[test]
    fn scheduler_load_populates_and_sanitizes_active_kv_usage() {
        for (raw, expected) in [(0.0, 0.0), (-0.0, 0.0), (0.25, 0.25), (1.0, 1.0)] {
            let load = EngineLoad::from(SchedulerStats {
                num_running_reqs: 1,
                kv_cache_usage: raw,
                ..Default::default()
            });
            assert_eq!(load.active_kv_usage, Some(expected));
            if expected == 0.0 {
                assert!(load.active_kv_usage.unwrap().is_sign_positive());
            }
        }
        for invalid in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -0.001,
            -1.0,
            1.001,
            1.5,
        ] {
            let load = EngineLoad::from(SchedulerStats {
                num_running_reqs: 1,
                kv_cache_usage: invalid,
                ..Default::default()
            });
            assert_eq!(
                load.active_kv_usage, None,
                "invalid kv_cache_usage={invalid} must leave active_kv_usage unset"
            );
        }
    }

    #[test]
    fn every_request_is_reported_every_step() {
        let request = EngineCoreRequest {
            request_id: "r".to_string(),
            prompt_token_ids: Some(vec![1, 2, 3]),
            ..Default::default()
        };
        assert!(VllmProtocol::reported_every_step(&request));
        assert_eq!(VllmProtocol::prompt_tokens(&request), 3);
    }

    #[test]
    fn start_wave_encodes_a_nil_excluded_rank() {
        let (frame, payload) = VllmProtocol::encode_start_wave(9).unwrap().unwrap();
        assert_eq!(frame.as_ref(), b"\x02");
        assert_eq!(
            decode_value(&payload).unwrap(),
            Value::Array(vec![Value::from(9), Value::Nil])
        );
    }

    fn ready(version: &str) -> EngineCoreReadyResponse {
        EngineCoreReadyResponse {
            vllm_version: version.to_string(),
            ..default_ready_response()
        }
    }

    /// The bytes the engine's own encoder writes for a three-token prompt on 0.34, behind the array
    /// header and the empty request id.
    #[test]
    fn a_0_34_engine_is_sent_its_prompt_as_an_int32_array() {
        let request = EngineCoreRequest {
            prompt_token_ids: Some(vec![1, 2, 3]),
            ..EngineCoreRequest::default()
        };
        let layout = VllmProtocol::read_layout(&ready("0.34.0"));
        let (payload, frames) = VllmProtocol::encode_add(&request, &layout).unwrap();
        let wire = hex("dc0015 a0 93 a33c6934 9103 c70c03 01000000 02000000 03000000");
        assert_eq!(payload[..wire.len()], wire);
        assert!(frames.is_empty());
    }

    #[test]
    fn a_release_above_0_34_connects_and_is_sent_the_array_of_0_34() {
        let request = EngineCoreRequest {
            prompt_token_ids: Some(vec![1, 2, 3]),
            ..EngineCoreRequest::default()
        };
        let as_0_34 = VllmProtocol::read_layout(&ready("0.34.0"));
        let (sent_0_34, _) = VllmProtocol::encode_add(&request, &as_0_34).unwrap();
        for version in ["0.35.0", "1.0.0"] {
            assert!(
                VllmProtocol::check_layouts(&ready(version)).is_ok(),
                "{version} connects"
            );
            let layout = VllmProtocol::read_layout(&ready(version));
            let (payload, frames) = VllmProtocol::encode_add(&request, &layout).unwrap();
            assert_eq!(payload, sent_0_34, "{version} is sent the bytes of 0.34");
            assert!(frames.is_empty(), "{version}: a short prompt goes inline");
        }
        for (version, served) in [
            ("0.31.0", VllmLayout::TokenList),
            ("0.33.2", VllmLayout::TokenList),
            ("0.34.1", VllmLayout::TokenArray),
            ("0.34.0rc1", VllmLayout::TokenArray),
            ("0.34.0.dev12+gabc", VllmLayout::TokenArray),
            ("0.35.0", VllmLayout::TokenArray),
            ("0.36.0rc1.dev845+g22b45754a", VllmLayout::PackedLogprobs),
            ("1.0.0", VllmLayout::PackedLogprobs),
            ("dev", VllmLayout::TokenList),
            ("tokenspeed-0.1.1", VllmLayout::TokenList),
            ("trtllm-1.4.0", VllmLayout::TokenList),
            ("sglang-0.5.21", VllmLayout::TokenList),
        ] {
            assert_eq!(
                VllmProtocol::read_layout(&ready(version)),
                served,
                "{version}"
            );
        }
    }

    #[test]
    fn prompt_tokens_bounds_pd_decode_and_immediate_abort() {
        use std::collections::HashMap;

        use crate::protocol::vllm::sampling::EngineCoreSamplingParams;

        let with_kv = |len: Option<usize>,
                       kv: serde_json::Value,
                       prompt_logprobs: Option<i32>,
                       skip_cache: Option<bool>,
                       abort_immediately: bool| EngineCoreRequest {
            request_id: "r".to_string(),
            prompt_token_ids: len.map(|n| vec![1; n]),
            sampling_params: Some(EngineCoreSamplingParams {
                prompt_logprobs,
                skip_reading_prefix_cache: skip_cache,
                extra_args: Some(HashMap::from([("kv_transfer_params".to_string(), kv)])),
                ..EngineCoreSamplingParams::default()
            }),
            abort_immediately,
            ..EngineCoreRequest::default()
        };

        let regular = EngineCoreRequest {
            request_id: "plain".to_string(),
            prompt_token_ids: Some(vec![1; 500]),
            ..EngineCoreRequest::default()
        };
        assert_eq!(VllmProtocol::prompt_tokens(&regular), 500);

        let prefill = with_kv(
            Some(500),
            serde_json::json!({ "do_remote_decode": true, "do_remote_prefill": false }),
            None,
            None,
            false,
        );
        assert_eq!(VllmProtocol::prompt_tokens(&prefill), 500);

        let decode = with_kv(
            Some(32_000),
            serde_json::json!({ "do_remote_prefill": true, "do_remote_decode": false }),
            None,
            None,
            false,
        );
        assert_eq!(VllmProtocol::prompt_tokens(&decode), 1);

        let empty_decode = with_kv(
            Some(0),
            serde_json::json!({ "do_remote_prefill": true }),
            None,
            None,
            false,
        );
        assert_eq!(VllmProtocol::prompt_tokens(&empty_decode), 0);

        let none_decode = with_kv(
            None,
            serde_json::json!({ "do_remote_prefill": true }),
            None,
            None,
            false,
        );
        assert_eq!(VllmProtocol::prompt_tokens(&none_decode), 0);

        let scored_decode = with_kv(
            Some(500),
            serde_json::json!({ "do_remote_prefill": true }),
            Some(0),
            None,
            false,
        );
        assert_eq!(VllmProtocol::prompt_tokens(&scored_decode), 500);

        let skip_cache_decode = with_kv(
            Some(500),
            serde_json::json!({ "do_remote_prefill": true }),
            None,
            Some(true),
            false,
        );
        assert_eq!(VllmProtocol::prompt_tokens(&skip_cache_decode), 500);

        let notice = with_kv(
            Some(500),
            serde_json::json!({ "do_remote_prefill": true }),
            None,
            None,
            true,
        );
        assert_eq!(VllmProtocol::prompt_tokens(&notice), 0);

        assert!(kv_transfer_json_has_remote_prefill(
            r#"  {"do_remote_prefill":true,"remote_block_ids":[1,2,3]}"#
        ));
        for rejected in [
            "",
            "[true]",
            "true",
            "{}",
            r#"{"do_remote_prefill":false}"#,
            r#"{"do_remote_prefill":"true"}"#,
            r#"{"do_remote_prefill":null}"#,
            r#"{"do_remote_prefill":true,"bad":"#,
            r#"{"do_remote_prefill":true} trailing"#,
        ] {
            assert!(!kv_transfer_json_has_remote_prefill(rejected), "{rejected}");
        }
    }
}
