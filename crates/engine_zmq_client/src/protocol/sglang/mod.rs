//! SGLang wire protocol.
//!
//! SGLang's scheduler speaks to its Python tokenizer manager in `msgspec`
//! structs declared `array_like=True`: each rides the wire as a positional
//! msgpack array whose element 0 is the class-name tag string, followed by
//! the fields in declaration order (`python/sglang/srt/managers/io_struct.py`).
//! Field order is the wire contract. The request here is the scheduler's own
//! [`request::TokenizedGenerateReqInput`]; the encoder emits the shortest valid prefix
//! (the required fields), since `msgspec` fills missing trailing fields from
//! their defaults, and the engine normalizes the nested
//! [`sampling::SamplingParams`] itself (sent as its API prefix for the same
//! reason). The plugin declares each struct's field order in its ready
//! response, and [`SglangProtocol::check_layouts`] compares the prefixes the
//! encoders fill against it once, at connect time: a release that moved a
//! field inside a prefix is named there, not refused request by request.
//!
//! The scheduler joins SMG's transport through the SGLang plugin that ships
//! in `smg_grpc_servicer.sglang` (no SGLang change): it dials the handshake,
//! decodes `[type_byte, payload]` requests (`ADD = 0x00`, `ABORT = 0x01`, the
//! abort payload a plain msgpack `list[str]` of request ids; an ADD may carry
//! one more frame, the request's metadata map, see [`request::RequestMeta`])
//! and answers with that plugin's [`output::BatchTokenIDSlimOutput`]: the
//! token columns a frontend that detokenizes itself needs, plus a
//! scheduler-load tail.
//!
//! The positional-array helpers (`next_field`, `expect_tag`, `drain_trailing`)
//! are shared with the TokenSpeed dialect, whose structs follow the same
//! `msgspec` convention; the slim-output decoder
//! (`output::decode_slim_batch`) with the TensorRT-LLM dialect, whose
//! engine-side shim answers with the same records.

pub mod multimodal;
pub mod output;
pub mod request;
pub mod sampling;

use bytes::Bytes;

use crate::{
    codec::{
        add_request_capacity, encode_msgpack, encode_msgpack_with_capacity,
        tensor::encode_with_aux_frames_by, OpaqueValue,
    },
    error::Result,
    protocol::{
        handshake::EngineCoreReadyResponse,
        positional::check_prefix,
        sglang::{
            multimodal::{
                DATA_ITEM_WIRE_FIELDS, MULTIMODAL_DATA_ITEM_NAME, MULTIMODAL_PROCESSOR_OUTPUT_NAME,
                VIDEO_PROCESSOR_OUTPUT_WIRE_FIELDS,
            },
            output::{decode_slim_batch, SglangOutput},
            request::{
                GenerateLayout, InLayout, RequestMeta, SglangRequest, SglangRequestType,
                EMBEDDING_WIRE_FIELDS, ENCODER_DISPATCH_ERROR_REQ_TAG,
                ENCODER_DISPATCH_ERROR_WIRE_FIELDS, TOKENIZED_EMBEDDING_REQ_INPUT_TAG,
                TOKENIZED_GENERATE_REQ_INPUT_TAG,
            },
            sampling::{SAMPLING_PARAMS_NAME, WIRE_FIELDS as SAMPLING_WIRE_FIELDS},
        },
        EngineBatch, EngineProtocol,
    },
};

/// The SGLang engine protocol: drives [`SglangRequest`]s (generation and
/// embedding) and control calls over the shared ZMQ transport and decodes the
/// plugin's tagged slim outputs back.
pub struct SglangProtocol;

/// What this wire reads off a scheduler's handshake and needs for its
/// requests: whether the plugin in the scheduler resolves a tensor sent as an
/// auxiliary frame of the request's message
/// ([`EngineCoreReadyResponse::tensor_aux_frames`]), and the field order of
/// the release's generate request. The slim outputs carry no optional columns.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SglangLayout {
    /// A tensor of [`crate::codec::tensor::TENSOR_AUX_MIN_BYTES`] or more
    /// leaves the payload as an auxiliary frame; false (a plugin that declares
    /// nothing) keeps every tensor inline, as SGLang's own encoder writes it.
    pub tensor_aux_frames: bool,
    /// The release's generate request, from the order the plugin declares,
    /// else from the version it reports.
    pub generate: GenerateLayout,
}

/// Whether the scheduler takes the encode dispatch's failure notice: its
/// plugin declares [`ENCODER_DISPATCH_ERROR_REQ_TAG`] (SGLang 0.5.20 and
/// later). One that does not, whether it declares other structs (0.5.19) or
/// none (a plugin older than the declared layouts, which decodes generate and
/// embedding requests only), has no way to learn that its encoders failed a
/// request it waits on.
pub fn takes_dispatch_notices(ready: &EngineCoreReadyResponse) -> bool {
    ready
        .positional_layouts
        .contains_key(ENCODER_DISPATCH_ERROR_REQ_TAG)
}

impl EngineProtocol for SglangProtocol {
    type Request = SglangRequest;
    type Output = SglangOutput;
    type Layout = SglangLayout;

    fn add_frame() -> Bytes {
        SglangRequestType::Add.to_frame()
    }

    fn abort_frame() -> Bytes {
        SglangRequestType::Abort.to_frame()
    }

    fn prompt_tokens(request: &Self::Request) -> u64 {
        request.input_ids().len() as u64
    }

    fn reported_every_step(request: &Self::Request) -> bool {
        match request {
            // The scheduler's `stream_output_generation` sends a request
            // that does not stream every `DEFAULT_FORCE_STREAM_INTERVAL`
            // (50) decoded tokens and at its end, and a streaming one every
            // `stream_interval` tokens: the request's own, else the server's
            // `--stream-interval` (1 unless raised). Only a streaming request
            // at an interval of one is reported every step.
            SglangRequest::Generate(request) => {
                request.stream
                    && request
                        .sampling_params
                        .stream_interval
                        .is_none_or(|interval| interval <= 1)
            }
            // One forward, one output: nothing to report in between.
            SglangRequest::Embed(_) => true,
        }
    }

    // Keep the default immutable wire id. SGLang aborts by prefix and
    // managed cancellation and external encoders also address the original id.
    fn request_id(request: &Self::Request) -> &str {
        request.rid()
    }

    fn data_parallel_rank(request: &Self::Request) -> Option<u32> {
        // Rank routing is by ZMQ identity: each scheduler rank dials in with
        // its rank as its engine index, so a request routed to a rank goes
        // out on that engine's socket, the dispatch the engine's own
        // data-parallel controller does for its frontend; the request's
        // `routed_dp_rank` slot carries the same value. Unrouted, the
        // connector picks a rank by load.
        match request {
            SglangRequest::Generate(request) => request.routed_dp_rank,
            SglangRequest::Embed(_) => None,
        }
    }

    fn validate(_request: &Self::Request) -> Result<()> {
        Ok(())
    }

    fn load_stats_cache_window() -> std::time::Duration {
        // Covers SGLang's 50 ms `LOAD_TAIL_REFRESH_S` cached load tail so a
        // cached snapshot cannot prematurely reconcile a fresh local abort.
        std::time::Duration::from_millis(60)
    }

    fn check_layouts(ready: &EngineCoreReadyResponse) -> Result<()> {
        // The plugin declares the scheduler's `__struct_fields__` of the three
        // structs this wire encodes (a tagged struct's tag, element 0, is not
        // a field); the prefixes are the slots the encoders fill. The
        // generate request's depends on the release.
        let generate = GenerateLayout::of(ready)?;
        check_prefix(
            TOKENIZED_GENERATE_REQ_INPUT_TAG,
            generate.fields(),
            &ready.positional_layouts,
        )?;
        check_prefix(
            TOKENIZED_EMBEDDING_REQ_INPUT_TAG,
            &EMBEDDING_WIRE_FIELDS,
            &ready.positional_layouts,
        )?;
        check_prefix(
            SAMPLING_PARAMS_NAME,
            &SAMPLING_WIRE_FIELDS,
            &ready.positional_layouts,
        )?;
        // The multimodal payload's structs: the processor output's prefix through
        // `im_token_id`, the data item whole; a plugin that declares them has
        // them compared too.
        check_prefix(
            MULTIMODAL_PROCESSOR_OUTPUT_NAME,
            &VIDEO_PROCESSOR_OUTPUT_WIRE_FIELDS,
            &ready.positional_layouts,
        )?;
        check_prefix(
            MULTIMODAL_DATA_ITEM_NAME,
            &DATA_ITEM_WIRE_FIELDS,
            &ready.positional_layouts,
        )?;
        // The encode dispatch's failure notice, every slot of which is
        // written ([`crate::Client::notify`] carries it under the ADD frame).
        check_prefix(
            ENCODER_DISPATCH_ERROR_REQ_TAG,
            &ENCODER_DISPATCH_ERROR_WIRE_FIELDS,
            &ready.positional_layouts,
        )
    }

    fn read_layout(ready: &EngineCoreReadyResponse) -> SglangLayout {
        SglangLayout {
            tensor_aux_frames: ready.tensor_aux_frames,
            // `check_layouts` refuses a scheduler it cannot place.
            generate: GenerateLayout::of(ready).unwrap_or_default(),
        }
    }

    fn encode_add(request: &Self::Request, layout: &SglangLayout) -> Result<(Vec<u8>, Vec<Bytes>)> {
        // A scheduler whose plugin resolves auxiliary frames is sent the
        // request's large tensors (`mm_inputs`) as frames behind the payload,
        // through the typed-tensor wires' routine: the tensor's slot carries
        // its frame's one-based index, the frame shares the tensor's storage.
        // Any other scheduler is sent every tensor inline, as SGLang's own
        // encoder writes them.
        let capacity = add_request_capacity(request.input_ids().len());
        let encode = |request: &SglangRequest| {
            encode_msgpack_with_capacity(
                &InLayout {
                    request,
                    layout: layout.generate,
                },
                capacity,
            )
        };
        let (payload, mut aux_frames) = if layout.tensor_aux_frames {
            encode_with_aux_frames_by(request, encode)?
        } else {
            (encode(request)?, Vec::new())
        };
        // The request's metadata (the caller's trace context) rides as the
        // LAST frame, behind the tensor frames: the positional array is the
        // scheduler's own struct, and the plugin reads the metadata at the
        // end of the message whenever more than the payload follows the type
        // byte, so it is written, empty, when tensor frames follow and there
        // is nothing to carry.
        let meta = match request {
            SglangRequest::Generate(request) => RequestMeta::for_request(request),
            SglangRequest::Embed(_) => None,
        };
        match meta {
            Some(meta) => aux_frames.push(Bytes::from(encode_msgpack(&meta)?)),
            None if !aux_frames.is_empty() => {
                aux_frames.push(Bytes::from(encode_msgpack(&RequestMeta::default())?));
            }
            None => {}
        }
        Ok((payload, aux_frames))
    }

    fn encode_abort(request_id: &str) -> Result<Vec<u8>> {
        encode_msgpack(&[request_id])
    }

    fn encode_start_wave(_wave: u64) -> Result<Option<(Bytes, Vec<u8>)>> {
        // No wave protocol: SGLang's ranks run independently.
        Ok(None)
    }

    fn encode_utility(
        call_id: i64,
        method: &str,
        args: &[OpaqueValue],
    ) -> Result<Option<(Bytes, Vec<u8>)>> {
        // `[engine, CONTROL, (call_id, method, args)]`: the plugin builds the
        // scheduler's own control request (`FlushCacheReqInput`,
        // `ProfileReq`) from it and answers under the call id.
        Ok(Some((
            SglangRequestType::Control.to_frame(),
            encode_msgpack(&(call_id, method, args))?,
        )))
    }

    fn decode_batch(frames: &[Bytes], _layout: &SglangLayout) -> Result<EngineBatch<Self::Output>> {
        decode_slim_batch(frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        codec::decode_msgpack,
        mock_engine::default_ready_response,
        protocol::{
            sglang::{
                output::{
                    BatchEmbeddingSlimOutput, BatchTokenIDSlimOutput, ControlReplySlim, MatchedStop,
                },
                request::TokenizedGenerateReqInput,
                sampling::SamplingParams,
            },
            EngineLoad,
        },
    };

    fn slim_batch() -> BatchTokenIDSlimOutput {
        BatchTokenIDSlimOutput {
            rids: vec!["a".into(), "b".into()],
            output_ids: vec![vec![10], vec![20, 21]],
            finished_reasons: vec![String::new(), "stop".into()],
            finished_messages: vec![None, None],
            finished_matched: vec![None, Some(MatchedStop::TokenId(42))],
            prompt_tokens: vec![3, 4],
            completion_tokens: vec![1, 2],
            cached_tokens: vec![0, 1],
            output_token_logprobs_val: vec![vec![], vec![-0.5, -0.25]],
            output_token_logprobs_idx: vec![vec![], vec![20, 21]],
            engine_index: 1,
            num_running: 2,
            num_waiting: 3,
            kv_used_tokens: 40,
            kv_total_tokens: 400,
            finished_status: vec![None, None],
            ..Default::default()
        }
    }

    /// Which requests the engine reports every step, for the silence count:
    /// a streaming generation at an interval of one (the request's own, or
    /// the server's default when unset) and an embedding; a generation that
    /// does not stream, or streams every so many tokens, is reported at
    /// intervals. Every prompt counts as pending prefill.
    #[test]
    fn a_streaming_generation_at_interval_one_or_an_embedding_is_reported_every_step() {
        use crate::protocol::sglang::{
            request::{TokenizedEmbeddingReqInput, TokenizedGenerateReqInput},
            sampling::SamplingParams,
        };
        let generate = |stream: bool, stream_interval: Option<u32>| {
            SglangRequest::Generate(TokenizedGenerateReqInput {
                input_ids: vec![1, 2, 3],
                stream,
                sampling_params: SamplingParams {
                    stream_interval,
                    ..SamplingParams::default()
                },
                ..TokenizedGenerateReqInput::default()
            })
        };
        assert!(SglangProtocol::reported_every_step(&generate(true, None)));
        assert!(SglangProtocol::reported_every_step(&generate(
            true,
            Some(1)
        )));
        assert!(!SglangProtocol::reported_every_step(&generate(
            true,
            Some(8)
        )));
        assert!(!SglangProtocol::reported_every_step(&generate(false, None)));
        assert!(!SglangProtocol::reported_every_step(&generate(
            false,
            Some(1)
        )));
        let embed = SglangRequest::Embed(TokenizedEmbeddingReqInput {
            input_ids: vec![1, 2],
            ..TokenizedEmbeddingReqInput::default()
        });
        assert!(SglangProtocol::reported_every_step(&embed));
        assert_eq!(SglangProtocol::prompt_tokens(&generate(false, None)), 3);
        assert_eq!(SglangProtocol::prompt_tokens(&embed), 2);
    }

    #[test]
    fn decode_batch_maps_outputs_finished_ids_and_load() {
        let frames = vec![Bytes::from(encode_msgpack(&slim_batch()).unwrap())];
        let decoded = SglangProtocol::decode_batch(&frames, &SglangLayout::default()).unwrap();
        assert_eq!(decoded.outputs.len(), 2);
        assert_eq!(decoded.finished_request_ids, vec!["b".to_string()]);
        assert_eq!(decoded.engine_index, 1);
        assert_eq!(
            decoded.load,
            Some(EngineLoad {
                num_running: 2,
                num_waiting: 3,
                kv_cache_usage: 0.1,
                ..EngineLoad::default()
            })
        );
        assert_eq!(
            decoded.outputs[1].matched_stop,
            Some(MatchedStop::TokenId(42))
        );
    }

    #[test]
    fn decode_batch_tolerates_aux_frames() {
        let frames = vec![
            Bytes::from(encode_msgpack(&slim_batch()).unwrap()),
            Bytes::from_static(b"aux"),
        ];
        let decoded = SglangProtocol::decode_batch(&frames, &SglangLayout::default()).unwrap();
        assert_eq!(decoded.outputs.len(), 2);
    }

    #[test]
    fn decode_batch_reports_no_load_without_a_capacity() {
        let batch = BatchTokenIDSlimOutput {
            kv_total_tokens: 0,
            ..slim_batch()
        };
        let frames = vec![Bytes::from(encode_msgpack(&batch).unwrap())];
        assert!(
            SglangProtocol::decode_batch(&frames, &SglangLayout::default())
                .unwrap()
                .load
                .is_none()
        );
    }

    #[test]
    fn control_calls_ride_the_control_frame_as_a_positional_triple() {
        let (frame, payload) =
            SglangProtocol::encode_utility(7, "flush_cache", &[OpaqueValue::F64(1.5)])
                .unwrap()
                .expect("SGLang has control calls");
        assert_eq!(frame.as_ref(), b"\x02");
        let decoded: (i64, String, Vec<OpaqueValue>) = decode_msgpack(&payload).unwrap();
        assert_eq!(
            decoded,
            (7, "flush_cache".to_string(), vec![OpaqueValue::F64(1.5)])
        );
    }

    #[test]
    fn decode_batch_routes_control_replies_and_embeddings() {
        let reply = ControlReplySlim {
            call_id: 9,
            success: false,
            message: Some("busy".into()),
            engine_index: 1,
        };
        let frames = vec![Bytes::from(encode_msgpack(&reply).unwrap())];
        let batch = SglangProtocol::decode_batch(&frames, &SglangLayout::default()).unwrap();
        assert!(batch.outputs.is_empty() && batch.load.is_none());
        let utility = batch.utility.expect("a utility reply");
        assert_eq!(utility.call_id, 9);
        let map = utility.outcome.unwrap();
        assert_eq!(
            map.as_map().unwrap()[0],
            (OpaqueValue::from("success"), OpaqueValue::Boolean(false))
        );
        let embeddings = BatchEmbeddingSlimOutput {
            rids: vec!["e1".into()],
            embeddings: vec![vec![0.5]],
            prompt_tokens: vec![2],
            cached_tokens: vec![0],
            finished_reasons: vec!["stop".into()],
            finished_messages: vec![None],
            finished_status: vec![None],
            engine_index: 0,
            num_running: 1,
            num_waiting: 0,
            kv_used_tokens: 10,
            kv_total_tokens: 100,
        };
        let frames = vec![Bytes::from(encode_msgpack(&embeddings).unwrap())];
        let batch = SglangProtocol::decode_batch(&frames, &SglangLayout::default()).unwrap();
        assert_eq!(batch.finished_request_ids, vec!["e1".to_string()]);
        assert_eq!(batch.outputs[0].embedding, Some(vec![0.5]));
        assert!(batch.load.is_some());
    }

    /// The handshake check against the field order each recorded release
    /// declares, and against releases that moved a field inside a prefix.
    #[test]
    fn check_layouts_accepts_the_recorded_releases_and_names_a_moved_field() {
        use std::collections::BTreeMap;

        use crate::protocol::sglang::{
            request::recorded as request, sampling::recorded as sampling,
        };
        let names = |fields: &[&str]| fields.iter().map(|f| f.to_string()).collect::<Vec<_>>();
        let ready = |params: &[&str], generate: &[&str], embed: &[&str]| EngineCoreReadyResponse {
            positional_layouts: BTreeMap::from([
                (SAMPLING_PARAMS_NAME.to_string(), names(params)),
                (
                    TOKENIZED_GENERATE_REQ_INPUT_TAG.to_string(),
                    names(generate),
                ),
                (TOKENIZED_EMBEDDING_REQ_INPUT_TAG.to_string(), names(embed)),
            ]),
            ..release_ready("0.5.22", &[])
        };
        assert!(
            SglangProtocol::check_layouts(&release_ready("0.5.22", &[])).is_ok(),
            "an engine that declares no field order"
        );
        assert!(SglangProtocol::check_layouts(&ready(
            &sampling::SAMPLING_FIELDS_0_5_21,
            &request::GENERATE_FIELDS_0_5_21,
            &request::EMBEDDING_FIELDS_0_5_21,
        ))
        .is_ok());
        assert!(SglangProtocol::check_layouts(&ready(
            &sampling::SAMPLING_FIELDS_0_5_22,
            &request::GENERATE_FIELDS_0_5_22,
            &request::EMBEDDING_FIELDS_0_5_22,
        ))
        .is_ok());
        // A release that put its new sampling field before `custom_params`.
        let mut moved = sampling::SAMPLING_FIELDS_0_5_22.to_vec();
        moved.swap(25, 26);
        let error = SglangProtocol::check_layouts(&ready(
            &moved,
            &request::GENERATE_FIELDS_0_5_22,
            &request::EMBEDDING_FIELDS_0_5_22,
        ))
        .unwrap_err()
        .to_string();
        assert!(
            error.contains(
                "`SamplingParams` field 25 is `custom_params` on this side and `watermark` on \
                 the engine's"
            ),
            "{error}"
        );
        // A release that inserted a request field before `lora_id`.
        let mut generate = request::GENERATE_FIELDS_0_5_22.to_vec();
        generate.insert(21, "session_rank");
        let error = SglangProtocol::check_layouts(&ready(
            &sampling::SAMPLING_FIELDS_0_5_22,
            &generate,
            &request::EMBEDDING_FIELDS_0_5_22,
        ))
        .unwrap_err()
        .to_string();
        assert!(
            error.contains(
                "`TokenizedGenerateReqInput` field 21 is `lora_id` on this side and \
                 `session_rank` on the engine's"
            ),
            "{error}"
        );
    }

    /// The multimodal structs at the handshake: the processor output is
    /// compared as the prefix this side sends (a field a release adds after
    /// `video_token_id` passes), the data item whole; a field moved or inserted
    /// inside what is sent is refused by name.
    #[test]
    fn check_layouts_reads_the_multimodal_structs_as_sent() {
        use std::collections::BTreeMap;

        use crate::protocol::sglang::multimodal::recorded as multimodal;
        let names = |fields: &[&str]| fields.iter().map(|f| f.to_string()).collect::<Vec<_>>();
        let ready = |output: &[&str], item: &[&str]| EngineCoreReadyResponse {
            positional_layouts: BTreeMap::from([
                (MULTIMODAL_PROCESSOR_OUTPUT_NAME.to_string(), names(output)),
                (MULTIMODAL_DATA_ITEM_NAME.to_string(), names(item)),
            ]),
            ..release_ready("0.5.22", &[])
        };
        let output = multimodal::PROCESSOR_OUTPUT_FIELDS_0_5_22;
        let item = multimodal::DATA_ITEM_FIELDS_0_5_22;
        assert!(SglangProtocol::check_layouts(&ready(&output, &item)).is_ok());
        // A release that adds a token id after `video_token_id`: past the prefix.
        let mut appended = output.to_vec();
        appended.insert(9, "video_start_id");
        assert!(SglangProtocol::check_layouts(&ready(&appended, &item)).is_ok());
        let mut moved_video = output.to_vec();
        moved_video.swap(8, 9);
        assert!(SglangProtocol::check_layouts(&ready(&moved_video, &item)).is_err());
        // A release that put a field before `input_ids`: inside the prefix.
        let mut inserted = output.to_vec();
        inserted.insert(1, "input_embeds");
        let error = SglangProtocol::check_layouts(&ready(&inserted, &item))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(
                "`MultimodalProcessorOutput` field 1 is `input_ids` on this side and \
                 `input_embeds` on the engine's"
            ),
            "{error}"
        );
        // A release that moved the item's feature.
        let mut moved = item.to_vec();
        moved.swap(5, 6);
        let error = SglangProtocol::check_layouts(&ready(&output, &moved))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(
                "`MultimodalDataItem` field 5 is `feature` on this side and \
                 `precomputed_embeddings` on the engine's"
            ),
            "{error}"
        );
    }

    #[test]
    fn request_type_frames_and_abort_payload_match_the_plugin() {
        assert_eq!(SglangProtocol::add_frame().as_ref(), b"\x00");
        assert_eq!(SglangProtocol::abort_frame().as_ref(), b"\x01");
        let payload = SglangProtocol::encode_abort("req-1").unwrap();
        let decoded: Vec<String> = decode_msgpack(&payload).unwrap();
        assert_eq!(decoded, vec!["req-1".to_string()]);
    }

    /// Construct a native multimodal request to verify positional MessagePack compatibility.
    fn media_request(feature_bytes: usize) -> TokenizedGenerateReqInput {
        use crate::protocol::sglang::multimodal::{
            SglangWireMmInputs, SglangWireMmItem, SglangWireModality, SglangWireTensor,
        };
        let grid: Vec<u8> = [1i64, 2, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
        TokenizedGenerateReqInput {
            rid: "mm".into(),
            input_ids: vec![1, 7, 7, 7, 2],
            mm_inputs: Some(SglangWireMmInputs {
                mm_items: vec![SglangWireMmItem {
                    modality: SglangWireModality::Image,
                    hash: None,
                    offsets: Some(vec![(1, 3)]),
                    feature: Some(
                        SglangWireTensor::new(
                            "uint8",
                            vec![feature_bytes as u64],
                            Bytes::from(vec![9u8; feature_bytes]),
                        )
                        .unwrap(),
                    ),
                    model_specific_data: std::collections::BTreeMap::from([(
                        "image_grid_thw".to_string(),
                        SglangWireTensor::new("int64", vec![1, 3], Bytes::from(grid)).unwrap(),
                    )]),
                }],
                im_token_id: Some(7),
                video_token_id: None,
            }),
            ..TokenizedGenerateReqInput::default()
        }
    }

    /// On a scheduler whose plugin resolves auxiliary frames, a tensor of the
    /// frame bar or more leaves the payload as a frame behind it, sharing the
    /// request's bytes, addressed one-based from its slot; the small tensors
    /// stay inline; the metadata frame comes LAST, empty when the request
    /// carries no trace context, the context otherwise; the request itself
    /// is untouched.
    #[test]
    fn large_tensors_ride_as_frames_behind_the_payload_with_the_metadata_last() {
        use crate::{
            codec::{
                decode_msgpack,
                tensor::{WireArrayData, TENSOR_AUX_MIN_BYTES},
            },
            protocol::sglang::request::RequestMeta,
        };
        let resolving = SglangLayout {
            tensor_aux_frames: true,
            ..SglangLayout::default()
        };
        let request = media_request(TENSOR_AUX_MIN_BYTES);
        let inline = encode_msgpack(&request).unwrap();
        let pixel_ptr = request.mm_inputs.as_ref().unwrap().mm_items[0]
            .feature
            .as_ref()
            .unwrap()
            .data
            .as_raw_view()
            .unwrap()
            .as_ptr();
        let (payload, aux) =
            SglangProtocol::encode_add(&SglangRequest::Generate(request.clone()), &resolving)
                .unwrap();
        assert_eq!(aux.len(), 2, "the pixel frame, then the metadata frame");
        assert_eq!(aux[0].len(), TENSOR_AUX_MIN_BYTES);
        assert_eq!(
            aux[0].as_ptr(),
            pixel_ptr,
            "the frame shares the request's bytes"
        );
        assert_eq!(aux[1].as_ref(), b"\x80", "an empty metadata map");
        assert!(payload.len() < 256, "{} bytes", payload.len());
        let decoded: TokenizedGenerateReqInput = decode_msgpack(&payload).unwrap();
        let item = &decoded.mm_inputs.as_ref().unwrap().mm_items[0];
        assert_eq!(
            item.feature.as_ref().unwrap().data,
            WireArrayData::AuxIndex(1),
            "the slot addresses the first frame behind the payload"
        );
        assert_eq!(
            item.model_specific_data["image_grid_thw"],
            request.mm_inputs.as_ref().unwrap().mm_items[0].model_specific_data["image_grid_thw"],
            "the grid stays inline"
        );
        assert_eq!(
            encode_msgpack(&request).unwrap(),
            inline,
            "the request is untouched"
        );

        // With a trace context the metadata frame carries it, still last.
        let traced = TokenizedGenerateReqInput {
            trace_headers: Some(std::collections::BTreeMap::from([(
                "traceparent".to_string(),
                "00-aa-bb-01".to_string(),
            )])),
            ..request.clone()
        };
        let (traced_payload, aux) =
            SglangProtocol::encode_add(&SglangRequest::Generate(traced), &resolving).unwrap();
        assert_eq!(traced_payload, payload);
        assert_eq!(aux.len(), 2);
        let meta: RequestMeta = decode_msgpack(&aux[1]).unwrap();
        assert_eq!(meta.trace_headers.unwrap()["traceparent"], "00-aa-bb-01");

        // Under the bar every tensor stays inline and nothing follows the
        // payload: the one-frame message of a text request.
        let small = media_request(TENSOR_AUX_MIN_BYTES - 1);
        let (payload, aux) =
            SglangProtocol::encode_add(&SglangRequest::Generate(small.clone()), &resolving)
                .unwrap();
        assert!(aux.is_empty());
        assert_eq!(payload, encode_msgpack(&small).unwrap());
    }

    /// A scheduler that declares nothing (an older plugin) is sent every
    /// tensor inline, as SGLang's own encoder writes it, whatever its size;
    /// the metadata frame rides as before, only with a trace context.
    #[test]
    fn a_scheduler_that_declares_no_frames_is_sent_every_tensor_inline() {
        use crate::codec::tensor::TENSOR_AUX_MIN_BYTES;
        let request = media_request(4 * TENSOR_AUX_MIN_BYTES);
        let (payload, aux) = SglangProtocol::encode_add(
            &SglangRequest::Generate(request.clone()),
            &SglangLayout::default(),
        )
        .unwrap();
        assert!(aux.is_empty());
        assert_eq!(payload, encode_msgpack(&request).unwrap());
        assert!(payload.len() > 4 * TENSOR_AUX_MIN_BYTES);
        let ready = EngineCoreReadyResponse {
            tensor_aux_frames: true,
            ..default_ready_response()
        };
        assert_eq!(
            SglangProtocol::read_layout(&ready),
            SglangLayout {
                tensor_aux_frames: true,
                ..SglangLayout::default()
            }
        );
        assert_eq!(
            SglangProtocol::read_layout(&default_ready_response()),
            SglangLayout::default()
        );
    }

    /// Golden bytes from SGLang's msgspec encoder (`msgspec.msgpack.Encoder(
    /// enc_hook=sglang.srt.utils.msgpack_utils.enc_hook)`), one per release,
    /// for [`partitioned_request`].
    const GOLDEN_0_5_19: &str = "dc002db9546f6b656e697a656447656e6572617465526571496e707574a27231c0c0c71e0100000002a171010000000000000002000000000000000300000000000000c0c0c0dc001f0891a3454e44c0c0cb3fe0000000000000cb3ff000000000000028cb0000000000000000cb0000000000000000cb0000000000000000cb3ff00000000000000001c0a27b7dc0c0c0c2c3c3c2c0c003c091a3454e44c00000c2c2ff00c0c3c2c2c3c200c2c0c0a56c6f726137c0c0a168094dc0c001c0c0c3c0a2656bc2c2c2c0c0c0c0c0a473616c74";
    const GOLDEN_0_5_20: &str = "dc002db9546f6b656e697a656447656e6572617465526571496e707574a27231c0c0c71e0100000002a171010000000000000002000000000000000300000000000000c0c0c0dc00200891a3454e44c0c0cb3fe0000000000000cb3ff000000000000028cb0000000000000000cb0000000000000000cb0000000000000000cb3ff00000000000000001c0a27b7dc0c0c0c2c3c3c2c0c003c091a3454e44c00000c2c2c2ff00c0c3c2c2c3c200c2c0c0a56c6f726137c0c0a168094dc0c001c0c0c3c0a2656bc2c2c2c0c0c0c0c0a473616c74";
    const GOLDEN_0_5_21: &str = "dc0031b9546f6b656e697a656447656e6572617465526571496e707574a27231c0c0c71e0100000002a171010000000000000002000000000000000300000000000000c0c0c0dc00200891a3454e44c0c0cb3fe0000000000000cb3ff000000000000028cb0000000000000000cb0000000000000000cb0000000000000000cb3ff00000000000000001c0a27b7dc0c0c0c2c3c3c2c0c003c091a3454e44c00000c2c2c2ff00c0c3c2c2c3c200c2c0c0a56c6f726137c0c0a168094dc0c001c0c0c3c0a2656bc2c2c2c0c0c0c0c0c0a473616c74c0c2a873656c6563746564";

    /// The extended request with a cache partition the golden bytes encode.
    fn partitioned_request() -> TokenizedGenerateReqInput {
        TokenizedGenerateReqInput {
            rid: "r1".into(),
            input_ids: vec![1, 2, 3],
            sampling_params: SamplingParams {
                max_new_tokens: Some(8),
                stop: Some(vec!["END".into()]),
                temperature: 0.5,
                top_k: 40,
                json_schema: Some("{}".into()),
                sampling_seed: Some(3),
                ..SamplingParams::default()
            },
            stream: true,
            return_hidden_states: true,
            lora_id: Some("lora7".into()),
            bootstrap_host: Some("h".into()),
            bootstrap_port: Some(9),
            bootstrap_room: Some(77),
            routed_dp_rank: Some(1),
            require_reasoning: true,
            extra_key: Some("ek".into()),
            cache_salt: Some("salt".into()),
            ..TokenizedGenerateReqInput::default()
        }
    }

    /// The ready response of a release's plugin: its version and its
    /// generate request's field order (none declared when empty).
    fn release_ready(version: &str, generate: &[&str]) -> EngineCoreReadyResponse {
        EngineCoreReadyResponse {
            vllm_version: format!("sglang-{version}"),
            positional_layouts: std::collections::BTreeMap::from_iter((!generate.is_empty()).then(
                || {
                    (
                        TOKENIZED_GENERATE_REQ_INPUT_TAG.to_string(),
                        generate.iter().map(|field| field.to_string()).collect(),
                    )
                },
            )),
            ..default_ready_response()
        }
    }

    /// Declares what a plugin of SGLang 0.5.19 or later declares besides the
    /// generate request, so the handshake compares every struct this wire
    /// sends: the release's own embedding order, and the part of 0.5.21's
    /// other orders that 0.5.19 and 0.5.20 share (26 sampling slots, 9
    /// processor output slots, the whole data item).
    fn declare_the_other_structs(ready: &mut EngineCoreReadyResponse, embedding: &[&str]) {
        use crate::protocol::sglang::{
            multimodal::recorded as multimodal, sampling::recorded as sampling,
        };
        let names = |fields: &[&str]| fields.iter().map(|f| f.to_string()).collect::<Vec<_>>();
        ready.positional_layouts.extend([
            (
                SAMPLING_PARAMS_NAME.to_string(),
                names(&sampling::SAMPLING_FIELDS_0_5_21[..26]),
            ),
            (
                TOKENIZED_EMBEDDING_REQ_INPUT_TAG.to_string(),
                names(embedding),
            ),
            (
                MULTIMODAL_PROCESSOR_OUTPUT_NAME.to_string(),
                names(&multimodal::PROCESSOR_OUTPUT_FIELDS_0_5_22[..9]),
            ),
            (
                MULTIMODAL_DATA_ITEM_NAME.to_string(),
                names(&multimodal::DATA_ITEM_FIELDS_0_5_22),
            ),
        ]);
    }

    /// SMG's array equals the release's own through `cache_salt`, element by
    /// element: the token ids (element 4) are the release's array extension
    /// there, and the sampling params (element 8) are compared through the
    /// prefix SMG sends.
    fn assert_same_request(ours: &[u8], golden: &str) {
        let ours: Vec<rmpv::Value> = decode_msgpack(ours).unwrap();
        let golden: Vec<rmpv::Value> = decode_msgpack(&crate::codec::hex(golden)).unwrap();
        let through_cache_salt = golden
            .iter()
            .rposition(|value| value.as_str() == Some("salt"))
            .unwrap();
        assert_eq!(ours.len(), through_cache_salt + 1, "the array's length");
        for (index, (ours, golden)) in ours.iter().zip(&golden).enumerate() {
            match index {
                4 => {}
                8 => assert_eq!(
                    ours.as_array().unwrap()[..],
                    golden.as_array().unwrap()[..SAMPLING_WIRE_FIELDS.len()],
                    "sampling_params at 8"
                ),
                _ => assert_eq!(ours, golden, "element {index}"),
            }
        }
    }

    /// SGLang 0.5.20 is sent a cache partition as its own encoder writes it.
    #[test]
    fn a_cache_partition_for_0_5_20_is_the_releases_own_array() {
        let ready = EngineCoreReadyResponse {
            vllm_version: "sglang-0.5.20".to_string(),
            ..default_ready_response()
        };
        let (payload, _) = SglangProtocol::encode_add(
            &SglangRequest::Generate(partitioned_request()),
            &SglangProtocol::read_layout(&ready),
        )
        .unwrap();
        assert_same_request(&payload, GOLDEN_0_5_20);
    }

    /// Each release from 0.5.19 to 0.5.23 passes the handshake check, and a
    /// cache partition reaches the slot that release reads `cache_salt` from.
    #[test]
    fn each_supported_release_is_sent_the_cache_partition_at_its_own_slots() {
        use crate::protocol::sglang::request::recorded;
        for (version, fields, embedding, golden) in [
            (
                "0.5.19",
                &recorded::GENERATE_FIELDS_0_5_19[..],
                &recorded::EMBEDDING_FIELDS_0_5_19[..],
                GOLDEN_0_5_19,
            ),
            (
                "0.5.20",
                &recorded::GENERATE_FIELDS_0_5_20[..],
                &recorded::EMBEDDING_FIELDS_0_5_19[..],
                GOLDEN_0_5_20,
            ),
            (
                "0.5.21",
                &recorded::GENERATE_FIELDS_0_5_21[..],
                &recorded::EMBEDDING_FIELDS_0_5_21[..],
                GOLDEN_0_5_21,
            ),
            (
                "0.5.22",
                &recorded::GENERATE_FIELDS_0_5_22[..],
                &recorded::EMBEDDING_FIELDS_0_5_22[..],
                GOLDEN_0_5_21,
            ),
            (
                "0.5.23",
                &recorded::GENERATE_FIELDS_0_5_23[..],
                &recorded::EMBEDDING_FIELDS_0_5_22[..],
                GOLDEN_0_5_21,
            ),
        ] {
            let mut ready = release_ready(version, fields);
            declare_the_other_structs(&mut ready, embedding);
            assert!(SglangProtocol::check_layouts(&ready).is_ok(), "{version}");
            let (payload, _) = SglangProtocol::encode_add(
                &SglangRequest::Generate(partitioned_request()),
                &SglangProtocol::read_layout(&ready),
            )
            .unwrap();
            let array: Vec<rmpv::Value> = decode_msgpack(&payload).unwrap();
            let slot = 1 + fields.iter().position(|f| *f == "cache_salt").unwrap();
            assert_eq!(array[slot].as_str(), Some("salt"), "{version}");
            assert_same_request(&payload, golden);
        }
    }

    /// A release suffix is ignored, and the other forms are the same bytes
    /// on every release.
    #[test]
    fn a_release_suffix_is_ignored_and_the_shorter_forms_do_not_move() {
        for version in ["0.5.20.post1", "0.5.20rc1"] {
            assert_eq!(
                SglangProtocol::read_layout(&release_ready(version, &[])).generate,
                GenerateLayout::Before0_5_21,
                "{version}"
            );
        }
        let mut request = partitioned_request();
        request.extra_key = None;
        request.cache_salt = None;
        let encode = |version| {
            SglangProtocol::encode_add(
                &SglangRequest::Generate(request.clone()),
                &SglangProtocol::read_layout(&release_ready(version, &[])),
            )
            .unwrap()
        };
        assert_eq!(encode("0.5.19"), encode("0.5.21"));
    }

    /// A plugin that declares no generate order is placed by its version: a
    /// release before 0.5.19, or a version that is not one, is refused at
    /// connect with the supported releases named.
    #[test]
    fn a_release_before_0_5_19_is_refused_at_connect() {
        for reported in [
            "sglang-0.5.18",
            "sglang-0.4.9",
            "sglang-",
            "0.5.21",
            "garbage",
        ] {
            let error = SglangProtocol::check_layouts(&EngineCoreReadyResponse {
                vllm_version: reported.to_string(),
                ..default_ready_response()
            })
            .unwrap_err()
            .to_string();
            assert!(error.contains("SGLang 0.5.19 or later"), "{error}");
            assert!(error.contains(reported), "{error}");
        }
    }

    /// A declared order that a release newer than it fits wins over the
    /// version: 0.5.24 reporting 0.5.19's order is sent 0.5.19's layout.
    #[test]
    fn a_declared_order_wins_over_a_recognized_release() {
        use crate::protocol::sglang::request::recorded;
        let ready = release_ready("0.5.24", &recorded::GENERATE_FIELDS_0_5_19);
        assert!(SglangProtocol::check_layouts(&ready).is_ok());
        assert_eq!(
            SglangProtocol::read_layout(&ready).generate,
            GenerateLayout::Before0_5_21
        );
    }

    /// A release after 0.5.23 is sent the current layout and checked by the
    /// order its plugin declares: it connects while that order keeps SMG's
    /// slots, and is refused by name once a field moved.
    #[test]
    fn a_later_release_is_checked_by_its_declared_order() {
        use crate::protocol::sglang::request::recorded;
        for version in ["0.5.24", "1.0.0"] {
            let ready = release_ready(version, &recorded::GENERATE_FIELDS_0_5_23);
            assert!(SglangProtocol::check_layouts(&ready).is_ok(), "{version}");
            assert_eq!(
                SglangProtocol::read_layout(&ready).generate,
                GenerateLayout::From0_5_21
            );
            let mut moved = recorded::GENERATE_FIELDS_0_5_23.to_vec();
            moved.swap(21, 22);
            let error = SglangProtocol::check_layouts(&release_ready(version, &moved))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("`TokenizedGenerateReqInput` field 21"),
                "{error}"
            );
        }
    }

    /// A version that cannot be placed (`sglang-unknown`, the plugin's word
    /// when the release has no version module; `0.0.0.dev0`, a source build's)
    /// connects by the order the plugin declares, so a 0.5.20 scheduler reads
    /// its salt. With no order declared it is refused; an order that fits
    /// neither layout is refused by name.
    #[test]
    fn an_unplaced_version_is_placed_by_the_declared_order() {
        use crate::protocol::sglang::request::recorded;
        for version in ["unknown", "0.0.0.dev0"] {
            for (declared, layout) in [
                (
                    &recorded::GENERATE_FIELDS_0_5_19[..],
                    GenerateLayout::Before0_5_21,
                ),
                (
                    &recorded::GENERATE_FIELDS_0_5_21[..],
                    GenerateLayout::From0_5_21,
                ),
                (
                    &recorded::GENERATE_FIELDS_0_5_23[..],
                    GenerateLayout::From0_5_21,
                ),
            ] {
                let ready = release_ready(version, declared);
                assert!(SglangProtocol::check_layouts(&ready).is_ok(), "{version}");
                assert_eq!(SglangProtocol::read_layout(&ready).generate, layout);
            }
            assert!(SglangProtocol::check_layouts(&release_ready(version, &[])).is_err());
            let mut moved = recorded::GENERATE_FIELDS_0_5_23.to_vec();
            moved.swap(21, 22);
            let error = SglangProtocol::check_layouts(&release_ready(version, &moved))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("`TokenizedGenerateReqInput` field 21"),
                "{error}"
            );
        }
    }

    /// A plugin that declares its structs without the encode dispatch's
    /// failure notice (SGLang 0.5.19), or declares nothing, does not take it;
    /// one that declares it does.
    #[test]
    fn the_dispatch_notice_is_taken_where_the_plugin_declares_it() {
        use crate::protocol::sglang::request::recorded;
        let mut ready = release_ready("0.5.19", &recorded::GENERATE_FIELDS_0_5_19);
        assert!(!takes_dispatch_notices(&ready));
        ready.positional_layouts.insert(
            ENCODER_DISPATCH_ERROR_REQ_TAG.to_string(),
            ENCODER_DISPATCH_ERROR_WIRE_FIELDS
                .map(str::to_string)
                .to_vec(),
        );
        assert!(takes_dispatch_notices(&ready));
        assert!(!takes_dispatch_notices(&default_ready_response()));
        assert!(takes_dispatch_notices(
            &crate::mock_engine::sglang_ready_response()
        ));
    }
}
