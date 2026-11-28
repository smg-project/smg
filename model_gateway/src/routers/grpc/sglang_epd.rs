//! SGLang metadata adaptation; membership, placement and admission belong to SMG.
use std::{
    future::Future,
    sync::Arc,
    time::{Duration, Instant},
};

use axum::response::Response;
use llm_multimodal::{ImageDetail, MediaContentPart};
use sha2::{Digest, Sha256};
use smg_grpc_client::{
    common_proto as common,
    sglang_encoder_proto::EncodeRequest,
    sglang_managed::{capabilities_compatible, proto, Limits, PreparedAttempt},
    sglang_proto, vllm_proto as vllm,
};
use smg_worker::identity::basic::{Worker, WorkerLoadGuard, WorkerType};
use tokio::sync::oneshot;
use tonic::Status;
use uuid::Uuid;

use crate::{
    config::types::PdPairingMode,
    routers::{
        common::{overload, snapshot::RoutingPool},
        grpc::{
            backend_client::send_sglang_encode_rpc,
            context::{RequestContext, RequestType, WorkerSelection},
            multimodal::{
                assemble_media_refs, check_forwarded_references, media_plan_chat,
                media_plan_messages, MmRefsError,
            },
            proto_wrapper::{ProtoGenerateRequest, ProtoGenerateResponse},
            utils::tonic_ext::TonicStatusExt,
        },
    },
};

/// Worker label key carrying the JSON-encoded SGLang managed EPD capability contract.
pub const CAPABILITY: &str = "sglang_prepared";

/// Bounded handoff budget for E encode, P layout export, and D admission; once D is
/// submitted, total decode duration (streaming or buffered) follows `--grpc-request-timeout-secs`.
const PREPARED_TIMEOUT: Duration = Duration::from_secs(120);

/// Maximum total media reference bytes accepted ahead of encoder dispatch (256 MiB encoder
/// control budget minus 1 MiB protobuf/JSON framing headroom).
const MAX_MEDIA_REF_BYTES: usize = 255 * 1024 * 1024;

/// Failure preparing a request for SGLang managed EPD, preserving [`MmRefsError`] codes.
#[derive(Debug)]
pub(crate) enum PrepareError {
    /// Media reference validation or assembly refusal with its own stable error code.
    MediaRefs(MmRefsError),
    /// SGLang EPD capability or payload-budget refusal.
    Capability(Status),
}

impl PrepareError {
    /// Convert into an HTTP response while preserving `MmRefsError` error codes.
    pub(crate) fn into_response(self) -> Response {
        match self {
            Self::MediaRefs(err) => err.into_response(),
            Self::Capability(status) => {
                status.to_http_error("sglang_epd_capability", status.message().to_owned())
            }
        }
    }
}

/// Read capabilities obtained by the ordinary worker registration workflow.
pub(crate) fn capability(worker: &dyn Worker) -> Option<proto::Capabilities> {
    serde_json::from_str(worker.metadata().spec.labels.get(CAPABILITY)?).ok()
}

/// Before placement, require a compatible E for this P/D, not merely the same engine.
pub(crate) fn compatible(encoder: &dyn Worker, worker: &dyn Worker) -> bool {
    let (Some(e), Some(p)) = (capability(encoder), capability(worker)) else {
        return false;
    };
    compatible_contracts(encoder, &e, worker, &p)
}

/// Verify that `encoder` and a P or D `worker` share runtime and compatible prepared contracts.
fn compatible_contracts(
    encoder: &dyn Worker,
    e: &proto::Capabilities,
    worker: &dyn Worker,
    p: &proto::Capabilities,
) -> bool {
    let expected_role = match worker.worker_type() {
        WorkerType::Prefill => "prefill",
        WorkerType::Decode => "decode",
        _ => return false,
    };
    encoder.metadata().spec.runtime_type == worker.metadata().spec.runtime_type
        && capabilities_compatible(e, p, expected_role)
}

/// Verify that an E/P/D triplet shares compatible prepared contracts and matching KV backends.
fn compatible_pair(
    encoder: &dyn Worker,
    e: &proto::Capabilities,
    prefill: &dyn Worker,
    p: &proto::Capabilities,
    decode: &dyn Worker,
    d: &proto::Capabilities,
) -> bool {
    compatible_contracts(encoder, e, prefill, p)
        && compatible_contracts(encoder, e, decode, d)
        && p.kv_backend == d.kv_backend
}

/// Use the same contracts, pairing rules, and overload-fallback semantics for readiness
/// and request placement.
pub(crate) fn pipeline_ready(
    workers: &[Arc<dyn Worker>],
    mode: PdPairingMode,
    overload_shed: bool,
) -> bool {
    let workers: Vec<_> = workers
        .iter()
        .filter(|w| {
            w.is_available() || (!overload_shed && overload::vetoed_by_overload_alone(w.as_ref()))
        })
        .filter_map(|w| capability(w.as_ref()).map(|c| (w, c)))
        .collect();
    let available = |pool: RoutingPool| {
        workers
            .iter()
            .filter(move |(w, _)| pool.matches(w.as_ref()))
    };
    available(RoutingPool::GrpcEncode).any(|(e, ec)| {
        available(RoutingPool::GrpcPrefill).any(|(p, pc)| {
            available(RoutingPool::GrpcDecode).any(|(d, dc)| {
                compatible_pair(e.as_ref(), ec, p.as_ref(), pc, d.as_ref(), dc)
                    && p.pd_pairing().mismatch(d.pd_pairing(), mode).is_none()
            })
        })
    })
}

/// Validated media references, standard OpenAI image detail options, routing digest,
/// and handoff deadline captured ahead of preparation for one SGLang EPD request.
#[derive(Clone)]
pub(crate) struct PreparedInput {
    refs: vllm::MediaRefs,
    details: Vec<Option<ImageDetail>>,
    digest: Vec<u8>,
    deadline: Instant,
}

/// Only media enters prepared-input; text keeps ordinary Generate semantics.
pub(crate) fn prepare(ctx: &RequestContext) -> Result<Option<PreparedInput>, PrepareError> {
    let (plan, unsupported_flags) = match &ctx.input.request_type {
        RequestType::Chat(body) => (
            media_plan_chat(&body.messages, &body.other),
            body.session_params.is_some() || body.return_hidden_states,
        ),
        RequestType::Messages(body) => (media_plan_messages(&body.messages), false),
        _ => return Ok(None),
    };
    if plan.is_empty() {
        return Ok(None);
    }
    let mut details = Vec::with_capacity(plan.parts().len());
    for part in plan.parts() {
        match part {
            MediaContentPart::ImageUrl { detail, .. }
            | MediaContentPart::ImageBase64 { detail, .. } => details.push(*detail),
            MediaContentPart::AudioUrl { .. }
            | MediaContentPart::AudioBase64 { .. }
            | MediaContentPart::AudioData { .. } => {
                return Err(PrepareError::Capability(Status::invalid_argument(
                    "backend sglang does not support audio inputs",
                )))
            }
            _ => details.push(None),
        }
    }
    let max_items = Limits::default().images;
    if unsupported_flags || details.len() > max_items {
        return Err(PrepareError::Capability(Status::invalid_argument(format!(
            "prepared-input requires at most {max_items} media items without session params or hidden states"
        ))));
    }
    check_forwarded_references(&plan).map_err(PrepareError::MediaRefs)?;
    let refs = assemble_media_refs(&plan).map_err(PrepareError::MediaRefs)?;
    // The prepared-input wire carries a reference's URL and detail alone:
    // an item's per-item hints have no field there, so a hinted request is
    // refused, never served unsized.
    if refs.items.iter().any(vllm::MediaRef::has_item_hints) {
        return Err(PrepareError::MediaRefs(MmRefsError::HintUnsupported));
    }
    let mut total_bytes: usize = 0;
    for item in &refs.items {
        total_bytes = total_bytes.saturating_add(item.url.len());
    }
    if total_bytes > MAX_MEDIA_REF_BYTES {
        return Err(PrepareError::Capability(Status::invalid_argument(
            "managed media references exceed the 255 MiB control payload limit",
        )));
    }
    // Hash media references and detail options into a single prompt routing key.
    let mut hasher = Sha256::new();
    for (item, detail) in refs.items.iter().zip(&details) {
        hasher.update(item.modality.to_le_bytes());
        hasher.update((item.url.len() as u64).to_le_bytes());
        hasher.update(item.url.as_bytes());
        hasher.update([match detail {
            None | Some(ImageDetail::Auto) => 0,
            Some(ImageDetail::Low) => 1,
            Some(ImageDetail::High) => 2,
        }]);
    }
    Ok(Some(PreparedInput {
        refs,
        details,
        digest: hasher.finalize().to_vec(),
        deadline: Instant::now() + PREPARED_TIMEOUT,
    }))
}

impl PreparedInput {
    /// Whole-prompt assignment preserves occurrence order and native batching.
    pub(crate) fn hashes(&self) -> Vec<Vec<u8>> {
        vec![self.digest.clone()]
    }

    /// Freeze the workers already chosen by the common EPD policies and populate prepared metadata.
    pub(crate) fn build(
        self,
        generation: &mut sglang_proto::GenerateRequest,
        workers: &WorkerSelection,
    ) -> Result<NativeEncode, Status> {
        let prefill = workers
            .prefill_worker()
            .ok_or_else(|| Status::internal("missing P"))?;
        let decode = workers
            .decode_worker()
            .ok_or_else(|| Status::internal("missing D"))?;
        let encoder = &workers
            .encode_assignments()
            .and_then(|a| a.first())
            .ok_or_else(|| Status::unavailable("missing E"))?
            .worker;
        let p = capability(prefill.as_ref())
            .ok_or_else(|| Status::unavailable("missing P capability"))?;
        let d = capability(decode.as_ref())
            .ok_or_else(|| Status::unavailable("missing D capability"))?;
        let e = capability(encoder.as_ref())
            .ok_or_else(|| Status::unavailable("missing E capability"))?;
        if !compatible_pair(
            encoder.as_ref(),
            &e,
            prefill.as_ref(),
            &p,
            decode.as_ref(),
            &d,
        ) {
            return Err(Status::failed_precondition(
                "selected prepared-input contracts differ",
            ));
        }
        let remaining = self
            .deadline
            .checked_duration_since(Instant::now())
            .ok_or_else(|| Status::deadline_exceeded("prepared request expired"))?;
        let attempt = Uuid::now_v7().to_string();
        let rendezvous = generation
            .disaggregated_params
            .clone()
            .ok_or_else(|| Status::internal("missing shared PD rendezvous"))?;
        let bootstrap_room = rendezvous.bootstrap_room;
        let prefill_rid = format!("{attempt}-p");
        let decode_rid = format!("{attempt}-d");
        // The wire module takes each item by its modality, its address and
        // its detail word: a reference that is not a video is an image here.
        let media = self
            .refs
            .items
            .into_iter()
            .zip(self.details)
            .map(|(item, detail)| {
                let modality = if item.modality == common::Modality::Video as i32 {
                    common::Modality::Video
                } else {
                    common::Modality::Image
                };
                let detail = detail.map(|detail| match detail {
                    ImageDetail::Low => "low",
                    ImageDetail::High => "high",
                    ImageDetail::Auto => "auto",
                });
                (modality, item.url, detail)
            });
        let requests = PreparedAttempt {
            prefill_rid: &prefill_rid,
            decode_rid: &decode_rid,
            timeout: remaining,
            rendezvous,
            model_revision: p.model_revision,
            processor_contract: p.processor_contract,
            prefill_host: &p.bootstrap_host,
            encoder_receive_endpoint: e.receive_endpoint,
        }
        .lay_on(generation, media);
        tracing::debug!(
            logical_request_id = %generation.request_id,
            prefill_rid = %prefill_rid,
            decode_rid = %decode_rid,
            num_parts = requests.len(),
            bootstrap_room,
            "Prepared EPD plan request mapping"
        );
        Ok(NativeEncode {
            worker: Arc::clone(encoder),
            requests,
            timeout: remaining,
            deadline: tokio::time::Instant::from_std(self.deadline),
            // Hold a load guard for the full lifetime of the encode RPC so load-aware
            // encoder policies observe in-flight encode concurrency in real time.
            _load_guard: WorkerLoadGuard::with_key(Arc::clone(encoder), None),
        })
    }
}

/// One prompt is assigned to one native encoder, using its cached worker connection.
pub(crate) struct NativeEncode {
    worker: Arc<dyn Worker>,
    requests: Vec<EncodeRequest>,
    timeout: Duration,
    deadline: tokio::time::Instant,
    _load_guard: WorkerLoadGuard,
}

impl NativeEncode {
    /// Return the absolute handoff deadline anchored when this prepared request was built.
    pub(crate) fn deadline(&self) -> tokio::time::Instant {
        self.deadline
    }

    /// Send all modality encode parts concurrently to the selected SGLang encoder worker.
    pub(crate) async fn dispatch(self) -> Result<(), String> {
        send_sglang_encode_rpc(self.worker.as_ref(), self.requests, self.timeout).await
    }
}

/// Receive P's prepared layout bytes before `deadline` and forward them to D.
pub(crate) async fn relay_prefill_layout(
    deadline: tokio::time::Instant,
    first: impl Future<Output = Option<Result<ProtoGenerateResponse, Status>>>,
    tx: oneshot::Sender<Vec<u8>>,
) -> Result<(), Status> {
    let item = tokio::time::timeout_at(deadline, first)
        .await
        .map_err(|_| Status::deadline_exceeded("prepared layout expired"))?;
    let input = match item {
        Some(Ok(response)) => response.into_prepared_layout(),
        Some(Err(error)) => return Err(error),
        None => None,
    }
    .ok_or_else(|| Status::data_loss("P did not export prepared input"))?;
    let _ = tx.send(input);
    Ok(())
}

/// Wait for P's exported layout before `deadline`, validate its size, and attach it to D.
pub(crate) async fn attach_decode_layout(
    deadline: tokio::time::Instant,
    rx: oneshot::Receiver<Vec<u8>>,
    decode: &mut ProtoGenerateRequest,
) -> Result<(), Status> {
    let bytes = tokio::time::timeout_at(deadline, rx)
        .await
        .map_err(|_| Status::deadline_exceeded("prepared layout expired"))?
        .map_err(|_| Status::cancelled("P layout export failed"))?;
    decode.attach_prepared_layout(bytes, deadline)
}

/// Build a sample managed EPD capability descriptor for unit tests.
#[cfg(test)]
pub(crate) fn test_capability(role: WorkerType, tp_size: u32) -> proto::Capabilities {
    use smg_grpc_client::sglang_managed::{LAYOUT, VERSION};
    proto::Capabilities {
        version: VERSION,
        role: match role {
            WorkerType::Encode => "encoder",
            WorkerType::Prefill => "prefill",
            WorkerType::Decode => "decode",
            WorkerType::Regular => panic!("expected an EPD role"),
        }
        .into(),
        model_revision: "weights".into(),
        processor_contract: "qwen3-vl".into(),
        layout_contract: LAYOUT.into(),
        embedding_dtype: "bfloat16".into(),
        kv_backend: "mooncake".into(),
        embedding_backend: "mooncake".into(),
        topology_contract: format!("single-host-tp{tp_size}"),
        tp_size,
        ..Default::default()
    }
}

/// Construct minimal `SharedComponents` for prepared-input unit tests.
#[cfg(test)]
pub(crate) fn test_components() -> Arc<super::context::SharedComponents> {
    use llm_tokenizer::TokenizerRegistry;

    use crate::{
        config::ParserChoice,
        routers::{
            common::snapshot::WorkerRegistry,
            grpc::{
                context::SharedComponents, regular::symphony::template::Templates,
                utils::ParserResolver,
            },
        },
    };
    let tokenizers = Arc::new(TokenizerRegistry::new());
    Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(Arc::clone(&tokenizers))),
        tokenizer_registry: tokenizers,
        worker_registry: Arc::new(WorkerRegistry::new()),
        tool_parser_factory: Default::default(),
        reasoning_parser_factory: Default::default(),
        parser_resolver: ParserResolver::disabled(),
        multimodal: None,
        tokenizer_autoload: true,
        tokenizer_load_failures: Arc::default(),
        parser: ParserChoice::Legacy,
    })
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;
    use openai_protocol::worker::WorkerStatus;
    use prost::Message;
    use smg_worker::{
        identity::basic::{ConnectionMode, RuntimeType},
        test_support::no_health_check,
    };

    use super::*;
    use crate::routers::{
        common::snapshot::WorkerRegistry,
        error::extract_error_code_from_response,
        grpc::{backend_client::BasicWorkerBuilder, context::EncodeWorkerAssignment},
    };

    fn worker_with_contract(
        role: &str,
        runtime: RuntimeType,
        update: impl FnOnce(&mut proto::Capabilities),
    ) -> Arc<dyn Worker> {
        let worker_type = match role {
            "encoder" => WorkerType::Encode,
            "prefill" => WorkerType::Prefill,
            _ => WorkerType::Decode,
        };
        let mut cap = test_capability(worker_type, 1);
        cap.bootstrap_host = "10.0.0.8".into();
        cap.bootstrap_port = 8998;
        cap.receive_endpoint = "10.0.0.9:5000".into();
        cap.ready = true;
        update(&mut cap);
        Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{role}.service:30000"))
                .runtime_type(runtime)
                .connection_mode(ConnectionMode::Grpc)
                .worker_type(worker_type)
                .health_config(no_health_check())
                .label(CAPABILITY, serde_json::to_string(&cap).unwrap())
                .build(),
        )
    }

    fn ready_workers(make: impl Fn(&str) -> Arc<dyn Worker>) -> [Arc<dyn Worker>; 3] {
        let registry = WorkerRegistry::new();
        ["encoder", "prefill", "decode"].map(|role| {
            let worker = make(role);
            let id = registry.register(Arc::clone(&worker)).unwrap();
            registry.transition_status(&id, WorkerStatus::Ready);
            worker
        })
    }

    fn selection([encoder, prefill, decode]: [Arc<dyn Worker>; 3]) -> WorkerSelection {
        WorkerSelection::Disaggregated {
            encode_assignments: Some(vec![EncodeWorkerAssignment {
                item_index: 0,
                worker: encoder,
            }]),
            prefill,
            decode: decode.into(),
            runtime_type: RuntimeType::Sglang,
        }
    }

    fn base_gen_request() -> sglang_proto::GenerateRequest {
        sglang_proto::GenerateRequest {
            request_id: "client".into(),
            disaggregated_params: Some(sglang_proto::DisaggregatedParams {
                bootstrap_host: "prefill.service".into(),
                bootstrap_port: 8998,
                bootstrap_room: 17,
            }),
            ..Default::default()
        }
    }

    fn prepared() -> PreparedInput {
        PreparedInput {
            refs: vllm::MediaRefs {
                items: vec![vllm::MediaRef {
                    modality: common::Modality::Image as i32,
                    url: "data:image/png;base64,AAAA".into(),
                    ..Default::default()
                }],
            },
            details: vec![None],
            digest: vec![1; 32],
            deadline: Instant::now() + Duration::from_secs(30),
        }
    }

    #[test]
    fn pipeline_ready_and_build_enforce_contract_and_pairing_compatibility() {
        let ok = ready_workers(|role| worker_with_contract(role, RuntimeType::Sglang, |_| {}));
        assert!(pipeline_ready(&ok, PdPairingMode::Lenient, false));
        assert!(pipeline_ready(&ok, PdPairingMode::Off, false));

        // Overloaded encoders remain ready when `--worker-overload-shed` is off (steering-only),
        // matching selection's overload fallback, and report not-ready when shedding is enabled.
        let overloaded_registry = WorkerRegistry::new();
        for w in &ok {
            overloaded_registry.register(Arc::clone(w)).unwrap();
        }
        overloaded_registry.set_worker_overloaded(&ok[0], true);
        assert!(pipeline_ready(&ok, PdPairingMode::Lenient, false));
        assert!(!pipeline_ready(&ok, PdPairingMode::Lenient, true));

        let mismatched_kv = ready_workers(|role| {
            worker_with_contract(role, RuntimeType::Sglang, |cap| {
                if role == "decode" {
                    cap.kv_backend = "nixl".into();
                }
            })
        });
        assert!(!pipeline_ready(&mismatched_kv, PdPairingMode::Off, false));
        assert_eq!(
            prepared()
                .build(&mut base_gen_request(), &selection(mismatched_kv))
                .err()
                .unwrap()
                .code(),
            tonic::Code::FailedPrecondition
        );

        let mismatched_embedding = ready_workers(|role| {
            worker_with_contract(role, RuntimeType::Sglang, |cap| {
                if role == "prefill" {
                    cap.embedding_backend = "zmq_to_scheduler".into();
                }
            })
        });
        assert!(!pipeline_ready(
            &mismatched_embedding,
            PdPairingMode::Lenient,
            false
        ));
    }

    #[test]
    fn native_encode_holds_encoder_load_guard_until_dropped() {
        let triplet = ready_workers(|role| worker_with_contract(role, RuntimeType::Sglang, |_| {}));
        let encoder = Arc::clone(&triplet[0]);
        assert_eq!(encoder.load(), 0);
        let plan = prepared()
            .build(&mut base_gen_request(), &selection(triplet))
            .unwrap();
        assert_eq!(encoder.load(), 1);
        drop(plan);
        assert_eq!(encoder.load(), 0);
    }

    const IMAGE: common::Modality = common::Modality::Image;
    const VIDEO: common::Modality = common::Modality::Video;

    /// A prepared request over `media`: each reference in prompt order with
    /// the detail it named.
    fn prepared_over(media: &[(common::Modality, &str, Option<ImageDetail>)]) -> PreparedInput {
        PreparedInput {
            refs: vllm::MediaRefs {
                items: media
                    .iter()
                    .map(|(modality, url, _)| vllm::MediaRef {
                        modality: *modality as i32,
                        url: (*url).into(),
                        ..Default::default()
                    })
                    .collect(),
            },
            details: media.iter().map(|(_, _, detail)| *detail).collect(),
            digest: vec![1; 32],
            deadline: Instant::now() + Duration::from_secs(30),
        }
    }

    /// Build `media` for a ready triplet and compare what goes on the wire
    /// with `control` and `parts`. The attempt id and the time left are drawn
    /// inside `build`: both are checked, then set to fixed values, before the
    /// bytes are compared.
    fn assert_wire_bytes(
        media: &[(common::Modality, &str, Option<ImageDetail>)],
        control: &[u8],
        parts: &[&[u8]],
    ) {
        let workers = selection(ready_workers(|role| {
            worker_with_contract(role, RuntimeType::Sglang, |_| {})
        }));
        let mut request = base_gen_request();
        request.mm_inputs = Some(Box::default());
        request.extra_mm_inputs = vec![sglang_proto::MultimodalInputs::default()];
        let job = prepared_over(media).build(&mut request, &workers).unwrap();
        assert_eq!(request.request_id, "client");
        assert!(request.mm_inputs.is_none() && request.extra_mm_inputs.is_empty());

        let mut built = proto::PrefillStart::decode(request.prepared_control.as_slice()).unwrap();
        assert!((1..=30_000).contains(&built.timeout_ms));
        assert_eq!(job.timeout.as_millis() as u64, built.timeout_ms);
        built.timeout_ms = 1_500;
        let binding = built.binding.as_mut().unwrap();
        let attempt = binding.prefill_rid.strip_suffix("-p").unwrap().to_owned();
        assert_eq!(binding.decode_rid, format!("{attempt}-d"));
        binding.prefill_rid = "attempt-p".into();
        binding.decode_rid = "attempt-d".into();
        assert_eq!(built.encode_to_vec(), control);

        let sent: Vec<Vec<u8>> = job
            .requests
            .iter()
            .map(|part| {
                let mut part = part.clone();
                part.req_id = part.req_id.replacen(&attempt, "attempt", 1);
                part.encode_to_vec()
            })
            .collect();
        assert_eq!(sent, parts);
    }

    /// The control and the encode parts of one prepared request, to the byte:
    /// images and a video with a low detail among them, images that name no
    /// low or high detail, and a video alone.
    #[test]
    fn build_writes_the_control_and_the_encode_parts_to_the_byte() {
        const A: &str = "https://example.test/a.png";
        const C: &str = "https://example.test/c.png";
        const D: &str = "data:image/png;base64,AAAA";
        const V: &str = "https://example.test/v.mp4";
        assert_wire_bytes(
            &[
                (IMAGE, A, Some(ImageDetail::Low)),
                (VIDEO, V, None),
                (IMAGE, D, Some(ImageDetail::Auto)),
                (IMAGE, C, None),
            ],
            b"\x08\x01\x10\xdc\x0b\x1a\x5c\x0a\x09attempt-p\x12\x09attempt-d\x1a\x16\x0a\x0fprefill.service\x10\xa6F\x18\x11\x22\x19sglang_native_manifest_v1*\x08qwen3-vl2\x07weights\x22\x0d10.0.0.9:5000(\x030\x01",
            &[
                b"\x0a\x1ahttps://example.test/a.png\x0a\x1adata:image/png;base64,AAAA\x0a\x1ahttps://example.test/c.png\x12\x16attempt-p_local_part_0\x18\x02*\x0810.0.0.8:\x05\x0a\x03low:\x06\x0a\x04auto:\x00B\x05image",
                b"\x0a\x1ahttps://example.test/v.mp4\x12\x16attempt-p_local_part_1\x18\x02 \x01*\x0810.0.0.8B\x05video",
            ],
        );
        assert_wire_bytes(
            &[(IMAGE, D, Some(ImageDetail::Auto)), (IMAGE, C, None)],
            b"\x08\x01\x10\xdc\x0b\x1a\x5c\x0a\x09attempt-p\x12\x09attempt-d\x1a\x16\x0a\x0fprefill.service\x10\xa6F\x18\x11\x22\x19sglang_native_manifest_v1*\x08qwen3-vl2\x07weights\x22\x0d10.0.0.9:5000(\x02",
            &[
                b"\x0a\x1adata:image/png;base64,AAAA\x0a\x1ahttps://example.test/c.png\x12\x16attempt-p_local_part_0\x18\x01*\x0810.0.0.8B\x05image",
            ],
        );
        assert_wire_bytes(
            &[(VIDEO, V, None)],
            b"\x08\x01\x10\xdc\x0b\x1a\x5c\x0a\x09attempt-p\x12\x09attempt-d\x1a\x16\x0a\x0fprefill.service\x10\xa6F\x18\x11\x22\x19sglang_native_manifest_v1*\x08qwen3-vl2\x07weights\x22\x0d10.0.0.9:50000\x01",
            &[
                b"\x0a\x1ahttps://example.test/v.mp4\x12\x16attempt-p_local_part_0\x18\x01*\x0810.0.0.8B\x05video",
            ],
        );
    }

    /// An encoder the gateway holds no engine connection for fails the send
    /// with the words the encode watch reports.
    #[tokio::test]
    async fn dispatch_to_an_encoder_without_a_connection_says_so() {
        let encoder: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://encoder.service:30000")
                .worker_type(WorkerType::Encode)
                .health_config(no_health_check())
                .build(),
        );
        let job = NativeEncode {
            worker: Arc::clone(&encoder),
            requests: vec![EncodeRequest::default()],
            timeout: Duration::from_secs(1),
            deadline: tokio::time::Instant::now() + Duration::from_secs(1),
            _load_guard: WorkerLoadGuard::with_key(encoder, None),
        };
        assert_eq!(
            job.dispatch().await.unwrap_err(),
            "encoder connection unavailable"
        );
    }

    /// The first answer of the prefill side gives the relay the layout bytes
    /// of a control item; every other first answer is refused with its code
    /// and words, and the side's own error passes as it is.
    #[tokio::test]
    async fn relay_takes_the_layout_of_a_control_item_and_refuses_the_rest() {
        type First = Option<Result<ProtoGenerateResponse, Status>>;
        fn soon() -> tokio::time::Instant {
            tokio::time::Instant::now() + Duration::from_secs(5)
        }
        fn item(response: sglang_proto::GenerateResponse) -> ProtoGenerateResponse {
            ProtoGenerateResponse::Sglang(Box::new(response))
        }
        async fn refused(first: First) -> (tonic::Code, String) {
            let (tx, _rx) = oneshot::channel();
            let status = relay_prefill_layout(soon(), std::future::ready(first), tx)
                .await
                .unwrap_err();
            (status.code(), status.message().to_owned())
        }
        let layout = sglang_proto::GenerateResponse {
            prepared_input: vec![7, 8, 9],
            ..Default::default()
        };

        let (tx, rx) = oneshot::channel();
        relay_prefill_layout(
            soon(),
            std::future::ready(Some(Ok(item(layout.clone())))),
            tx,
        )
        .await
        .unwrap();
        assert_eq!(rx.await.unwrap(), vec![7, 8, 9]);

        let no_export = (
            tonic::Code::DataLoss,
            "P did not export prepared input".to_owned(),
        );
        let empty = sglang_proto::GenerateResponse::default();
        assert_eq!(refused(Some(Ok(item(empty)))).await, no_export);
        let output = sglang_proto::GenerateResponse {
            response: Some(sglang_proto::generate_response::Response::Chunk(
                sglang_proto::GenerateStreamChunk::default(),
            )),
            ..layout
        };
        assert_eq!(refused(Some(Ok(item(output)))).await, no_export);
        let other_wire = Some(Ok(ProtoGenerateResponse::Vllm(Box::default())));
        assert_eq!(refused(other_wire).await, no_export);
        assert_eq!(refused(None).await, no_export);
        assert_eq!(
            refused(Some(Err(Status::unavailable("prefill left")))).await,
            (tonic::Code::Unavailable, "prefill left".to_owned())
        );

        let (tx, _rx) = oneshot::channel();
        let late = relay_prefill_layout(
            tokio::time::Instant::now(),
            std::future::pending::<First>(),
            tx,
        )
        .await
        .unwrap_err();
        assert_eq!(
            (late.code(), late.message()),
            (tonic::Code::DeadlineExceeded, "prepared layout expired")
        );
    }

    /// A decode request that carries the control of one prepared attempt
    /// whose time left reads `timeout_ms`.
    fn decode_with_control(timeout_ms: u64) -> sglang_proto::GenerateRequest {
        let mut decode = base_gen_request();
        decode.prepared_control = proto::PrefillStart {
            version: 1,
            timeout_ms,
            binding: Some(proto::InputBinding {
                prefill_rid: "attempt-p".into(),
                decode_rid: "attempt-d".into(),
                ..Default::default()
            }),
            ..Default::default()
        }
        .encode_to_vec();
        decode
    }

    fn wrapped(decode: sglang_proto::GenerateRequest) -> ProtoGenerateRequest {
        ProtoGenerateRequest::Sglang(Box::new(decode))
    }

    /// The decode side takes the layout the prefill side exported and a
    /// fresh time left; a layout over the size bound, a prefill side that
    /// left, a wait past the deadline and a control that does not parse are
    /// each refused with their code and words.
    #[tokio::test]
    async fn attach_lays_the_layout_on_the_decode_request_and_refuses_the_rest() {
        fn soon() -> tokio::time::Instant {
            tokio::time::Instant::now() + Duration::from_secs(5)
        }
        async fn refused(
            deadline: tokio::time::Instant,
            layout: Option<Vec<u8>>,
            decode: sglang_proto::GenerateRequest,
        ) -> (tonic::Code, String) {
            let (tx, rx) = oneshot::channel();
            let _held = match layout {
                Some(layout) => {
                    tx.send(layout).unwrap();
                    None
                }
                None => Some(tx),
            };
            let status = attach_decode_layout(deadline, rx, &mut wrapped(decode))
                .await
                .unwrap_err();
            (status.code(), status.message().to_owned())
        }

        let mut decode = wrapped(decode_with_control(90_000));
        let (tx, rx) = oneshot::channel();
        tx.send(vec![7, 8, 9]).unwrap();
        attach_decode_layout(soon(), rx, &mut decode).await.unwrap();
        let decode = decode.as_sglang();
        assert_eq!(decode.prepared_input, vec![7, 8, 9]);
        let control = proto::PrefillStart::decode(decode.prepared_control.as_slice()).unwrap();
        assert!((1..=5_000).contains(&control.timeout_ms));
        assert_eq!(control.binding.unwrap().decode_rid, "attempt-d");

        let over = vec![0; Limits::default().manifest_bytes + 1];
        assert_eq!(
            refused(soon(), Some(over), decode_with_control(90_000)).await,
            (
                tonic::Code::ResourceExhausted,
                "prepared input exceeds limit".to_owned()
            )
        );
        let (tx, rx) = oneshot::channel::<Vec<u8>>();
        drop(tx);
        let left = attach_decode_layout(soon(), rx, &mut wrapped(decode_with_control(90_000)))
            .await
            .unwrap_err();
        assert_eq!(
            (left.code(), left.message()),
            (tonic::Code::Cancelled, "P layout export failed")
        );
        assert_eq!(
            refused(
                tokio::time::Instant::now(),
                None,
                decode_with_control(90_000)
            )
            .await,
            (
                tonic::Code::DeadlineExceeded,
                "prepared layout expired".to_owned()
            )
        );
        let mut garbled = decode_with_control(90_000);
        garbled.prepared_control = vec![0xff];
        assert_eq!(
            refused(soon(), Some(vec![7]), garbled).await,
            (
                tonic::Code::InvalidArgument,
                "invalid prepared control".to_owned()
            )
        );
    }

    fn prepare_chat_json(value: serde_json::Value) -> Result<Option<PreparedInput>, PrepareError> {
        let req = Arc::new(serde_json::from_value(value).unwrap());
        let ctx = RequestContext::for_chat(req, None, "qwen3-vl".into(), test_components());
        prepare(&ctx)
    }

    fn prepare_messages_json(
        value: serde_json::Value,
    ) -> Result<Option<PreparedInput>, PrepareError> {
        let req = Arc::new(serde_json::from_value(value).unwrap());
        let ctx = RequestContext::for_messages_carrying_its_tools(
            req,
            None,
            "qwen3-vl".into(),
            test_components(),
        );
        prepare(&ctx)
    }

    #[test]
    fn prepare_supports_detail_tools_video_and_messages() {
        let plain = prepare_chat_json(serde_json::json!({
            "model": "qwen3-vl",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
            ]}]
        }))
        .unwrap()
        .unwrap();
        let detailed = prepare_chat_json(serde_json::json!({
            "model": "qwen3-vl",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.test/a.png", "detail": "high"}},
                {"type": "image_url", "image_url": {"url": "https://example.test/b.png", "detail": "low"}}
            ]}],
            "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
        }))
        .unwrap()
        .unwrap();
        assert_ne!(plain.hashes(), detailed.hashes());

        let workers = selection(ready_workers(|role| {
            worker_with_contract(role, RuntimeType::Sglang, |_| {})
        }));
        let plain_encode = plain.build(&mut base_gen_request(), &workers).unwrap();
        assert!(plain_encode.requests[0].item_options.is_empty());
        assert_eq!(plain_encode.requests[0].modality, "image");
        let encoded = detailed
            .build(&mut base_gen_request(), &workers)
            .unwrap()
            .requests
            .into_iter()
            .next()
            .unwrap();
        assert_eq!(
            encoded
                .item_options
                .iter()
                .map(|o| o.detail.as_str())
                .collect::<Vec<_>>(),
            vec!["high", "low"]
        );

        let msg_prepared = prepare_messages_json(serde_json::json!({
            "model": "qwen3-vl",
            "max_tokens": 32,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AQ=="}},
                    {"type": "tool_result", "tool_use_id": "t1", "content": [
                        {"type": "image", "source": {"type": "url", "url": "https://example.test/tool.png"}}
                    ]}
                ]
            }]
        }))
        .unwrap()
        .unwrap();
        let msg_req = msg_prepared
            .build(&mut base_gen_request(), &workers)
            .unwrap()
            .requests
            .into_iter()
            .next()
            .unwrap();
        assert_eq!(
            msg_req.mm_items,
            vec![
                "data:image/png;base64,AQ==",
                "https://example.test/tool.png"
            ]
        );

        // Text-only requests (even with n > 1) bypass prepared-input completely.
        assert!(prepare_chat_json(serde_json::json!({
            "model": "qwen3-vl",
            "n": 2,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap()
        .is_none());

        let multi_n = prepare_chat_json(serde_json::json!({
            "model": "qwen3-vl",
            "n": 3,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
            ]}]
        }))
        .unwrap()
        .unwrap();
        assert_eq!(multi_n.refs.items.len(), 1);

        let sixty_four: Vec<_> = (0..64)
            .map(|i| serde_json::json!({"type": "image_url", "image_url": {"url": format!("https://example.test/{i}.png")}}))
            .collect();
        let many_images = prepare_chat_json(serde_json::json!({
            "model": "qwen3-vl",
            "messages": [{"role": "user", "content": sixty_four}]
        }))
        .unwrap()
        .unwrap();
        assert_eq!(many_images.refs.items.len(), 64);

        let video_only = prepare_chat_json(serde_json::json!({
            "model": "qwen3-vl",
            "messages": [{"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": "https://example.test/clip.mp4"}}
            ]}]
        }))
        .unwrap()
        .unwrap();
        let mut video_gen = base_gen_request();
        let video_enc = video_only.build(&mut video_gen, &workers).unwrap();
        let video_ctrl =
            proto::PrefillStart::decode(video_gen.prepared_control.as_slice()).unwrap();
        assert_eq!((video_ctrl.image_count, video_ctrl.video_count), (0, 1));
        assert_eq!(video_enc.requests.len(), 1);
        assert_eq!(
            (
                video_enc.requests[0].modality.as_str(),
                video_enc.requests[0].num_parts,
                video_enc.requests[0].part_idx
            ),
            ("video", 1, 0)
        );

        let mixed = prepare_chat_json(serde_json::json!({
            "model": "qwen3-vl",
            "messages": [{"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": "https://example.test/clip.mp4"}},
                {"type": "image_url", "image_url": {"url": "https://example.test/a.png", "detail": "high"}}
            ]}]
        }))
        .unwrap()
        .unwrap();
        let mut mixed_gen = base_gen_request();
        let mixed_enc = mixed.build(&mut mixed_gen, &workers).unwrap();
        let mixed_ctrl =
            proto::PrefillStart::decode(mixed_gen.prepared_control.as_slice()).unwrap();
        assert_eq!((mixed_ctrl.image_count, mixed_ctrl.video_count), (1, 1));
        assert_eq!(mixed_enc.requests.len(), 2);
        assert_eq!(
            (
                mixed_enc.requests[0].modality.as_str(),
                mixed_enc.requests[0].part_idx,
                mixed_enc.requests[0].num_parts,
                mixed_enc.requests[0].item_options.len()
            ),
            ("image", 0, 2, 1)
        );
        assert_eq!(
            (
                mixed_enc.requests[1].modality.as_str(),
                mixed_enc.requests[1].part_idx,
                mixed_enc.requests[1].num_parts,
                mixed_enc.requests[1].item_options.len()
            ),
            ("video", 1, 2, 0)
        );

        for (bad, expect_capability) in [
            (
                serde_json::json!({"model": "qwen3-vl", "return_hidden_states": true, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}]}]}),
                true,
            ),
            (
                serde_json::json!({"model": "qwen3-vl", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": " https://example.test/a.png"}}]}]}),
                false,
            ),
            (
                serde_json::json!({"model": "qwen3-vl", "messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "https://example.test/a.mp4", "fps": 2.0}}]}]}),
                false,
            ),
            (
                serde_json::json!({"model": "qwen3-vl", "messages": [{"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": "https://example.test/a.wav"}}]}]}),
                true,
            ),
        ] {
            let err = prepare_chat_json(bad).err().unwrap();
            let resp = err.into_response();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
            let code = extract_error_code_from_response(&resp);
            if expect_capability {
                assert_eq!(code, "sglang_epd_capability");
            } else {
                assert_ne!(code, "sglang_epd_capability");
            }
        }
    }
}
