// Ported from the Apache-2.0 reference `vllm-engine-core-client`
// (vllm-project/vllm): protocol/handshake.rs.

use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer, Serialize};

use crate::codec::{dtype::ModelDtype, OpaqueValue};

/// Decoded engine startup-handshake payload sent on the handshake socket (`{"status":
/// "HELLO"|"READY", ...}`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReadyMessage {
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub local: Option<bool>,
    #[serde(default)]
    pub headless: Option<bool>,
    #[serde(default)]
    pub parallel_config_hash: Option<String>,
    #[serde(default)]
    pub engine_count: Option<usize>,
}

/// KV-event publisher configuration reported by EngineCore.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvEventsConfig {
    pub enable_kv_cache_events: bool,
    pub publisher: String,
    pub endpoint: String,
    pub replay_endpoint: Option<String>,
    pub buffer_steps: u32,
    pub hwm: u32,
    pub max_queue_size: u32,
    pub topic: String,
}

/// Values may differ from the original config (e.g. `max_model_len`, `num_gpu_blocks`), so the
/// frontend must read them rather than assume the CLI values.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineCoreReadyResponse {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sglang_managed: Option<ManagedSglangHandshake>,
    pub max_model_len: u64,
    pub num_gpu_blocks: u64,
    /// KV cache block size (tokens per block). TokenSpeed renamed the wire
    /// key to `prefix_granularity`; both spellings decode into this field.
    #[serde(alias = "prefix_granularity")]
    pub block_size: u64,
    pub dp_stats_address: Option<String>,
    pub dtype: ModelDtype,
    /// Declared floating encoder input dtype; absent on older schedulers.
    /// Kept separate from model dtype so silence retains the legacy media wire.
    #[serde(default)]
    pub multimodal_encoder_dtype: Option<String>,
    pub vllm_version: String,
    pub world_size: u64,
    pub data_parallel_size: u64,
    // The fields below vary by vLLM version (present on dev/HEAD, absent on the
    // 0.26.0 release). They are `#[serde(default)]` so one struct decodes across
    // versions — the `vllm_version` field above identifies which engine we hit.
    #[serde(default)]
    pub tensor_parallel_size: u32,
    #[serde(default)]
    pub pipeline_parallel_size: u32,
    #[serde(default)]
    pub decode_context_parallel_size: u32,
    /// Not sent by all versions; prefer the engine's ZMQ index for routing.
    #[serde(default)]
    pub data_parallel_rank: u32,
    #[serde(default)]
    pub max_num_seqs: u64,
    /// Signed because TokenSpeed sends its `chunked_prefill_size` verbatim, where `-1` means
    /// "chunked prefill disabled".
    #[serde(default)]
    pub max_num_batched_tokens: i64,
    #[serde(default)]
    pub instance_id: String,
    #[serde(default)]
    pub kv_cache_size_tokens: Option<u64>,
    #[serde(default)]
    pub kv_cache_max_concurrency: Option<f64>,
    #[serde(default)]
    pub kv_events_config: Option<KvEventsConfig>,
    #[serde(default)]
    pub cache_trace_epochs: Vec<String>,
    #[serde(default, deserialize_with = "nil_as_empty_map")]
    pub positional_layouts: BTreeMap<String, Vec<String>>,
    /// Whether the engine's request decoder resolves a tensor the request
    /// addresses as an auxiliary frame of its message (the typed-tensor
    /// wires' convention: the payload is frame 0 and a tensor's slot carries
    /// the one-based index of its frame). Declared by the SGLang plugin,
    /// which decodes with the engine's own hooks and resolves the frames
    /// itself; an SGLang scheduler that declares nothing is sent every tensor
    /// inline. The vLLM and TokenSpeed decoders resolve them on every
    /// release and declare nothing.
    #[serde(default)]
    pub tensor_aux_frames: bool,
    /// The SGLang scheduler can force its reasoning end marker at a per-request budget.
    #[serde(default)]
    pub supports_thinking_token_budget: bool,
    /// The request types this engine role takes, by name (`add`, `abort`,
    /// `control`, `encode`), as the engine's own declaration lists them: a
    /// scheduler lists the first three, a disaggregated encode worker lists
    /// `encode` alone. Empty from an engine that predates the field, which
    /// takes add and abort (and a control call when `positional_layouts`
    /// names its reply).
    #[serde(default)]
    pub request_types: Vec<String>,
    /// The engine's disaggregation role as it declares it (`null` or absent for an engine that
    /// serves whole requests).
    #[serde(default)]
    pub disaggregation_mode: Option<String>,
    #[serde(default)]
    pub bootstrap_host: Option<String>,
    #[serde(default)]
    pub bootstrap_port: Option<u16>,
    #[serde(default)]
    pub model_type: Option<String>,
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub mrope_positions: Option<bool>,
    #[serde(default)]
    pub spatial_merge_size: Option<u32>,
    #[serde(default)]
    pub image_token_id: Option<u32>,
    #[serde(default)]
    pub video_token_id: Option<u32>,
    #[serde(default)]
    pub vision_patch_size: Option<u64>,
    #[serde(default)]
    pub vision_downsample_ratio: Option<u64>,
    /// The name a request's `peer_holder` gives this engine; absent where it shares no prefix.
    #[serde(default)]
    pub peer_prefix_endpoint: Option<String>,
    /// The digest an engine compares before it reads a prefix from a peer.
    #[serde(default)]
    pub peer_prefix_identity: Option<String>,
}

/// Role, layout, and optional envelope encoding advertised by the opt-in SMG scheduler plugin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManagedSglangHandshake {
    pub version: u32,
    pub role: String,
    pub layout: String,
    /// Additional supported layouts advertised by newer plugins (e.g. compact v2); omitted by
    /// legacy plugins that only speak `layout`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layouts: Vec<String>,
    /// Control envelope encoding advertised by the plugin (e.g. `"b64"`); omitted by older
    /// plugins that only decode legacy hex strings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub envelope: Option<String>,
}

impl ManagedSglangHandshake {
    /// Whether this scheduler rank advertises support for `layout`.
    pub fn supports_layout(&self, layout: &str) -> bool {
        self.layout == layout || self.layouts.iter().any(|item| item == layout)
    }
}

/// The request type an engine lists for the generate path (`add`).
pub const REQUEST_KIND_ADD: &str = "add";
/// The request type a disaggregated encode worker lists (`encode`).
pub const REQUEST_KIND_ENCODE: &str = "encode";

impl EngineCoreReadyResponse {
    /// An engine that declared none takes add and abort: `takes_generate` reads that silence as
    /// yes, this reads it as no.
    pub fn lists_request_kind(&self, kind: &str) -> bool {
        self.request_types.iter().any(|listed| listed == kind)
    }

    /// Whether the engine takes generate requests: every engine that declared nothing, else one
    /// that lists `add`.
    pub fn takes_generate(&self) -> bool {
        self.request_types.is_empty() || self.lists_request_kind(REQUEST_KIND_ADD)
    }

    /// The disaggregation role the engine declared, `None` for an engine that serves whole requests
    /// or declares nothing.
    pub fn disaggregation_role(&self) -> Option<&str> {
        self.disaggregation_mode
            .as_deref()
            .filter(|mode| !mode.is_empty() && *mode != "null")
    }

    /// The bootstrap rendezvous `(host, port)` the engine declared; `None` unless it declared a
    /// non-empty host and a port.
    pub fn bootstrap_address(&self) -> Option<(&str, u16)> {
        Some((
            self.bootstrap_host
                .as_deref()
                .filter(|host| !host.is_empty())?,
            self.bootstrap_port?,
        ))
    }
}

fn nil_as_empty_map<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, Vec<String>>, D::Error> {
    Ok(Option::<BTreeMap<String, Vec<String>>>::deserialize(deserializer)?.unwrap_or_default())
}

/// Frontend-owned ZMQ addresses sent to the engine during handshake init.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandshakeAddresses {
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub coordinator_input: Option<String>,
    pub coordinator_output: Option<String>,
    pub frontend_stats_publish_address: Option<String>,
}

/// Startup handshake payload sent from the frontend to initialize an engine after receiving
/// `HELLO`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandshakeInitMessage {
    pub addresses: HandshakeAddresses,
    pub parallel_config: BTreeMap<String, OpaqueValue>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        codec::{decode_msgpack, encode_msgpack},
        mock_engine::default_ready_response,
    };

    #[test]
    fn ready_message_roundtrips_hello() {
        let msg = ReadyMessage {
            status: Some("HELLO".to_string()),
            local: Some(true),
            headless: Some(false),
            parallel_config_hash: None,
            engine_count: Some(2),
        };
        let bytes = encode_msgpack(&msg).unwrap();
        let decoded: ReadyMessage = decode_msgpack(&bytes).unwrap();
        assert_eq!(decoded.status.as_deref(), Some("HELLO"));
        assert_eq!(decoded.local, Some(true));
        assert_eq!(decoded.headless, Some(false));
        assert_eq!(decoded.engine_count, Some(2));
    }

    #[test]
    fn ready_response_reads_vllm_version_and_dtype() {
        let json = serde_json::json!({
            "max_model_len": 4096u64,
            "num_gpu_blocks": 1000u64,
            "block_size": 16u64,
            "dp_stats_address": serde_json::Value::Null,
            "dtype": "bfloat16",
            "vllm_version": "0.22.0",
            "world_size": 1u64,
            "data_parallel_size": 1u64,
            "tensor_parallel_size": 1u32,
            "pipeline_parallel_size": 1u32,
            "decode_context_parallel_size": 1u32,
            "data_parallel_rank": 0u32,
            "max_num_seqs": 256u64,
            "max_num_batched_tokens": 8192u64,
            "instance_id": "inst-1",
            "kv_cache_size_tokens": serde_json::Value::Null,
            "kv_cache_max_concurrency": serde_json::Value::Null,
        });
        let resp: EngineCoreReadyResponse = serde_json::from_value(json).unwrap();
        assert_eq!(resp.vllm_version, "0.22.0");
        assert_eq!(resp.dtype, ModelDtype::BFloat16);
        assert_eq!(resp.data_parallel_rank, 0);
        assert!(resp.kv_events_config.is_none());
        assert!(resp.positional_layouts.is_empty());
        assert!(resp.request_types.is_empty());
        assert!(resp.takes_generate());
        assert!(!resp.lists_request_kind(REQUEST_KIND_ENCODE));
        assert_eq!(resp.disaggregation_role(), None);
        assert_eq!(resp.bootstrap_address(), None);
    }

    #[test]
    fn ready_response_reads_the_engines_role_rendezvous_and_model_facts() {
        let mut json = serde_json::json!({
            "max_model_len": 8192u64,
            "num_gpu_blocks": 0u64,
            "prefix_granularity": 64u64,
            "dp_stats_address": serde_json::Value::Null,
            "dtype": "bfloat16",
            "vllm_version": "tokenspeed-0.1.1",
            "world_size": 1u64,
            "data_parallel_size": 1u64,
            "request_types": ["encode"],
            "disaggregation_mode": "encode",
            "bootstrap_host": "10.0.0.9",
            "bootstrap_port": 8998u64,
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "mrope_positions": true,
            "spatial_merge_size": 2u64,
            "image_token_id": 248056u64,
            "video_token_id": 248057u64,
        });
        let bytes = rmp_serde::to_vec_named(&json).unwrap();
        let resp: EngineCoreReadyResponse = decode_msgpack(&bytes).unwrap();
        assert!(resp.lists_request_kind(REQUEST_KIND_ENCODE));
        assert!(!resp.takes_generate());
        assert_eq!(resp.disaggregation_role(), Some("encode"));
        assert_eq!(resp.bootstrap_address(), Some(("10.0.0.9", 8998)));
        assert_eq!(resp.architectures, ["Qwen3_5ForConditionalGeneration"]);
        assert_eq!(resp.mrope_positions, Some(true));
        assert_eq!(
            (
                resp.spatial_merge_size,
                resp.image_token_id,
                resp.video_token_id
            ),
            (Some(2), Some(248056), Some(248057))
        );

        json["disaggregation_mode"] = "null".into();
        json["bootstrap_host"] = serde_json::Value::Null;
        json["request_types"] = serde_json::json!(["add", "abort", "control"]);
        let bytes = rmp_serde::to_vec_named(&json).unwrap();
        let resp: EngineCoreReadyResponse = decode_msgpack(&bytes).unwrap();
        assert!(resp.takes_generate());
        assert!(!resp.lists_request_kind(REQUEST_KIND_ENCODE));
        assert_eq!(resp.disaggregation_role(), None);
        assert_eq!(resp.bootstrap_address(), None);
    }

    #[test]
    fn ready_response_reads_the_declared_positional_layouts() {
        let json = serde_json::json!({
            "max_model_len": 4096u64,
            "num_gpu_blocks": 1000u64,
            "block_size": 16u64,
            "dp_stats_address": serde_json::Value::Null,
            "dtype": "bfloat16",
            "vllm_version": "engine-1.0",
            "world_size": 1u64,
            "data_parallel_size": 1u64,
            "positional_layouts": {"SamplingParams": ["max_new_tokens", "stop"]},
        });
        let bytes = rmp_serde::to_vec_named(&json).unwrap();
        let resp: EngineCoreReadyResponse = decode_msgpack(&bytes).unwrap();
        assert_eq!(
            resp.positional_layouts["SamplingParams"],
            vec!["max_new_tokens".to_string(), "stop".to_string()]
        );
        let mut json = json;
        json["positional_layouts"] = serde_json::Value::Null;
        let bytes = rmp_serde::to_vec_named(&json).unwrap();
        let resp: EngineCoreReadyResponse = decode_msgpack(&bytes).unwrap();
        assert!(resp.positional_layouts.is_empty());
    }

    #[test]
    fn ready_response_reads_a_v41_models_patch_geometry() {
        let mut json = serde_json::json!({
            "max_model_len": 4096u64,
            "num_gpu_blocks": 1000u64,
            "block_size": 16u64,
            "dp_stats_address": serde_json::Value::Null,
            "dtype": "bfloat16",
            "vllm_version": "sglang-0.5.21",
            "world_size": 1u64,
            "data_parallel_size": 1u64,
            "vision_patch_size": 14u64,
            "vision_downsample_ratio": 3u64,
        });
        let geometry = |json: &serde_json::Value| {
            let bytes = rmp_serde::to_vec_named(json).unwrap();
            let resp: EngineCoreReadyResponse = decode_msgpack(&bytes).unwrap();
            (resp.vision_patch_size, resp.vision_downsample_ratio)
        };
        assert_eq!(geometry(&json), (Some(14), Some(3)));
        json["vision_patch_size"] = serde_json::Value::Null;
        json["vision_downsample_ratio"] = serde_json::Value::Null;
        assert_eq!(geometry(&json), (None, None));
        let fields = json.as_object_mut().unwrap();
        fields.remove("vision_patch_size");
        fields.remove("vision_downsample_ratio");
        assert_eq!(geometry(&json), (None, None));
    }

    #[test]
    fn ready_response_decodes_negative_max_num_batched_tokens() {
        let json = serde_json::json!({
            "max_model_len": 4096u64,
            "num_gpu_blocks": 1000u64,
            "block_size": 16u64,
            "dp_stats_address": serde_json::Value::Null,
            "dtype": "bfloat16",
            "vllm_version": "tokenspeed",
            "world_size": 1u64,
            "data_parallel_size": 1u64,
            "max_num_batched_tokens": -1i64,
        });
        let bytes = rmp_serde::to_vec_named(&json).unwrap();
        let resp: EngineCoreReadyResponse = decode_msgpack(&bytes).unwrap();
        assert_eq!(resp.max_num_batched_tokens, -1);
    }

    #[test]
    fn ready_response_accepts_tokenspeed_prefix_granularity_rename() {
        let json = serde_json::json!({
            "max_model_len": 131072u64,
            "num_gpu_blocks": 6660u64,
            "prefix_granularity": 64u64,
            "dp_stats_address": serde_json::Value::Null,
            "dtype": "bfloat16",
            "vllm_version": "tokenspeed-0.1.0",
            "world_size": 2u64,
            "data_parallel_size": 2u64,
            "kv_cache_size_tokens": 426176u64,
            "cache_trace_epochs": ["capture-epoch"],
        });
        let bytes = rmp_serde::to_vec_named(&json).unwrap();
        let resp: EngineCoreReadyResponse = decode_msgpack(&bytes).unwrap();
        assert_eq!(resp.block_size, 64);
        assert_eq!(resp.cache_trace_epochs, vec!["capture-epoch"]);
    }

    #[test]
    fn ready_response_preserves_optional_multimodal_encoder_dtype() {
        let ready = default_ready_response();
        let mut value = serde_json::to_value(ready).unwrap();
        value
            .as_object_mut()
            .unwrap()
            .remove("multimodal_encoder_dtype");
        let legacy: EngineCoreReadyResponse =
            decode_msgpack(&rmp_serde::to_vec_named(&value).unwrap()).unwrap();
        assert_eq!(legacy.multimodal_encoder_dtype, None);
        for dtype in ["float32", "float16", "bfloat16"] {
            value["multimodal_encoder_dtype"] = dtype.into();
            let decoded: EngineCoreReadyResponse =
                decode_msgpack(&rmp_serde::to_vec_named(&value).unwrap()).unwrap();
            assert_eq!(decoded.multimodal_encoder_dtype.as_deref(), Some(dtype));
        }
    }

    #[test]
    fn ready_response_defaults_missing_managed_layouts_and_preserves_compact() {
        let legacy_json = serde_json::json!({
            "max_model_len": 4096u64,
            "num_gpu_blocks": 1000u64,
            "block_size": 16u64,
            "dp_stats_address": serde_json::Value::Null,
            "dtype": "bfloat16",
            "vllm_version": "sglang-0.5.23",
            "world_size": 1u64,
            "data_parallel_size": 1u64,
            "sglang_managed": {
                "version": 1u32,
                "role": "decode",
                "layout": "sglang_native_manifest_v1",
            },
        });
        let legacy: EngineCoreReadyResponse =
            decode_msgpack(&rmp_serde::to_vec_named(&legacy_json).unwrap()).unwrap();
        let legacy_cap = legacy.sglang_managed.unwrap();
        assert!(legacy_cap.layouts.is_empty());
        assert!(legacy_cap.supports_layout("sglang_native_manifest_v1"));
        assert!(!legacy_cap.supports_layout("sglang_native_manifest_v2"));

        let mut compact_json = legacy_json;
        compact_json["sglang_managed"]["layouts"] =
            serde_json::json!(["sglang_native_manifest_v1", "sglang_native_manifest_v2"]);
        let compact: EngineCoreReadyResponse =
            decode_msgpack(&rmp_serde::to_vec_named(&compact_json).unwrap()).unwrap();
        let compact_cap = compact.sglang_managed.unwrap();
        assert!(compact_cap.supports_layout("sglang_native_manifest_v1"));
        assert!(compact_cap.supports_layout("sglang_native_manifest_v2"));
        assert!(!compact_cap.supports_layout("sglang_native_manifest_v99"));
    }

    #[test]
    fn ready_response_defaults_missing_managed_envelope_and_preserves_b64() {
        let ready = default_ready_response();
        let mut value = serde_json::to_value(ready).unwrap();
        value["sglang_managed"] = serde_json::json!({
            "version": 1,
            "role": "decode",
            "layout": "sglang_native_manifest_v1",
        });
        let legacy: EngineCoreReadyResponse =
            decode_msgpack(&rmp_serde::to_vec_named(&value).unwrap()).unwrap();
        let legacy_cap = legacy.sglang_managed.expect("managed capability");
        assert_eq!(legacy_cap.envelope, None);

        value["sglang_managed"]["envelope"] = "b64".into();
        let modern: EngineCoreReadyResponse =
            decode_msgpack(&rmp_serde::to_vec_named(&value).unwrap()).unwrap();
        let modern_cap = modern.sglang_managed.expect("managed capability");
        assert_eq!(modern_cap.envelope.as_deref(), Some("b64"));
    }
}
