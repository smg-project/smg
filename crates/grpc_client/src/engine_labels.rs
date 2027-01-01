//! The labels a host keeps of a worker, as its engine reports them: each engine family's model info
//! and server info answers as one flat map of strings.

use std::collections::HashMap;

use openai_protocol::worker::ConstrainedDecoding;
use smg_worker::{
    labels::{flat_labels, SUPPORTS_VISION_LABEL},
    pd::prepared_input,
};
use tracing::warn;

use crate::{
    media_identity::sglang as media_contract, mlx_proto, sglang_proto, tokenspeed_proto,
    trtllm_proto, vllm_proto,
};

/// One engine family's model info answer.
pub enum ModelInfo {
    Sglang(Box<sglang_proto::GetModelInfoResponse>),
    Vllm(vllm_proto::GetModelInfoResponse),
    Trtllm(trtllm_proto::GetModelInfoResponse),
    Mlx(mlx_proto::GetModelInfoResponse),
    TokenSpeed(Box<tokenspeed_proto::GetModelInfoResponse>),
}

/// One engine family's server info answer.
pub enum ServerInfo {
    Sglang(Box<sglang_proto::GetServerInfoResponse>),
    Vllm(Box<vllm_proto::GetServerInfoResponse>),
    Trtllm(trtllm_proto::GetServerInfoResponse),
    Mlx(mlx_proto::GetServerInfoResponse),
    TokenSpeed(Box<tokenspeed_proto::GetServerInfoResponse>),
}

impl ModelInfo {
    pub fn to_labels(&self) -> HashMap<String, String> {
        match self {
            // The vLLM servicer computes `supports_vision` itself, so its `false` is a fact; when
            // that computation fails it also reports `false`, and the vision model is refused
            // images.
            ModelInfo::Vllm(info) => flat_labels(info),
            ModelInfo::Sglang(info) => without_unset_vision(flat_labels(info)),
            ModelInfo::Trtllm(info) => without_unset_vision(flat_labels(info)),
            ModelInfo::Mlx(info) => without_unset_vision(flat_labels(info)),
            ModelInfo::TokenSpeed(info) => without_unset_vision(flat_labels(info)),
        }
    }
}

/// A proto3 `bool` cannot tell "unset" from `false`, and SGLang's and TokenSpeed's servicers may
/// send a default `false`; for every runtime but vLLM a `false` is dropped as no verdict.
fn without_unset_vision(mut labels: HashMap<String, String>) -> HashMap<String, String> {
    if labels
        .get(SUPPORTS_VISION_LABEL)
        .is_some_and(|value| value == "false")
    {
        labels.remove(SUPPORTS_VISION_LABEL);
    }
    labels
}

impl ServerInfo {
    /// SGLang's `server_args` is a `prost_types::Struct` (not Serialize), so its keys are picked.
    pub fn to_labels(&self) -> HashMap<String, String> {
        match self {
            ServerInfo::Sglang(info) => {
                let mut labels = HashMap::new();
                if let Some(ref args) = info.server_args {
                    pick_prost_fields(&mut labels, args, SGLANG_GRPC_KEYS);
                }
                if !info.sglang_version.is_empty() {
                    labels.insert("version".to_string(), info.sglang_version.clone());
                }
                labels
            }
            ServerInfo::Vllm(info) => flat_labels(info),
            ServerInfo::Trtllm(info) => flat_labels(info),
            ServerInfo::Mlx(info) => flat_labels(info),
            ServerInfo::TokenSpeed(info) => {
                let mut labels = HashMap::new();
                if let Some(ref args) = info.server_args {
                    pick_prost_fields(&mut labels, args, TOKENSPEED_GRPC_KEYS);
                }
                // TokenSpeed's global request window is shared by its attention-DP ranks.
                labels.insert("enable_dp_attention".to_string(), "true".to_string());
                if !info.tokenspeed_version.is_empty() {
                    labels.insert("version".to_string(), info.tokenspeed_version.clone());
                }
                // "" is no declaration.
                if !info.constrained_decoding.is_empty() {
                    labels.insert(
                        ConstrainedDecoding::LABEL.to_string(),
                        info.constrained_decoding.clone(),
                    );
                }
                if let Some(ref sched) = info.scheduler_info {
                    let texts = ["shm_namespace_id", "peer_prefix_identity"];
                    pick_prost_fields(&mut labels, sched, &texts);
                    for key in ["cache_trace_epochs", "peer_prefix_endpoints"] {
                        if let Some(listed) = listed_strings(sched, key) {
                            labels.insert(key.to_string(), listed);
                        }
                    }
                }
                labels
            }
        }
    }
}

const SGLANG_GRPC_KEYS: &[&str] = &[
    prepared_input::CAPABILITY_LABEL,
    prepared_input::PAIRING_KEY_LABEL,
    "multimodal_encoder_dtype",
    media_contract::LABEL,
    "mm_processor",
    "mm_media_ref_schemes",
    "model_path",
    "served_model_name",
    "tokenizer_path",
    "tp_size",
    "dp_size",
    "pp_size",
    "context_length",
    "max_total_tokens",
    "max_running_requests",
    "enable_dp_attention",
    "attn_dp_size",
    "load_balance_method",
    "disaggregation_mode",
    "is_embedding",
    "vocab_size",
    "weight_version",
    "disaggregation_transfer_backend",
    "disaggregation_bootstrap_port",
    "kv_cache_dtype",
    "page_size",
    "attention_backend",
    "dsv4_attn_backend",
    "dtype",
    "model_dtype",
    "pairing_protocol",
    "mm_item_limits",
    // `reasoning_parser` is the per-model parser override, so the engine's reasoning parser has a
    // name of its own.
    "engine_reasoning_parser",
    "constrained_decoding_start",
    "structural_tag_vocabulary",
    // In `server_args` a servicer's `false` vision verdict is deliberate, unlike the proto3
    // `GetModelInfo.supports_vision` bool.
    "supports_vision",
    "cache_partition_fields",
];

/// TokenSpeed spells its parallelism `attn_tp_size` / `pipeline_parallel_size` /
/// `data_parallel_size`; `normalize_grpc_keys` folds those into `tp_size` / `pp_size` / `dp_size`.
const TOKENSPEED_GRPC_KEYS: &[&str] = &[
    "model",
    "served_model_name",
    "tokenizer",
    "tp_size",
    "attn_tp_size",
    "dp_size",
    "data_parallel_size",
    "pp_size",
    "pipeline_parallel_size",
    "context_length",
    "max_total_tokens",
    // TokenSpeed's spelling of the scheduler's running window; the fleet
    // capacity accounting and the PD admission gate read either name.
    "max_num_seqs",
    "max_running_requests",
    "load_balance_method",
    "is_embedding",
    "vocab_size",
    "weight_version",
    // TokenSpeed has no page size: its KV layout is the cache contract exchanged at rendezvous.
    "disaggregation_mode",
    "disaggregation_transfer_backend",
    "disaggregation_bootstrap_port",
    "kv_cache_dtype",
    "attention_backend",
    "pairing_protocol",
    "mm_item_limits",
    "engine_reasoning_parser",
    "constrained_decoding_start",
    "structural_tag_vocabulary",
    "rl.control_url",
    "rl.pause_modes",
    "rl.update_from",
    "rl.abort",
    "rl.flush_cache",
    "rl.sleep_wake",
    "rl.reports_weight_version",
];

/// The strings listed under `key`, as JSON; `None` where one is empty or there is none.
fn listed_strings(s: &prost_types::Struct, key: &str) -> Option<String> {
    let Some(prost_types::value::Kind::ListValue(list)) = &s.fields.get(key)?.kind else {
        return None;
    };
    let texts: Option<Vec<&str>> = list
        .values
        .iter()
        .map(|value| match &value.kind {
            Some(prost_types::value::Kind::StringValue(text)) if !text.is_empty() => {
                Some(text.as_str())
            }
            _ => None,
        })
        .collect();
    let texts = texts.filter(|texts| !texts.is_empty())?;
    Some(serde_json::json!(texts).to_string())
}

const I64_UPPER_BOUND: f64 = -(i64::MIN as f64);
const DP_WIDTH_KEYS: [&str; 3] = ["dp_size", "attn_dp_size", "data_parallel_size"];

fn pick_prost_fields(labels: &mut HashMap<String, String>, s: &prost_types::Struct, keys: &[&str]) {
    let mut bad_dp_width = false;
    for key in keys {
        if let Some(val) = s.fields.get(*key) {
            if let Some(ref kind) = val.kind {
                match kind {
                    prost_types::value::Kind::StringValue(s) if !s.is_empty() && s != "null" => {
                        labels.insert((*key).to_string(), s.clone());
                    }
                    prost_types::value::Kind::NumberValue(n) if !n.is_finite() => {
                        warn!(
                            key = *key,
                            value = %n,
                            "omitting non-finite numeric gRPC server_args label"
                        );
                        if DP_WIDTH_KEYS.contains(key) {
                            bad_dp_width = true;
                        }
                    }
                    prost_types::value::Kind::NumberValue(n) if *n != 0.0 => {
                        let formatted =
                            if *n >= i64::MIN as f64 && *n < I64_UPPER_BOUND && n.fract() == 0.0 {
                                (*n as i64).to_string()
                            } else {
                                n.to_string()
                            };
                        labels.insert((*key).to_string(), formatted);
                    }
                    prost_types::value::Kind::BoolValue(b) => {
                        labels.insert((*key).to_string(), b.to_string());
                    }
                    _ => {}
                }
            }
        }
    }
    if bad_dp_width {
        let mut dropped = Vec::new();
        for dp_key in DP_WIDTH_KEYS {
            if labels.remove(dp_key).is_some() {
                dropped.push(dp_key);
            }
        }
        if dropped.is_empty() {
            warn!("non-finite DP width in gRPC server_args; omitting every DP width label");
        } else {
            warn!(
                dropped_keys = ?dropped,
                "non-finite DP width in gRPC server_args; omitting every DP width label"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};

    use super::{pick_prost_fields, ModelInfo, ServerInfo, SUPPORTS_VISION_LABEL};
    use crate::{sglang_proto, tokenspeed_proto, trtllm_proto, vllm_proto};

    #[test]
    fn vllm_ec_capabilities_flatten_into_labels() {
        let info = ServerInfo::Vllm(Box::new(vllm_proto::GetServerInfoResponse {
            supports_ec_transfer: true,
            ec_connector: "ECCPUConnector".into(),
            ec_role: "ec_producer".into(),
            ..Default::default()
        }));
        let labels = info.to_labels();
        assert_eq!(labels["ec_connector"], "ECCPUConnector");
        assert_eq!(labels["ec_role"], "ec_producer");
    }

    #[test]
    fn vllm_cache_partition_fields_flatten_into_a_label() {
        let info = ServerInfo::Vllm(Box::new(vllm_proto::GetServerInfoResponse {
            cache_partition_fields: "cache_salt".into(),
            ..Default::default()
        }));
        assert_eq!(info.to_labels()["cache_partition_fields"], "cache_salt");
        let older = ServerInfo::Vllm(Box::default()).to_labels();
        assert!(!older.contains_key("cache_partition_fields"));
    }

    #[test]
    fn vllm_item_hints_flatten_into_a_label() {
        let info = ServerInfo::Vllm(Box::new(vllm_proto::GetServerInfoResponse {
            mm_item_hints: true,
            mm_item_detail: true,
            ..Default::default()
        }));
        let labels = info.to_labels();
        assert_eq!(labels["mm_item_hints"], "true");
        assert_eq!(labels["mm_item_detail"], "true");
        let without = ServerInfo::Vllm(Box::default()).to_labels();
        assert_eq!(without["mm_item_hints"], "false");
        assert_eq!(without["mm_item_detail"], "false");
    }

    #[test]
    fn server_info_to_labels_vllm_carries_the_engines_item_limits() {
        let info = ServerInfo::Vllm(Box::new(vllm_proto::GetServerInfoResponse {
            server_type: "vllm-grpc".to_string(),
            mm_item_limits: "image=8,video=2".to_string(),
            mm_encoder_budget: 192_000,
            ..Default::default()
        }));
        let labels = info.to_labels();
        assert_eq!(
            labels.get("mm_item_limits").map(String::as_str),
            Some("image=8,video=2")
        );
        assert_eq!(
            labels.get("mm_encoder_budget").map(String::as_str),
            Some("192000")
        );
        let text_only = ServerInfo::Vllm(Box::default()).to_labels();
        assert!(!text_only.contains_key("mm_item_limits"));
        assert!(!text_only.contains_key("mm_encoder_budget"));
    }

    #[test]
    fn server_info_to_labels_carries_where_the_engine_starts_a_grammar() {
        let info = ServerInfo::Vllm(Box::new(vllm_proto::GetServerInfoResponse {
            engine_reasoning_parser: "glm45".to_string(),
            constrained_decoding_start: "after_reasoning".to_string(),
            ..Default::default()
        }));
        let labels = info.to_labels();
        assert_eq!(
            labels.get("engine_reasoning_parser").map(String::as_str),
            Some("glm45")
        );
        assert_eq!(
            labels.get("constrained_decoding_start").map(String::as_str),
            Some("after_reasoning")
        );
        assert!(!labels.contains_key("reasoning_parser"));
        let silent = ServerInfo::Vllm(Box::default()).to_labels();
        assert!(!silent.contains_key("engine_reasoning_parser"));
        assert!(!silent.contains_key("constrained_decoding_start"));

        let trtllm = ServerInfo::Trtllm(trtllm_proto::GetServerInfoResponse {
            constrained_decoding_start: "first_token".to_string(),
            ..Default::default()
        })
        .to_labels();
        assert_eq!(
            trtllm.get("constrained_decoding_start").map(String::as_str),
            Some("first_token")
        );
        assert!(!ServerInfo::Trtllm(Default::default())
            .to_labels()
            .contains_key("constrained_decoding_start"));
    }

    #[test]
    fn server_info_to_labels_carries_the_structural_tag_vocabulary() {
        let vllm = ServerInfo::Vllm(Box::new(vllm_proto::GetServerInfoResponse {
            structural_tag_vocabulary: "older".to_string(),
            ..Default::default()
        }))
        .to_labels();
        assert_eq!(
            vllm.get("structural_tag_vocabulary").map(String::as_str),
            Some("older")
        );
        assert!(!ServerInfo::Vllm(Box::default())
            .to_labels()
            .contains_key("structural_tag_vocabulary"));

        let trtllm = ServerInfo::Trtllm(trtllm_proto::GetServerInfoResponse {
            structural_tag_vocabulary: "older".to_string(),
            ..Default::default()
        })
        .to_labels();
        assert_eq!(
            trtllm.get("structural_tag_vocabulary").map(String::as_str),
            Some("older")
        );
        assert!(!ServerInfo::Trtllm(Default::default())
            .to_labels()
            .contains_key("structural_tag_vocabulary"));

        let keyed = prost_types::Struct {
            fields: BTreeMap::from([(
                "structural_tag_vocabulary".to_string(),
                string_value("older"),
            )]),
        };
        let sglang = ServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
            server_args: Some(keyed.clone()),
            ..Default::default()
        }))
        .to_labels();
        assert_eq!(
            sglang.get("structural_tag_vocabulary").map(String::as_str),
            Some("older")
        );
        let tokenspeed =
            ServerInfo::TokenSpeed(Box::new(tokenspeed_proto::GetServerInfoResponse {
                server_args: Some(keyed),
                ..Default::default()
            }))
            .to_labels();
        assert_eq!(
            tokenspeed
                .get("structural_tag_vocabulary")
                .map(String::as_str),
            Some("older")
        );
        let silent = prost_types::Struct {
            fields: BTreeMap::from([("grammar_backend".to_string(), string_value("xgrammar"))]),
        };
        assert!(
            !ServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
                server_args: Some(silent.clone()),
                ..Default::default()
            }))
            .to_labels()
            .contains_key("structural_tag_vocabulary")
        );
        assert!(
            !ServerInfo::TokenSpeed(Box::new(tokenspeed_proto::GetServerInfoResponse {
                server_args: Some(silent),
                ..Default::default()
            }))
            .to_labels()
            .contains_key("structural_tag_vocabulary")
        );
    }

    #[test]
    fn server_info_to_labels_carries_the_engines_constrained_decoding_policy() {
        let info = ServerInfo::TokenSpeed(Box::new(tokenspeed_proto::GetServerInfoResponse {
            constrained_decoding: "always".to_string(),
            ..Default::default()
        }));
        assert_eq!(
            info.to_labels()
                .get("constrained_decoding")
                .map(String::as_str),
            Some("always")
        );
        let silent = ServerInfo::TokenSpeed(Box::default()).to_labels();
        assert!(!silent.contains_key("constrained_decoding"));
    }

    #[test]
    fn server_info_to_labels_sglang_keeps_the_servicers_own_vision_verdict() {
        let info = |verdict: Option<bool>| {
            let mut fields = BTreeMap::from([("tp_size".to_string(), number_value(2.0))]);
            if let Some(verdict) = verdict {
                fields.insert(
                    "supports_vision".to_string(),
                    prost_types::Value {
                        kind: Some(prost_types::value::Kind::BoolValue(verdict)),
                    },
                );
            }
            ServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
                server_args: Some(prost_types::Struct { fields }),
                ..Default::default()
            }))
        };
        assert_eq!(
            info(Some(false))
                .to_labels()
                .get(SUPPORTS_VISION_LABEL)
                .map(String::as_str),
            Some("false")
        );
        assert_eq!(
            info(Some(true))
                .to_labels()
                .get(SUPPORTS_VISION_LABEL)
                .map(String::as_str),
            Some("true")
        );
        let silent = info(None).to_labels();
        assert!(!silent.contains_key(SUPPORTS_VISION_LABEL));
        assert_eq!(silent.get("tp_size").map(String::as_str), Some("2"));
    }

    #[test]
    fn model_info_to_labels_keeps_only_a_deliberate_vision_verdict() {
        let vllm_text = ModelInfo::Vllm(vllm_proto::GetModelInfoResponse {
            supports_vision: false,
            ..Default::default()
        });
        assert_eq!(
            vllm_text
                .to_labels()
                .get(SUPPORTS_VISION_LABEL)
                .map(String::as_str),
            Some("false")
        );
        let vllm_vision = ModelInfo::Vllm(vllm_proto::GetModelInfoResponse {
            supports_vision: true,
            ..Default::default()
        });
        assert_eq!(
            vllm_vision
                .to_labels()
                .get(SUPPORTS_VISION_LABEL)
                .map(String::as_str),
            Some("true")
        );

        let sglang_unset = ModelInfo::Sglang(Box::default());
        assert!(!sglang_unset.to_labels().contains_key(SUPPORTS_VISION_LABEL));
        let sglang_vision = ModelInfo::Sglang(Box::new(sglang_proto::GetModelInfoResponse {
            supports_vision: true,
            ..Default::default()
        }));
        assert_eq!(
            sglang_vision
                .to_labels()
                .get(SUPPORTS_VISION_LABEL)
                .map(String::as_str),
            Some("true")
        );

        let tokenspeed_unset = ModelInfo::TokenSpeed(Box::default());
        assert!(!tokenspeed_unset
            .to_labels()
            .contains_key(SUPPORTS_VISION_LABEL));
        assert_eq!(
            ModelInfo::Sglang(Box::new(sglang_proto::GetModelInfoResponse {
                is_generation: false,
                ..Default::default()
            }))
            .to_labels()
            .get("is_generation")
            .map(String::as_str),
            Some("false")
        );
    }

    fn string_value(s: &str) -> prost_types::Value {
        prost_types::Value {
            kind: Some(prost_types::value::Kind::StringValue(s.to_string())),
        }
    }

    fn list_value(texts: [&str; 2]) -> prost_types::Value {
        let values = texts.map(string_value).to_vec();
        prost_types::Value {
            kind: Some(prost_types::value::Kind::ListValue(
                prost_types::ListValue { values },
            )),
        }
    }

    fn number_value(n: f64) -> prost_types::Value {
        prost_types::Value {
            kind: Some(prost_types::value::Kind::NumberValue(n)),
        }
    }

    #[test]
    fn server_info_to_labels_vllm_carries_the_running_window() {
        let info = ServerInfo::Vllm(Box::new(vllm_proto::GetServerInfoResponse {
            kv_connector: "NixlConnector".to_string(),
            max_num_seqs: 64,
            ..Default::default()
        }));
        let labels = info.to_labels();
        assert_eq!(labels.get("max_num_seqs").map(String::as_str), Some("64"));
        assert_eq!(
            labels.get("kv_connector").map(String::as_str),
            Some("NixlConnector")
        );

        let unknown = ServerInfo::Vllm(Box::default());
        assert!(!unknown.to_labels().contains_key("max_num_seqs"));
    }

    #[test]
    fn server_info_to_labels_tokenspeed_picks_curated_keys_and_version() {
        let info = ServerInfo::TokenSpeed(Box::new(tokenspeed_proto::GetServerInfoResponse {
            server_args: Some(prost_types::Struct {
                fields: BTreeMap::from([
                    ("model".to_string(), string_value("Qwen/Qwen3-8B")),
                    ("tokenizer".to_string(), string_value("Qwen/Qwen3-8B")),
                    ("tp_size".to_string(), number_value(2.0)),
                    ("max_total_tokens".to_string(), number_value(8192.0)),
                    ("disaggregation_mode".to_string(), string_value("prefill")),
                    (
                        "disaggregation_transfer_backend".to_string(),
                        string_value("mooncake"),
                    ),
                    (
                        "disaggregation_bootstrap_port".to_string(),
                        number_value(8998.0),
                    ),
                    ("kv_cache_dtype".to_string(), string_value("auto")),
                    ("attention_backend".to_string(), string_value("flashinfer")),
                    ("pipeline_parallel_size".to_string(), number_value(2.0)),
                    (
                        "rl.control_url".to_string(),
                        string_value("http://10.0.0.5:40100"),
                    ),
                    (
                        "rl.pause_modes".to_string(),
                        string_value("wait,abort,keep"),
                    ),
                    (
                        "rl.reports_weight_version".to_string(),
                        string_value("true"),
                    ),
                    ("mm_item_limits".to_string(), string_value("image=4")),
                    ("host".to_string(), string_value("127.0.0.1")),
                ]),
            }),
            scheduler_info: Some(prost_types::Struct {
                fields: BTreeMap::from([
                    ("status".to_string(), string_value("ready")),
                    (
                        "cache_trace_epochs".to_string(),
                        list_value(["replica-one", "replica-two"]),
                    ),
                    (
                        "peer_prefix_endpoints".to_string(),
                        list_value(["10.0.0.5:7100", "10.0.0.5:7100/1"]),
                    ),
                    ("peer_prefix_identity".to_string(), string_value("0a1b")),
                ]),
            }),
            active_requests: 3,
            uptime_seconds: 12.5,
            max_total_num_tokens: 8192,
            tokenspeed_version: "0.1.0".to_string(),
            ..Default::default()
        }));

        let labels = info.to_labels();

        assert_eq!(
            labels.get("model").map(String::as_str),
            Some("Qwen/Qwen3-8B")
        );
        assert_eq!(
            labels.get("tokenizer").map(String::as_str),
            Some("Qwen/Qwen3-8B")
        );
        assert_eq!(labels.get("tp_size").map(String::as_str), Some("2"));
        assert_eq!(
            labels.get("max_total_tokens").map(String::as_str),
            Some("8192")
        );
        assert_eq!(labels.get("version").map(String::as_str), Some("0.1.0"));
        assert_eq!(
            labels.get("cache_trace_epochs").map(String::as_str),
            Some(r#"["replica-one","replica-two"]"#)
        );
        assert_eq!(
            labels.get("peer_prefix_endpoints").map(String::as_str),
            Some(r#"["10.0.0.5:7100","10.0.0.5:7100/1"]"#)
        );
        assert_eq!(
            labels.get("peer_prefix_identity").map(String::as_str),
            Some("0a1b")
        );
        assert!(!labels.contains_key("host"));
        assert_eq!(
            labels.get("disaggregation_mode").map(String::as_str),
            Some("prefill")
        );
        assert_eq!(
            labels
                .get("disaggregation_transfer_backend")
                .map(String::as_str),
            Some("mooncake")
        );
        assert_eq!(
            labels
                .get("disaggregation_bootstrap_port")
                .map(String::as_str),
            Some("8998")
        );
        assert_eq!(
            labels.get("kv_cache_dtype").map(String::as_str),
            Some("auto")
        );
        assert_eq!(
            labels.get("attention_backend").map(String::as_str),
            Some("flashinfer")
        );
        assert_eq!(
            labels.get("pipeline_parallel_size").map(String::as_str),
            Some("2")
        );
        assert_eq!(
            labels.get("rl.control_url").map(String::as_str),
            Some("http://10.0.0.5:40100")
        );
        assert_eq!(
            labels.get("rl.pause_modes").map(String::as_str),
            Some("wait,abort,keep")
        );
        assert_eq!(
            labels.get("rl.reports_weight_version").map(String::as_str),
            Some("true")
        );
        assert_eq!(
            labels.get("mm_item_limits").map(String::as_str),
            Some("image=4")
        );
        assert!(!labels.contains_key("status"));
        assert!(!labels.contains_key("active_requests"));
        assert!(!labels.contains_key("uptime_seconds"));
    }

    #[test]
    fn server_info_to_labels_tokenspeed_carries_where_the_engine_starts_a_grammar() {
        let info = ServerInfo::TokenSpeed(Box::new(tokenspeed_proto::GetServerInfoResponse {
            server_args: Some(prost_types::Struct {
                fields: BTreeMap::from([
                    ("reasoning_parser".to_string(), string_value("kimi_k25")),
                    (
                        "engine_reasoning_parser".to_string(),
                        string_value("kimi_k25"),
                    ),
                    (
                        "constrained_decoding_start".to_string(),
                        string_value("first_token"),
                    ),
                ]),
            }),
            ..Default::default()
        }));

        let labels = info.to_labels();

        assert_eq!(
            labels.get("engine_reasoning_parser").map(String::as_str),
            Some("kimi_k25")
        );
        assert_eq!(
            labels.get("constrained_decoding_start").map(String::as_str),
            Some("first_token")
        );
        assert!(!labels.contains_key("reasoning_parser"));

        let silent = ServerInfo::TokenSpeed(Box::new(tokenspeed_proto::GetServerInfoResponse {
            server_args: Some(prost_types::Struct {
                fields: BTreeMap::from([(
                    "reasoning_parser".to_string(),
                    string_value("kimi_k25"),
                )]),
            }),
            ..Default::default()
        }))
        .to_labels();
        assert!(!silent.contains_key("engine_reasoning_parser"));
        assert!(!silent.contains_key("constrained_decoding_start"));
        assert!(!silent.contains_key("reasoning_parser"));
    }

    /// SGLang server facts expose routing capabilities while filtering secrets.
    #[test]
    fn server_info_to_labels_sglang_picks_curated_keys_and_version() {
        let info = ServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
            server_args: Some(prost_types::Struct {
                fields: BTreeMap::from([
                    ("model_path".to_string(), string_value("Qwen/Qwen3-8B")),
                    ("dp_size".to_string(), number_value(4.0)),
                    (
                        "is_embedding".to_string(),
                        prost_types::Value {
                            kind: Some(prost_types::value::Kind::BoolValue(false)),
                        },
                    ),
                    (
                        "disaggregation_transfer_backend".to_string(),
                        string_value("nixl"),
                    ),
                    (
                        "disaggregation_bootstrap_port".to_string(),
                        number_value(8998.0),
                    ),
                    ("kv_cache_dtype".to_string(), string_value("fp8_e5m2")),
                    ("page_size".to_string(), number_value(64.0)),
                    ("attention_backend".to_string(), string_value("fa3")),
                    ("pairing_protocol".to_string(), string_value("kv-v1")),
                    (
                        "mm_item_limits".to_string(),
                        string_value("image=1,video=1"),
                    ),
                    (
                        "multimodal_encoder_dtype".to_string(),
                        string_value("bfloat16"),
                    ),
                    (
                        "cache_partition_fields".to_string(),
                        string_value("cache_salt,extra_key"),
                    ),
                    ("api_key".to_string(), string_value("secret")),
                ]),
            }),
            sglang_version: "0.4.0".to_string(),
            ..Default::default()
        }));

        let labels = info.to_labels();

        assert_eq!(
            labels.get("model_path").map(String::as_str),
            Some("Qwen/Qwen3-8B")
        );
        assert_eq!(labels.get("dp_size").map(String::as_str), Some("4"));
        // Booleans are kept even when false (embedding detection relies on it).
        assert_eq!(
            labels.get("is_embedding").map(String::as_str),
            Some("false")
        );
        assert_eq!(labels.get("version").map(String::as_str), Some("0.4.0"));
        assert!(!labels.contains_key("api_key"));
        assert_eq!(
            labels.get("multimodal_encoder_dtype").map(String::as_str),
            Some("bfloat16")
        );
        assert_eq!(
            labels
                .get("disaggregation_transfer_backend")
                .map(String::as_str),
            Some("nixl")
        );
        assert_eq!(
            labels
                .get("disaggregation_bootstrap_port")
                .map(String::as_str),
            Some("8998")
        );
        assert_eq!(
            labels.get("kv_cache_dtype").map(String::as_str),
            Some("fp8_e5m2")
        );
        assert_eq!(labels.get("page_size").map(String::as_str), Some("64"));
        assert_eq!(
            labels.get("attention_backend").map(String::as_str),
            Some("fa3")
        );
        assert_eq!(
            labels.get("pairing_protocol").map(String::as_str),
            Some("kv-v1")
        );
        assert_eq!(
            labels.get("mm_item_limits").map(String::as_str),
            Some("image=1,video=1")
        );
        assert_eq!(
            labels.get("cache_partition_fields").map(String::as_str),
            Some("cache_salt,extra_key")
        );
    }

    #[test]
    fn server_info_to_labels_sglang_carries_where_the_engine_starts_a_grammar() {
        let info = ServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
            server_args: Some(prost_types::Struct {
                fields: BTreeMap::from([
                    ("reasoning_parser".to_string(), string_value("qwen3")),
                    ("engine_reasoning_parser".to_string(), string_value("qwen3")),
                    (
                        "constrained_decoding_start".to_string(),
                        string_value("after_reasoning"),
                    ),
                ]),
            }),
            ..Default::default()
        }));

        let labels = info.to_labels();

        assert_eq!(
            labels.get("engine_reasoning_parser").map(String::as_str),
            Some("qwen3")
        );
        assert_eq!(
            labels.get("constrained_decoding_start").map(String::as_str),
            Some("after_reasoning")
        );
        assert!(
            !labels.contains_key("reasoning_parser"),
            "the engine's parser argument is not the router's parser override"
        );

        let silent = ServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
            server_args: Some(prost_types::Struct {
                fields: BTreeMap::from([("reasoning_parser".to_string(), string_value("qwen3"))]),
            }),
            ..Default::default()
        }))
        .to_labels();
        assert!(!silent.contains_key("engine_reasoning_parser"));
        assert!(!silent.contains_key("constrained_decoding_start"));
        assert!(!silent.contains_key("reasoning_parser"));
    }

    #[test]
    fn model_info_to_labels_tokenspeed_flat_serializes_skipping_empty_and_zero() {
        let info = ModelInfo::TokenSpeed(Box::new(tokenspeed_proto::GetModelInfoResponse {
            model_path: "Qwen/Qwen3-8B".to_string(),
            tokenizer_path: String::new(), // empty — skipped
            served_model_name: "qwen3-8b".to_string(),
            architectures: vec!["Qwen3ForCausalLM".to_string()],
            max_context_length: 32768,
            vocab_size: 151_936,
            pad_token_id: 0, // zero — skipped
            supports_vision: false,
            supports_multimodal: false,
            ..Default::default()
        }));

        let labels = info.to_labels();

        assert_eq!(
            labels.get("model_path").map(String::as_str),
            Some("Qwen/Qwen3-8B")
        );
        assert_eq!(
            labels.get("served_model_name").map(String::as_str),
            Some("qwen3-8b")
        );
        assert_eq!(
            labels.get("max_context_length").map(String::as_str),
            Some("32768")
        );
        assert_eq!(labels.get("vocab_size").map(String::as_str), Some("151936"));
        assert_eq!(
            labels.get("architectures").map(String::as_str),
            Some(r#"["Qwen3ForCausalLM"]"#)
        );
        assert!(!labels.contains_key("supports_vision"));
        assert_eq!(
            labels.get("supports_multimodal").map(String::as_str),
            Some("false")
        );
        assert!(!labels.contains_key("tokenizer_path"));
        assert!(!labels.contains_key("pad_token_id"));
    }

    const TWO_TO_63: f64 = 9_223_372_036_854_775_808.0;
    const LARGEST_I64_F64: f64 = 9_223_372_036_854_774_784.0;

    fn number_struct(entries: &[(&str, f64)]) -> prost_types::Struct {
        prost_types::Struct {
            fields: entries
                .iter()
                .map(|&(k, v)| (k.to_string(), number_value(v)))
                .collect::<BTreeMap<_, _>>(),
        }
    }

    fn capture_warnings(f: impl FnOnce()) -> Vec<String> {
        use std::{
            fmt,
            sync::{Arc, Mutex},
        };

        use tracing::{
            field::{Field, Visit},
            span::{Attributes, Id, Record},
            subscriber, Event, Level, Metadata, Subscriber,
        };

        struct Collector(Arc<Mutex<Vec<String>>>);
        struct Line(String);

        impl Visit for Line {
            fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
                if !self.0.is_empty() {
                    self.0.push(' ');
                }
                self.0.push_str(&format!("{}={value:?}", field.name()));
            }
        }

        impl Subscriber for Collector {
            fn enabled(&self, metadata: &Metadata<'_>) -> bool {
                *metadata.level() <= Level::WARN
            }
            fn new_span(&self, _: &Attributes<'_>) -> Id {
                Id::from_u64(1)
            }
            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}
            fn event(&self, event: &Event<'_>) {
                if *event.metadata().level() == Level::WARN {
                    let mut line = Line(String::new());
                    event.record(&mut line);
                    if let Ok(mut guard) = self.0.lock() {
                        guard.push(line.0);
                    }
                }
            }
            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}
        }

        let buf = Arc::new(Mutex::new(Vec::new()));
        // While one dispatcher is registered, tracing caches the answer of whichever thread
        // reaches a callsite first; a second dispatcher makes it ask every registered one.
        let _second = tracing::Dispatch::new(subscriber::NoSubscriber::default());
        subscriber::with_default(Collector(Arc::clone(&buf)), f);
        buf.lock().map(|guard| guard.clone()).unwrap_or_default()
    }

    #[test]
    fn a_picked_zero_is_left_out_and_a_fraction_is_kept_whole() {
        let subnormal = f64::MIN_POSITIVE / 2.0;
        let report = number_struct(&[
            ("unset", 0.0),
            ("neg_zero", -0.0),
            ("whole", 8.0),
            ("part", 0.5),
            ("neg_frac", -0.5),
            ("mixed_pos", 1.25),
            ("mixed_neg", -3.75),
            ("subnormal", subnormal),
        ]);
        let mut labels = HashMap::new();
        let warnings = capture_warnings(|| {
            pick_prost_fields(
                &mut labels,
                &report,
                &[
                    "unset",
                    "neg_zero",
                    "whole",
                    "part",
                    "neg_frac",
                    "mixed_pos",
                    "mixed_neg",
                    "subnormal",
                ],
            );
        });
        assert!(warnings.is_empty(), "finite values must not warn");
        assert_eq!(labels.get("unset"), None);
        assert_eq!(labels.get("neg_zero"), None);
        assert_eq!(labels.get("whole").map(String::as_str), Some("8"));
        assert_eq!(labels.get("part").map(String::as_str), Some("0.5"));
        assert_eq!(labels.get("neg_frac").map(String::as_str), Some("-0.5"));
        assert_eq!(labels.get("mixed_pos").map(String::as_str), Some("1.25"));
        assert_eq!(labels.get("mixed_neg").map(String::as_str), Some("-3.75"));
        assert_eq!(
            labels.get("subnormal").map(String::as_str),
            Some(subnormal.to_string().as_str())
        );
    }

    #[test]
    fn non_finite_numbers_are_omitted_and_warned_by_pick_prost_fields_and_server_info() {
        let report = number_struct(&[
            ("nan", f64::NAN),
            ("neg_nan", -f64::NAN),
            ("pos_inf", f64::INFINITY),
            ("neg_inf", f64::NEG_INFINITY),
            ("ok", 16.0),
            ("dp_size", 2.0),
            ("context_length", f64::NAN),
        ]);
        let mut labels = HashMap::new();
        let warnings = capture_warnings(|| {
            pick_prost_fields(
                &mut labels,
                &report,
                &[
                    "nan",
                    "neg_nan",
                    "pos_inf",
                    "neg_inf",
                    "ok",
                    "dp_size",
                    "context_length",
                ],
            );
        });
        assert_eq!(labels.get("nan"), None);
        assert_eq!(labels.get("neg_nan"), None);
        assert_eq!(labels.get("pos_inf"), None);
        assert_eq!(labels.get("neg_inf"), None);
        assert_eq!(labels.get("context_length"), None);
        assert_eq!(labels.get("ok").map(String::as_str), Some("16"));
        assert_eq!(
            labels.get("dp_size").map(String::as_str),
            Some("2"),
            "non-DP non-finite key must not clear a valid dp_size"
        );
        assert_eq!(warnings.len(), 5);
        assert!(warnings
            .iter()
            .any(|w| w.contains("key=\"context_length\"") && w.contains("value=NaN")));
        assert!(warnings
            .iter()
            .any(|w| w.contains("key=\"pos_inf\"") && w.contains("value=inf")));
        assert!(warnings
            .iter()
            .any(|w| w.contains("key=\"neg_inf\"") && w.contains("value=-inf")));

        let sglang = ServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
            server_args: Some(number_struct(&[
                ("tp_size", f64::NAN),
                ("dp_size", f64::INFINITY),
                ("pp_size", f64::NEG_INFINITY),
                ("page_size", 16.0),
            ])),
            ..Default::default()
        }))
        .to_labels();
        assert!(!sglang.contains_key("tp_size"));
        assert!(!sglang.contains_key("dp_size"));
        assert!(!sglang.contains_key("pp_size"));
        assert_eq!(sglang.get("page_size").map(String::as_str), Some("16"));

        let ts = ServerInfo::TokenSpeed(Box::new(tokenspeed_proto::GetServerInfoResponse {
            server_args: Some(number_struct(&[
                ("context_length", f64::NAN),
                ("max_total_tokens", f64::INFINITY),
                ("vocab_size", 32000.0),
            ])),
            ..Default::default()
        }))
        .to_labels();
        assert!(!ts.contains_key("context_length"));
        assert!(!ts.contains_key("max_total_tokens"));
        assert_eq!(ts.get("vocab_size").map(String::as_str), Some("32000"));
    }

    #[test]
    fn non_finite_dp_width_key_drops_sibling_dp_factors_to_disable_rank_expansion() {
        use smg_worker::labels::routing_dp_width_from_labels;

        // SGLang: dp_size=2 with attn_dp_size=NaN (and reversed order) must emit no DP width keys.
        for (dp, attn, dropped_sibling) in [
            (2.0, f64::NAN, "dp_size"),
            (f64::NAN, 2.0, "attn_dp_size"),
            (2.0, f64::INFINITY, "dp_size"),
        ] {
            let mut fields =
                number_struct(&[("dp_size", dp), ("attn_dp_size", attn), ("page_size", 16.0)])
                    .fields;
            fields.insert(
                "enable_dp_attention".to_string(),
                prost_types::Value {
                    kind: Some(prost_types::value::Kind::BoolValue(true)),
                },
            );
            let mut labels = HashMap::new();
            let warnings = capture_warnings(|| {
                labels = ServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
                    server_args: Some(prost_types::Struct { fields }),
                    ..Default::default()
                }))
                .to_labels();
            });
            assert!(!labels.contains_key("dp_size"));
            assert!(!labels.contains_key("attn_dp_size"));
            assert_eq!(routing_dp_width_from_labels(&labels), Ok(None));
            assert_eq!(labels.get("page_size").map(String::as_str), Some("16"));
            let expected_dropped = format!("dropped_keys=[{dropped_sibling:?}]");
            assert!(
                warnings.iter().any(|w| w.contains(&expected_dropped)),
                "expected sibling-drop warning containing {expected_dropped}, got {warnings:?}"
            );
        }

        // Ignored engine DP keys do not trigger rejection: SGLang ignores `data_parallel_size`,
        // TokenSpeed ignores `attn_dp_size`.
        let mut sglang_ignored = HashMap::new();
        let sglang_warnings = capture_warnings(|| {
            sglang_ignored = ServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
                server_args: Some(number_struct(&[
                    ("data_parallel_size", f64::NAN),
                    ("attn_dp_size", 8.0),
                ])),
                ..Default::default()
            }))
            .to_labels();
        });
        assert!(sglang_warnings.is_empty(), "{sglang_warnings:?}");
        assert_eq!(
            sglang_ignored.get("attn_dp_size").map(String::as_str),
            Some("8")
        );
        let mut ts_ignored = HashMap::new();
        let ts_warnings = capture_warnings(|| {
            ts_ignored =
                ServerInfo::TokenSpeed(Box::new(tokenspeed_proto::GetServerInfoResponse {
                    server_args: Some(number_struct(&[
                        ("attn_dp_size", f64::NAN),
                        ("data_parallel_size", 8.0),
                    ])),
                    ..Default::default()
                }))
                .to_labels();
        });
        assert!(ts_warnings.is_empty(), "{ts_warnings:?}");
        assert_eq!(
            ts_ignored.get("data_parallel_size").map(String::as_str),
            Some("8")
        );

        // String sibling dp_size="2" alongside non-finite attn_dp_size is also dropped.
        let mut mixed = BTreeMap::new();
        mixed.insert("dp_size".to_string(), string_value("2"));
        mixed.insert("attn_dp_size".to_string(), number_value(f64::NAN));
        let labels = ServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
            server_args: Some(prost_types::Struct { fields: mixed }),
            ..Default::default()
        }))
        .to_labels();
        assert!(!labels.contains_key("dp_size"));
        assert!(!labels.contains_key("attn_dp_size"));
        assert_eq!(routing_dp_width_from_labels(&labels), Ok(None));

        // TokenSpeed: non-finite dp_size or data_parallel_size drops both DP width keys.
        for (dp, dp_alias) in [(2.0, f64::NAN), (f64::NEG_INFINITY, 2.0)] {
            let labels =
                ServerInfo::TokenSpeed(Box::new(tokenspeed_proto::GetServerInfoResponse {
                    server_args: Some(number_struct(&[
                        ("dp_size", dp),
                        ("data_parallel_size", dp_alias),
                        ("vocab_size", 32000.0),
                    ])),
                    ..Default::default()
                }))
                .to_labels();
            assert!(!labels.contains_key("dp_size"));
            assert!(!labels.contains_key("data_parallel_size"));
            assert_eq!(routing_dp_width_from_labels(&labels), Ok(None));
            assert_eq!(labels.get("vocab_size").map(String::as_str), Some("32000"));
        }

        // Lone non-finite DP width omits all DP keys without logging an empty `dropped_keys=[]`
        // or claiming rank expansion was disabled.
        let mut lone_labels = HashMap::new();
        let lone_warnings = capture_warnings(|| {
            lone_labels = ServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
                server_args: Some(number_struct(&[("dp_size", f64::NAN), ("page_size", 16.0)])),
                ..Default::default()
            }))
            .to_labels();
        });
        assert!(!lone_labels.contains_key("dp_size"));
        assert!(
            lone_warnings
                .iter()
                .any(|w| w.contains("omitting every DP width label")
                    && !w.contains("dropped_keys=")
                    && !w.contains("disabling rank expansion")),
            "expected accurate lone-DP-key warning, got {lone_warnings:?}"
        );
    }

    #[test]
    fn i64_out_of_range_floats_do_not_saturate_into_i64_bounds() {
        let below_i64_min = (-TWO_TO_63).next_down();
        let report = number_struct(&[
            ("two_to_63", TWO_TO_63),
            ("huge_pos", 1e20),
            ("below_min", below_i64_min),
            ("huge_neg", -1e20),
        ]);
        let mut labels = HashMap::new();
        pick_prost_fields(
            &mut labels,
            &report,
            &["two_to_63", "huge_pos", "below_min", "huge_neg"],
        );
        assert_ne!(
            labels.get("two_to_63").map(String::as_str),
            Some("9223372036854775807"),
            "2^63 must not saturate to i64::MAX"
        );
        assert_eq!(
            labels.get("two_to_63").map(String::as_str),
            Some(TWO_TO_63.to_string().as_str())
        );
        assert_eq!(
            labels.get("huge_pos").map(String::as_str),
            Some(1e20_f64.to_string().as_str())
        );
        assert_ne!(
            labels.get("below_min").map(String::as_str),
            Some("-9223372036854775808"),
            "values below i64::MIN must not saturate to i64::MIN"
        );
        assert_eq!(
            labels.get("below_min").map(String::as_str),
            Some(below_i64_min.to_string().as_str())
        );
        assert_eq!(
            labels.get("huge_neg").map(String::as_str),
            Some((-1e20_f64).to_string().as_str())
        );

        let sglang = ServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
            server_args: Some(number_struct(&[("max_total_tokens", TWO_TO_63)])),
            ..Default::default()
        }))
        .to_labels();
        assert_eq!(
            sglang.get("max_total_tokens").map(String::as_str),
            Some(TWO_TO_63.to_string().as_str())
        );
    }

    #[test]
    fn exact_i64_boundaries_and_integers_format_without_float_rounding() {
        let report = number_struct(&[
            ("largest_i64_f64", LARGEST_I64_F64),
            ("i64_min", -TWO_TO_63),
            ("neg_largest", -LARGEST_I64_F64),
            ("pos_one", 1.0),
            ("neg_one", -1.0),
            ("neg_int", -42.0),
            ("two_to_53", 9_007_199_254_740_992.0),
        ]);
        let mut labels = HashMap::new();
        pick_prost_fields(
            &mut labels,
            &report,
            &[
                "largest_i64_f64",
                "i64_min",
                "neg_largest",
                "pos_one",
                "neg_one",
                "neg_int",
                "two_to_53",
            ],
        );
        assert_eq!(
            labels.get("largest_i64_f64").map(String::as_str),
            Some("9223372036854774784")
        );
        assert_eq!(
            labels.get("i64_min").map(String::as_str),
            Some("-9223372036854775808")
        );
        assert_eq!(
            labels.get("neg_largest").map(String::as_str),
            Some("-9223372036854774784")
        );
        assert_eq!(labels.get("pos_one").map(String::as_str), Some("1"));
        assert_eq!(labels.get("neg_one").map(String::as_str), Some("-1"));
        assert_eq!(labels.get("neg_int").map(String::as_str), Some("-42"));
        assert_eq!(
            labels.get("two_to_53").map(String::as_str),
            Some("9007199254740992")
        );
    }
}
