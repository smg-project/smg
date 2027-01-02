use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Duration,
};

use smg_grpc_client::common_proto::NamedValue;

use crate::{
    engine::{
        check_nonneg_timing_ms, check_signed_timing_ms, Calibration, EngineParams, KvCacheGroup,
        LoadsLike, OutputSeed, TimingModel,
    },
    kv_zmq::{KvZmqConfig, Wire},
};

#[derive(Debug, Clone)]
pub struct Config {
    pub host: String,
    pub http_base_port: u16,
    pub http_count: u16,
    pub grpc_base_port: u16,
    pub grpc_count: u16,
    pub grpc_dp_size: u16,
    /// The scheduler proto the gRPC workers serve (`--grpc-wire`); exactly one, as the
    /// gateway tells a worker's runtime by the proto whose health check it answers.
    pub grpc_wire: SchedulerWire,
    pub zmq_wire: ZmqWire,
    pub zmq_handshake: Option<String>,
    pub zmq_count: u16,
    pub zmq_start_index: u32,
    pub zmq_step_ms: u64,
    pub zmq_lockstep: bool,
    pub zmq_disable_log_stats: bool,
    pub zmq_add_delay_ms: u64,
    pub model_id: String,
    pub tokenizer_path: String,
    pub advertised_tokenizer_path: Option<String>,
    pub tokenizer_bundle: Option<PathBuf>,
    pub default_sampling_params_json: String,
    pub gen_delay: Duration,
    pub output_tokens: u32,
    pub realistic: bool,
    pub engine: EngineParams,
    pub worker_kv_tokens: BTreeMap<String, u64>,
    pub worker_pass_time_scale: BTreeMap<String, f64>,
    pub worker_load_values: BTreeMap<String, Vec<NamedValue>>,
    pub server_args: BTreeMap<String, String>,
    pub weight_version: Option<String>,
    pub admin_port: Option<u16>,
    pub drain_timeout: Duration,
    pub context_length: u32,
    /// Zero, the default: the HTTP wires read a prompt by its text alone. When set, the HTTP
    /// generate routes also take a body past axum's 2 MiB default.
    pub media_tokens_per_item: u32,
    /// Tonic's 4 MiB default refuses a prompt's token ids sent as one `Generate`, while the engine
    /// servicers run without a limit, so none is the default.
    pub grpc_max_message_bytes: usize,
    pub grpc_kv_events: bool,
    pub grpc_api_key: Option<ApiKey>,
    pub kv_events_zmq_base_port: Option<u16>,
    /// First ROUTER replay port for contiguous DP layout (`pub_base + i` / `replay_base + i`).
    pub kv_events_zmq_replay_base_port: Option<u16>,
    pub kv_events_replay: bool,
    pub kv_events_topic: String,
    pub kv_events_buffer_steps: usize,
    pub kv_events_wire: Wire,
    pub loads_like: LoadsLike,
    pub step_reports: bool,
    pub supports_vision: Option<bool>,
    pub role: Option<Role>,
    pub kv_connector: KvConnector,
    pub encode_ms_per_item: u64,
    pub bootstrap_base_port: Option<u16>,
    pub prefill_engine: bool,
    pub pairing_protocol: Option<String>,
    pub replay: ReplayConfig,
}

#[derive(Clone, PartialEq, Eq)]
pub struct ApiKey(pub String);

impl std::fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ApiKey(<redacted>)")
    }
}

#[derive(Debug, Clone, Default)]
pub struct ReplayConfig {
    pub capture: Option<PathBuf>,
    pub script: Option<PathBuf>,
    pub record_upstream: Option<String>,
    pub record: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Prefill,
    Decode,
    Encode,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Encode => "encode",
        }
    }

    pub fn hosts_rendezvous(self) -> bool {
        matches!(self, Self::Prefill | Self::Encode)
    }
}

impl std::str::FromStr for Role {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw {
            "prefill" => Ok(Self::Prefill),
            "decode" => Ok(Self::Decode),
            "encode" => Ok(Self::Encode),
            other => Err(format!(
                "--worker-type must be prefill|decode|encode, got {other}"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvConnector {
    #[default]
    Mooncake,
    Nixl,
    MoriIo,
}

impl KvConnector {
    pub fn vllm_name(self) -> &'static str {
        match self {
            Self::Mooncake => "MooncakeConnector",
            Self::Nixl => "NixlConnector",
            Self::MoriIo => "MoRIIOConnector",
        }
    }
}

impl std::str::FromStr for KvConnector {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw {
            "mooncake" | "MooncakeConnector" => Ok(Self::Mooncake),
            "nixl" | "NixlConnector" => Ok(Self::Nixl),
            "moriio" | "MoRIIOConnector" => Ok(Self::MoriIo),
            other => Err(format!(
                "--kv-connector must be mooncake|nixl|moriio, got {other}"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SchedulerWire {
    #[default]
    TokenSpeed,
    Vllm,
    Sglang,
    Trtllm,
}

impl SchedulerWire {
    pub fn counts_resident_tokens(self) -> bool {
        matches!(self, Self::TokenSpeed)
    }

    pub fn rendezvous_field(self) -> &'static str {
        match self {
            Self::TokenSpeed => "kv_bootstrap_info",
            Self::Vllm => "kv_transfer_params_json",
            Self::Sglang | Self::Trtllm => "disaggregated_params",
        }
    }

    /// vLLM's connector parameters go to the decode side and reach the prefill only when the
    /// gateway relays a connector's own, so a prefill on that wire takes a request without them.
    pub fn prefill_takes_rendezvous(self) -> bool {
        !matches!(self, Self::Vllm)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::TokenSpeed => "tokenspeed",
            Self::Vllm => "vllm",
            Self::Sglang => "sglang",
            Self::Trtllm => "trtllm",
        }
    }
}

impl std::str::FromStr for SchedulerWire {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw {
            "tokenspeed" => Ok(Self::TokenSpeed),
            "vllm" => Ok(Self::Vllm),
            "sglang" => Ok(Self::Sglang),
            "trtllm" => Ok(Self::Trtllm),
            other => Err(format!(
                "--grpc-wire must be tokenspeed|vllm|sglang|trtllm, got {other}"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZmqWire {
    #[default]
    Vllm,
    TokenSpeed,
    Sglang,
}

impl std::str::FromStr for ZmqWire {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw {
            "vllm" => Ok(Self::Vllm),
            "tokenspeed" => Ok(Self::TokenSpeed),
            "sglang" => Ok(Self::Sglang),
            other => Err(format!(
                "--zmq-wire must be vllm|tokenspeed|sglang, got {other}"
            )),
        }
    }
}

#[derive(Default)]
struct TimingFlags {
    kind: Option<String>,
    prefill_poly: Option<[f64; 3]>,
    decode_poly: Option<[f64; 3]>,
    prefill_tps: Option<f64>,
    decode_base_ms: Option<f64>,
    decode_per_req_ms: Option<f64>,
}

impl TimingFlags {
    fn resolve(&self) -> Result<(TimingModel, Option<Calibration>), String> {
        if let Some(path) = self.kind.as_deref().and_then(|k| k.strip_prefix("fit:")) {
            let calibration = Calibration::load(path)?;
            return Ok((TimingModel::fitted(&calibration), Some(calibration)));
        }
        let linear_override = self.prefill_tps.is_some()
            || self.decode_base_ms.is_some()
            || self.decode_per_req_ms.is_some();
        let kind = match self.kind.as_deref() {
            Some("polynomial") => "polynomial",
            Some("linear") => "linear",
            Some(other) => {
                return Err(format!(
                    "--timing must be polynomial|linear|fit:<path>, got {other}"
                ))
            }
            None if linear_override => "linear",
            None => "polynomial",
        };
        let model = if kind == "linear" {
            TimingModel::Linear {
                prefill_tps: self.prefill_tps.unwrap_or(8000.0),
                decode_base_ms: self.decode_base_ms.unwrap_or(6.0),
                decode_per_req_ms: self.decode_per_req_ms.unwrap_or(0.35),
            }
        } else {
            TimingModel::Polynomial {
                prefill: self.prefill_poly.unwrap_or(TimingModel::POLY_PREFILL),
                decode: self.decode_poly.unwrap_or(TimingModel::POLY_DECODE),
            }
        };
        Ok((model, None))
    }
}

fn parse_poly(raw: String, flag: &str) -> Result<[f64; 3], String> {
    let parts: Vec<f64> = raw
        .split(',')
        .map(|v| v.trim().parse::<f64>())
        .collect::<Result<_, _>>()
        .map_err(|_| format!("invalid value for {flag}: {raw} (want a,b,c)"))?;
    match parts.as_slice() {
        [a, b, c] => Ok([*a, *b, *c]),
        _ => Err(format!("invalid value for {flag}: {raw} (want a,b,c)")),
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            http_base_port: 9000,
            http_count: 0,
            grpc_base_port: 0,
            grpc_count: 0,
            grpc_dp_size: 1,
            grpc_wire: SchedulerWire::TokenSpeed,
            zmq_wire: ZmqWire::Vllm,
            zmq_handshake: None,
            zmq_count: 0,
            zmq_start_index: 0,
            zmq_step_ms: 0,
            zmq_lockstep: false,
            zmq_disable_log_stats: false,
            zmq_add_delay_ms: 0,
            model_id: "mock-model".to_string(),
            tokenizer_path: String::new(),
            advertised_tokenizer_path: None,
            tokenizer_bundle: None,
            default_sampling_params_json: String::new(),
            gen_delay: Duration::from_millis(0),
            output_tokens: 8,
            realistic: false,
            engine: EngineParams::default(),
            worker_kv_tokens: BTreeMap::new(),
            worker_pass_time_scale: BTreeMap::new(),
            worker_load_values: BTreeMap::new(),
            server_args: BTreeMap::new(),
            weight_version: None,
            admin_port: None,
            drain_timeout: Duration::from_secs(5),
            context_length: 32768,
            media_tokens_per_item: 0,
            grpc_max_message_bytes: usize::MAX,
            grpc_kv_events: true,
            grpc_api_key: None,
            kv_events_zmq_base_port: None,
            kv_events_zmq_replay_base_port: None,
            kv_events_replay: true,
            kv_events_topic: String::new(),
            kv_events_buffer_steps: 10_000,
            kv_events_wire: Wire::Vllm,
            loads_like: LoadsLike::Mock,
            step_reports: false,
            supports_vision: None,
            role: None,
            kv_connector: KvConnector::Mooncake,
            encode_ms_per_item: 0,
            bootstrap_base_port: None,
            prefill_engine: false,
            pairing_protocol: None,
            replay: ReplayConfig::default(),
        }
    }
}

impl Config {
    pub fn effective_kv_connector(
        &self,
        info: &BTreeMap<String, serde_json::Value>,
    ) -> Option<KvConnector> {
        if let Some(raw) = info.get("kv_connector") {
            return raw.as_str().and_then(|s| s.parse().ok());
        }
        if let Some(raw) = self.server_args.get("kv_connector") {
            return raw.parse().ok();
        }
        Some(self.kv_connector)
    }

    pub fn advertised_tokenizer_path(&self) -> &str {
        self.advertised_tokenizer_path
            .as_deref()
            .unwrap_or(&self.tokenizer_path)
    }

    pub fn from_args() -> Result<Self, String> {
        let mut cfg = Self::parse(std::env::args().skip(1))?;
        cfg.pairing_protocol = std::env::var("SMG_PAIRING_PROTOCOL")
            .ok()
            .map(|protocol| protocol.trim().to_string())
            .filter(|protocol| !protocol.is_empty());
        // Checked once here: each gRPC worker opens the recorder again, and one that cannot start
        // would stop while the process kept running.
        crate::grpc::recorder_starts(&cfg)
            .map_err(|e| format!("cannot start the recorder: {e}"))?;
        Ok(cfg)
    }

    fn parse(args: impl IntoIterator<Item = String>) -> Result<Self, String> {
        let mut cfg = Self::default();
        let mut timing = TimingFlags::default();
        let mut kv_blocks: Option<u64> = None;
        let (mut kv_tokens_given, mut block_size_given, mut overhead_given) = (false, false, false);

        let mut args = args.into_iter();
        while let Some(flag) = args.next() {
            match flag.as_str() {
                "--host" => cfg.host = value(&mut args, &flag)?,
                "--http-base-port" => cfg.http_base_port = parse(value(&mut args, &flag)?, &flag)?,
                "--http-count" => cfg.http_count = parse(value(&mut args, &flag)?, &flag)?,
                "--grpc-base-port" => cfg.grpc_base_port = parse(value(&mut args, &flag)?, &flag)?,
                "--grpc-count" => cfg.grpc_count = parse(value(&mut args, &flag)?, &flag)?,
                "--grpc-dp-size" => cfg.grpc_dp_size = parse(value(&mut args, &flag)?, &flag)?,
                "--grpc-wire" => cfg.grpc_wire = value(&mut args, &flag)?.parse()?,
                "--zmq-wire" => cfg.zmq_wire = value(&mut args, &flag)?.parse()?,
                "--zmq-handshake" => cfg.zmq_handshake = Some(value(&mut args, &flag)?),
                "--zmq-count" => cfg.zmq_count = parse(value(&mut args, &flag)?, &flag)?,
                "--zmq-step-ms" => cfg.zmq_step_ms = parse(value(&mut args, &flag)?, &flag)?,
                "--zmq-start-index" => {
                    cfg.zmq_start_index = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--zmq-lockstep" => cfg.zmq_lockstep = true,
                "--zmq-disable-log-stats" => {
                    cfg.zmq_disable_log_stats = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--zmq-add-delay-ms" => {
                    cfg.zmq_add_delay_ms = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--model" => cfg.model_id = value(&mut args, &flag)?,
                "--tokenizer" => cfg.tokenizer_path = value(&mut args, &flag)?,
                "--advertised-tokenizer-path" => {
                    cfg.advertised_tokenizer_path = Some(value(&mut args, &flag)?);
                }
                "--tokenizer-bundle" => {
                    cfg.tokenizer_bundle = Some(value(&mut args, &flag)?.into());
                }
                "--gen-ms" => {
                    cfg.gen_delay = Duration::from_millis(parse(value(&mut args, &flag)?, &flag)?);
                }
                "--output-tokens" => cfg.output_tokens = parse(value(&mut args, &flag)?, &flag)?,
                "--output-prefix-ids" => {
                    cfg.engine.output_prefix = parse_ids(value(&mut args, &flag)?, &flag)?;
                }
                "--server-arg" => {
                    let stated = value(&mut args, &flag)?;
                    let Some((key, text)) = stated.split_once('=') else {
                        return Err(format!("--server-arg must be <key>=<value>, got {stated}"));
                    };
                    cfg.server_args.insert(key.into(), text.into());
                }
                "--capture" => cfg.replay.capture = Some(value(&mut args, &flag)?.into()),
                "--script" => cfg.replay.script = Some(value(&mut args, &flag)?.into()),
                "--record-upstream" => {
                    cfg.replay.record_upstream = Some(value(&mut args, &flag)?);
                }
                "--record" => cfg.replay.record = Some(value(&mut args, &flag)?.into()),
                "--engine" => {
                    cfg.realistic = match value(&mut args, &flag)?.as_str() {
                        "realistic" => true,
                        "canned" => false,
                        other => {
                            return Err(format!("--engine must be canned|realistic, got {other}"))
                        }
                    }
                }
                "--timing" => timing.kind = Some(value(&mut args, &flag)?),
                "--prefill-poly" => {
                    timing.prefill_poly = Some(parse_poly(value(&mut args, &flag)?, &flag)?);
                }
                "--decode-poly" => {
                    timing.decode_poly = Some(parse_poly(value(&mut args, &flag)?, &flag)?);
                }
                "--prefill-tps" => {
                    timing.prefill_tps = Some(parse(value(&mut args, &flag)?, &flag)?);
                }
                "--decode-base-ms" => {
                    timing.decode_base_ms = Some(parse(value(&mut args, &flag)?, &flag)?);
                }
                "--decode-per-req-ms" => {
                    timing.decode_per_req_ms = Some(parse(value(&mut args, &flag)?, &flag)?);
                }
                "--max-batched-tokens" => {
                    cfg.engine.max_batched_tokens = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--max-running" => cfg.engine.max_running = parse(value(&mut args, &flag)?, &flag)?,
                "--kv-tokens" => {
                    cfg.engine.kv_capacity_tokens = parse(value(&mut args, &flag)?, &flag)?;
                    kv_tokens_given = true;
                }
                "--kv-blocks" => kv_blocks = Some(parse(value(&mut args, &flag)?, &flag)?),
                "--worker-kv-tokens" => {
                    parse_per_worker(value(&mut args, &flag)?, &flag, &mut cfg.worker_kv_tokens)?;
                }
                "--worker-pass-time-scale" => {
                    let raw = value(&mut args, &flag)?;
                    parse_per_worker(raw, &flag, &mut cfg.worker_pass_time_scale)?;
                }
                "--worker-load-values" => {
                    let raw = value(&mut args, &flag)?;
                    parse_load_values(&raw, &flag, &mut cfg.worker_load_values)?;
                }
                "--global-l3-blocks" => {
                    cfg.engine.global_l3_blocks = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--global-l3-ms-per-token" => {
                    cfg.engine.global_l3_ms_per_token = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--request-overhead-ms" => {
                    cfg.engine.request_overhead_ms = parse(value(&mut args, &flag)?, &flag)?;
                    overhead_given = true;
                }
                "--output-seed" => {
                    cfg.engine.output_seed = match value(&mut args, &flag)?.as_str() {
                        "request-id" => OutputSeed::RequestId,
                        "prompt" => OutputSeed::Prompt,
                        other => {
                            return Err(format!(
                                "--output-seed must be request-id|prompt, got {other}"
                            ))
                        }
                    };
                }
                "--prefill-first" => {
                    cfg.engine.prefill_first = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--prefill-plan-ahead" => {
                    cfg.engine.prefill_plan_ahead = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--reserve-full-isl" => {
                    cfg.engine.reserve_full_isl = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--context-length" => {
                    cfg.context_length = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--media-tokens-per-item" => {
                    cfg.media_tokens_per_item = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--grpc-max-message-bytes" => {
                    cfg.grpc_max_message_bytes = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--grpc-kv-events" => {
                    cfg.grpc_kv_events = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--kv-events-zmq-base-port" => {
                    cfg.kv_events_zmq_base_port = Some(parse(value(&mut args, &flag)?, &flag)?);
                }
                "--kv-events-zmq-replay-base-port" => {
                    cfg.kv_events_zmq_replay_base_port =
                        Some(parse(value(&mut args, &flag)?, &flag)?);
                }
                "--kv-events-replay" => {
                    cfg.kv_events_replay = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--kv-events-topic" => cfg.kv_events_topic = value(&mut args, &flag)?,
                "--kv-events-buffer-steps" => {
                    cfg.kv_events_buffer_steps = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--kv-events-wire" => cfg.kv_events_wire = value(&mut args, &flag)?.parse()?,
                "--kv-cache-groups" => {
                    cfg.engine.kv_cache_groups =
                        parse_kv_cache_groups(value(&mut args, &flag)?, &flag)?;
                }
                "--loads-like" => cfg.loads_like = value(&mut args, &flag)?.parse()?,
                "--step-reports" => cfg.step_reports = parse(value(&mut args, &flag)?, &flag)?,
                "--supports-vision" => {
                    cfg.supports_vision = Some(parse(value(&mut args, &flag)?, &flag)?);
                }
                "--block-size" => {
                    cfg.engine.block_size = parse(value(&mut args, &flag)?, &flag)?;
                    block_size_given = true;
                }
                "--admin-port" => cfg.admin_port = Some(parse(value(&mut args, &flag)?, &flag)?),
                "--worker-type" => cfg.role = Some(value(&mut args, &flag)?.parse()?),
                "--kv-connector" => cfg.kv_connector = value(&mut args, &flag)?.parse()?,
                "--encode-ms-per-item" => {
                    cfg.encode_ms_per_item = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--bootstrap-base-port" => {
                    cfg.bootstrap_base_port = Some(parse(value(&mut args, &flag)?, &flag)?);
                }
                "--prefill-engine" => {
                    cfg.prefill_engine = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--drain-timeout-secs" => {
                    let secs: f64 = parse(value(&mut args, &flag)?, &flag)?;
                    cfg.drain_timeout =
                        Duration::try_from_secs_f64(secs).map_err(|e| format!("{flag}: {e}"))?;
                }
                "--prefix-cache" => {
                    cfg.engine.prefix_cache = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--prefix-hit-step" => {
                    cfg.engine.prefix_hit_step = Some(parse(value(&mut args, &flag)?, &flag)?);
                }
                "-h" | "--help" => return Err(usage()),
                other => return Err(format!("unknown flag: {other}\n\n{}", usage())),
            }
        }

        if cfg.tokenizer_path.is_empty() {
            cfg.tokenizer_path.clone_from(&cfg.model_id);
        }
        cfg.default_sampling_params_json = sampling_defaults_json(Path::new(&cfg.model_id));
        let (model, calibration) = timing.resolve()?;
        cfg.engine.timing = model;
        if let Some(c) = calibration {
            if let (Some(bs), false) = (c.block_size, block_size_given) {
                cfg.engine.block_size = bs;
            }
            if let (Some(tokens), false, None) = (c.kv_capacity_tokens, kv_tokens_given, kv_blocks)
            {
                cfg.engine.kv_capacity_tokens = tokens;
            }
            // The decode fit was measured against the calibration's pool: a
            // smaller pool from the flags changes room, not step time.
            if c.kv_capacity_tokens.is_some() && cfg.engine.timing.reads_utilisation() {
                cfg.engine.decode_reference_tokens = c.kv_capacity_tokens;
            }
            if !overhead_given {
                cfg.engine.request_overhead_ms = c.request_overhead_ms;
            }
        }
        if let Some(blocks) = kv_blocks {
            cfg.engine.kv_capacity_tokens = blocks * u64::from(cfg.engine.block_size);
        }
        if cfg.engine.block_size == 0 {
            return Err("--block-size must be at least 1".to_string());
        }
        cfg.check_realistic_limits()?;
        if cfg.http_count == 0 && cfg.grpc_count == 0 && cfg.zmq_count == 0 {
            return Err(format!(
                "nothing to do: pass --http-count, --grpc-count, and/or --zmq-count\n\n{}",
                usage()
            ));
        }
        if cfg.grpc_count > 0 && cfg.grpc_base_port == 0 {
            return Err("--grpc-base-port is required when --grpc-count > 0".to_string());
        }
        if cfg.grpc_dp_size == 0 {
            return Err("--grpc-dp-size must be at least 1".to_string());
        }
        if cfg.grpc_dp_size > 1 && !cfg.realistic {
            return Err("--grpc-dp-size above 1 needs --engine realistic".to_string());
        }
        if cfg.replay.record_upstream.is_some() != cfg.replay.record.is_some() {
            return Err(
                "--record-upstream and --record come as a pair: the engine whose answers are \
                 recorded and the file they are appended to"
                    .to_string(),
            );
        }
        if cfg.replay.record_upstream.is_some() {
            if cfg.grpc_count == 0 {
                return Err(
                    "--record-upstream needs --grpc-count above 0: a gRPC worker is what records"
                        .to_string(),
                );
            }
            if cfg.replay.capture.is_some() {
                return Err(
                    "--record-upstream and --capture do not go together: a recording worker \
                     serves no request of its own to capture"
                        .to_string(),
                );
            }
        }
        cfg.check_worker_overrides()?;
        cfg.check_load_values()?;
        cfg.check_global_l3()?;
        cfg.check_prefix_hit_step()?;
        if cfg.engine.prefill_plan_ahead && !cfg.engine.prefill_first {
            return Err(
                "--prefill-plan-ahead true fixes the next pass when a prefill-only pass runs or \
                 prefill work waits: it needs --prefill-first true"
                    .to_string(),
            );
        }
        if cfg.kv_events_wire == Wire::Sglang
            && !KvCacheGroup::is_single_main(&cfg.engine.kv_cache_groups)
        {
            return Err(
                "the SGLang wire (--kv-events-wire sglang) publishes one cache group of a \
                 main-attention kind (--kv-cache-groups)"
                    .to_string(),
            );
        }
        cfg.check_kv_zmq_ports(1)?;
        if cfg.zmq_count > 0 && cfg.zmq_handshake.is_none() {
            return Err("--zmq-handshake <ipc://…> is required when --zmq-count > 0".to_string());
        }
        if cfg.zmq_count > 0 && cfg.context_length == 0 {
            return Err("--context-length must be at least 1 when --zmq-count > 0".to_string());
        }
        cfg.check_zmq_wire()?;
        cfg.check_timing_flags(&timing)?;
        if cfg.zmq_lockstep && cfg.zmq_count < 2 {
            return Err(
                "--zmq-lockstep needs --zmq-count of 2 or more: a lockstep group is several ranks"
                    .to_string(),
            );
        }
        if cfg.zmq_lockstep && cfg.zmq_step_ms == 0 {
            return Err(
                "--zmq-lockstep needs --zmq-step-ms above 0: the group syncs once per step"
                    .to_string(),
            );
        }
        if cfg.zmq_disable_log_stats && cfg.zmq_count == 0 {
            return Err(
                "--zmq-disable-log-stats needs --zmq-count of 1 or more: it applies to vLLM ZMQ \
                 ranks"
                    .to_string(),
            );
        }
        if cfg.replay.capture.is_some() && cfg.grpc_wire != SchedulerWire::TokenSpeed {
            return Err(format!(
                "--capture records the request's fields as the tokenspeed wire names them: it \
                 needs --grpc-wire tokenspeed, not {}",
                cfg.grpc_wire.as_str()
            ));
        }
        if cfg.role.is_some() && cfg.grpc_count > 0 && cfg.grpc_wire == SchedulerWire::Trtllm {
            return Err(
                "--worker-type is not served on --grpc-wire trtllm: a worker of that wire \
                 answers whole requests and takes no role"
                    .to_string(),
            );
        }
        if cfg.advertised_tokenizer_path.is_some() && cfg.grpc_wire == SchedulerWire::Trtllm {
            return Err(
                "--advertised-tokenizer-path is not served on --grpc-wire trtllm: that wire's \
                 GetModelInfo states no tokenizer path"
                    .to_string(),
            );
        }
        if cfg.role.is_some() && cfg.http_count > 0 && (cfg.grpc_count > 0 || cfg.zmq_count > 0) {
            return Err(
                "--worker-type gives the role to the HTTP workers alone or to the gRPC workers \
                 and ZMQ ranks together: pass --http-count or --grpc-count/--zmq-count, not \
                 both (an HTTP worker i and a gRPC worker i would bind the same bootstrap port)"
                    .to_string(),
            );
        }
        if cfg.role == Some(Role::Encode) && cfg.http_count > 0 {
            return Err(
                "--worker-type encode is a gRPC worker's role: the HTTP workers have no encode \
                 role (pass --grpc-count with --grpc-wire vllm or tokenspeed)"
                    .to_string(),
            );
        }
        if cfg.role == Some(Role::Encode) && cfg.zmq_count > 0 {
            return Err(
                "--worker-type encode is the gRPC wire's role: the ZMQ ranks of this mock serve \
                 prefill and decode, not encode"
                    .to_string(),
            );
        }
        let encode_waits = match cfg.role {
            Some(Role::Encode) => true,
            Some(Role::Prefill) => {
                cfg.grpc_count > 0
                    && cfg.zmq_count == 0
                    && matches!(
                        cfg.grpc_wire,
                        SchedulerWire::TokenSpeed | SchedulerWire::Sglang
                    )
            }
            _ => false,
        };
        if cfg.encode_ms_per_item > 0 && !encode_waits {
            return Err(
                "--encode-ms-per-item prices the media an encode worker takes and the wait of a \
                 prefill worker for it: it needs --worker-type encode, or --worker-type prefill \
                 on gRPC workers of the tokenspeed or sglang wire and no ZMQ rank"
                    .to_string(),
            );
        }
        if cfg.bootstrap_base_port.is_some() && !cfg.role.is_some_and(Role::hosts_rendezvous) {
            return Err(
                "--bootstrap-base-port needs --worker-type prefill or encode: only the side a \
                 partner comes to binds a bootstrap port"
                    .to_string(),
            );
        }
        if cfg.prefill_engine
            && !(cfg.realistic
                && cfg.role == Some(Role::Prefill)
                && (cfg.grpc_count > 0 || cfg.zmq_count > 0))
        {
            return Err(
                "--prefill-engine true needs --engine realistic and --worker-type prefill on \
                 gRPC workers or ZMQ ranks: an HTTP worker in the prefill role answers the prompt \
                 side without the engine"
                    .to_string(),
            );
        }
        if cfg.kv_connector != KvConnector::Mooncake
            && !matches!(cfg.role, Some(Role::Prefill | Role::Decode))
        {
            return Err(
                "--kv-connector names the KV hand-off of a prefill or decode worker: it needs \
                 --worker-type prefill or decode"
                    .to_string(),
            );
        }
        for key in ["moriio_handshake_port", "moriio_notify_port"] {
            if let Some(text) = cfg.server_args.get(key) {
                if parse_port(text).is_none() {
                    return Err(format!(
                        "--server-arg {key} must be a port in 1-65535, got {text}"
                    ));
                }
            }
        }
        if cfg.role == Some(Role::Prefill) && cfg.zmq_count > 0 && cfg.bootstrap_base_port.is_none()
        {
            return Err(
                "--worker-type prefill with --zmq-count needs --bootstrap-base-port: a ZMQ \
                 prefill rank hands the gateway its bootstrap port in its handshake alone, and \
                 the gateway refuses a prefill rank that names none"
                    .to_string(),
            );
        }
        Ok(cfg)
    }
}

impl Config {
    pub fn engine_for(&self, worker: &str) -> EngineParams {
        let mut params = self.engine_params_for(worker);
        params.output_table = crate::script::output_table(self);
        params
    }

    /// The worker's limits and overrides, without the tokenizer's output table (so no tokenizer
    /// load); spawn an engine from [`Config::engine_for`], which attaches it.
    pub(crate) fn engine_params_for(&self, worker: &str) -> EngineParams {
        let mut params = self.engine.clone();
        if let Some(&tokens) = self.worker_kv_tokens.get(worker) {
            if params.timing.reads_utilisation() {
                params
                    .decode_reference_tokens
                    .get_or_insert(params.kv_capacity_tokens);
            }
            params.kv_capacity_tokens = tokens;
        }
        if let Some(&scale) = self.worker_pass_time_scale.get(worker) {
            params.pass_time_scale = scale;
        }
        params
    }

    pub fn load_values(&self, worker: &str, rank: impl std::fmt::Display) -> Vec<NamedValue> {
        if self.worker_load_values.is_empty() {
            return Vec::new();
        }
        self.worker_load_values
            .get(&format!("{worker}:r{rank}"))
            .or_else(|| self.worker_load_values.get(worker))
            .cloned()
            .unwrap_or_default()
    }

    fn check_realistic_limits(&self) -> Result<(), String> {
        if !self.realistic {
            return Ok(());
        }
        if self.engine.max_running == 0 {
            return Err("--max-running must be at least 1 with --engine realistic".into());
        }
        if self.engine.max_batched_tokens == 0 {
            return Err("--max-batched-tokens must be at least 1 with --engine realistic".into());
        }
        Ok(())
    }

    pub(crate) fn check_tokenspeed_zmq_rank(&self) -> Result<(), String> {
        self.check_realistic_limits()?;
        if self.zmq_lockstep {
            return Err(
                "--zmq-lockstep is not served on --zmq-wire tokenspeed: TokenSpeed has no \
                 lockstep waves"
                    .into(),
            );
        }
        if self.zmq_disable_log_stats {
            return Err(
                "--zmq-disable-log-stats is not served on --zmq-wire tokenspeed: TokenSpeed has \
                 no vLLM log_stats"
                    .into(),
            );
        }
        for (bad, flag) in [
            (self.zmq_step_ms > 0, "--zmq-step-ms"),
            (self.zmq_add_delay_ms > 0, "--zmq-add-delay-ms"),
            (self.replay.script.is_some(), "--script"),
            (
                self.kv_events_zmq_base_port.is_some(),
                "--kv-events-zmq-base-port",
            ),
        ] {
            if bad {
                return Err(format!("{flag} is not served yet on --zmq-wire tokenspeed"));
            }
        }
        if let Some(role) = self.role {
            return Err(format!(
                "--worker-type {} is not served yet on --zmq-wire tokenspeed",
                role.as_str()
            ));
        }
        Ok(())
    }

    pub(crate) fn check_sglang_zmq_rank(&self) -> Result<(), String> {
        if self.zmq_count > 0 {
            let last = u64::from(self.zmq_start_index) + u64::from(self.zmq_count) - 1;
            if last > u64::from(u16::MAX) {
                return Err(format!(
                    "--zmq-start-index ({}) with --zmq-count ({}) exceeds u16::MAX ({}) on \
                     --zmq-wire sglang",
                    self.zmq_start_index,
                    self.zmq_count,
                    u16::MAX
                ));
            }
        }
        if self.zmq_lockstep {
            return Err(
                "--zmq-lockstep is not served on --zmq-wire sglang: SGLang has no lockstep waves"
                    .into(),
            );
        }
        if self.zmq_disable_log_stats {
            return Err(
                "--zmq-disable-log-stats is not served on --zmq-wire sglang: SGLang has no vLLM \
                 log_stats"
                    .into(),
            );
        }
        for (bad, flag) in [
            (self.realistic, "--engine realistic"),
            (self.zmq_step_ms > 0, "--zmq-step-ms"),
            (self.zmq_add_delay_ms > 0, "--zmq-add-delay-ms"),
            (self.replay.script.is_some(), "--script"),
            (
                self.kv_events_zmq_base_port.is_some(),
                "--kv-events-zmq-base-port",
            ),
        ] {
            if bad {
                return Err(format!("{flag} is not served yet on --zmq-wire sglang"));
            }
        }
        if let Some(role) = self.role {
            return Err(format!(
                "--worker-type {} is not served yet on --zmq-wire sglang",
                role.as_str()
            ));
        }
        Ok(())
    }

    fn check_zmq_wire(&self) -> Result<(), String> {
        if self.zmq_count == 0 && !self.zmq_lockstep {
            return Ok(());
        }
        match self.zmq_wire {
            ZmqWire::Vllm => Ok(()),
            ZmqWire::TokenSpeed => self.check_tokenspeed_zmq_rank(),
            ZmqWire::Sglang => self.check_sglang_zmq_rank(),
        }
    }

    fn check_load_values(&self) -> Result<(), String> {
        for worker in self.worker_load_values.keys() {
            let reports = !worker.starts_with("zmq:")
                && (self.serves(worker) || self.worker_of_rank(worker).is_some());
            if !reports {
                return Err(format!(
                    "--worker-load-values names {worker}, which is no gRPC or HTTP worker of \
                     this process and no rank of one (a worker is named grpc:<port> or \
                     http:<port>, a rank grpc:<port>:r<k>)"
                ));
            }
        }
        Ok(())
    }

    fn runs_passes(&self, role: Role) -> bool {
        role == Role::Decode || (role == Role::Prefill && self.prefill_engine)
    }

    fn check_worker_overrides(&self) -> Result<(), String> {
        let pools = self
            .worker_kv_tokens
            .keys()
            .map(|w| ("--worker-kv-tokens", w));
        let scales = self
            .worker_pass_time_scale
            .keys()
            .map(|w| ("--worker-pass-time-scale", w));
        for (flag, worker) in pools.chain(scales) {
            if !self.realistic {
                return Err(format!(
                    "{flag} sets a realistic engine's parameters: it needs --engine realistic"
                ));
            }
            let on_engine = self.role == Some(Role::Decode)
                || worker.starts_with("grpc:")
                || worker.starts_with("zmq:");
            if let Some(role) = self
                .role
                .filter(|role| !(self.runs_passes(*role) && on_engine))
            {
                return Err(format!(
                    "{flag} sets an engine's parameters, but --worker-type {} workers answer \
                     without running their engine's passes",
                    role.as_str()
                ));
            }
            if let Some(whole) = self.worker_of_rank(worker) {
                return Err(format!(
                    "{flag} names {worker}, a rank of {whole}: an override names the whole \
                     worker and applies to every rank"
                ));
            }
            if !self.serves(worker) {
                return Err(format!(
                    "{flag} names {worker}, which is no worker of this process (a worker is \
                     named grpc:<port>, http:<port> or zmq:<index>, as it registers itself)"
                ));
            }
        }
        let block = u64::from(self.engine.block_size);
        let reads_utilisation = self.engine.timing.reads_utilisation();
        let fleet = self.engine.kv_capacity_tokens;
        let cap = self
            .engine
            .decode_reference_tokens
            .map_or(fleet, |calibrated| calibrated.max(fleet));
        for (worker, &tokens) in &self.worker_kv_tokens {
            if tokens < block {
                return Err(format!(
                    "--worker-kv-tokens gives {worker} {tokens} tokens, less than one block of \
                     {block}"
                ));
            }
            if reads_utilisation && tokens > cap {
                return Err(format!(
                    "--worker-kv-tokens gives {worker} {tokens} tokens, more than {cap}, the \
                     largest pool its decode cost is measured against (the fleet's, or a \
                     calibration's): give the fleet the largest pool and the other workers less"
                ));
            }
        }
        for (worker, scale) in &self.worker_pass_time_scale {
            if !(0.001..=1000.0).contains(scale) {
                return Err(format!(
                    "--worker-pass-time-scale gives {worker} {scale}: a scale is a number from \
                     0.001 to 1000"
                ));
            }
        }
        Ok(())
    }

    fn serves(&self, worker: &str) -> bool {
        let Some((wire, id)) = worker.split_once(':') else {
            return false;
        };
        let Some(id) = id.parse::<u32>().ok().filter(|n| n.to_string() == id) else {
            return false;
        };
        let (first, count) = match wire {
            "grpc" if (1..=u32::from(u16::MAX)).contains(&id) => {
                (u32::from(self.grpc_base_port), self.grpc_count)
            }
            "http" if (1..=u32::from(u16::MAX)).contains(&id) => {
                (u32::from(self.http_base_port), self.http_count)
            }
            "zmq" => (self.zmq_start_index, self.zmq_count),
            _ => return false,
        };
        id.checked_sub(first)
            .is_some_and(|offset| offset < u32::from(count))
    }

    fn worker_of_rank<'a>(&self, name: &'a str) -> Option<&'a str> {
        let (whole, rank) = name.rsplit_once(":r")?;
        let rank = rank
            .parse::<u16>()
            .ok()
            .filter(|parsed| parsed.to_string() == rank)?;
        let is_rank = self.grpc_dp_size > 1 && rank < self.grpc_dp_size;
        (is_rank && whole.starts_with("grpc:") && self.serves(whole)).then_some(whole)
    }

    fn check_timing_flags(&self, timing: &TimingFlags) -> Result<(), String> {
        if let Some(poly) = timing.prefill_poly {
            for c in poly {
                check_signed_timing_ms("--prefill-poly", c)?;
            }
        }
        if let Some(poly) = timing.decode_poly {
            for c in poly {
                check_signed_timing_ms("--decode-poly", c)?;
            }
        }
        if let Some(tps) = timing.prefill_tps {
            if !(tps.is_finite() && tps >= 1.0) {
                return Err(format!(
                    "--prefill-tps must be a finite number of at least 1, got {tps}"
                ));
            }
        }
        if let Some(ms) = timing.decode_base_ms {
            check_nonneg_timing_ms("--decode-base-ms", ms)?;
        }
        if let Some(ms) = timing.decode_per_req_ms {
            check_nonneg_timing_ms("--decode-per-req-ms", ms)?;
        }
        check_nonneg_timing_ms("--request-overhead-ms", self.engine.request_overhead_ms)?;
        Ok(())
    }

    fn check_global_l3(&self) -> Result<(), String> {
        let (blocks, ms) = (
            self.engine.global_l3_blocks,
            self.engine.global_l3_ms_per_token,
        );
        if blocks > 0 && !self.realistic {
            return Err(
                "--global-l3-blocks is a realistic engine's tier: it needs --engine realistic"
                    .to_string(),
            );
        }
        if let Some(role) = self
            .role
            .filter(|role| blocks > 0 && !self.runs_passes(*role))
        {
            return Err(format!(
                "--global-l3-blocks is a tier the engines' passes write and restore from, but \
                 --worker-type {} workers answer without running their engine's passes",
                role.as_str()
            ));
        }
        if blocks > 0 && !self.engine.prefix_cache {
            return Err(
                "--global-l3-blocks restores what continues a prefix hit: it needs \
                 --prefix-cache true"
                    .to_string(),
            );
        }
        if blocks > 0 && !KvCacheGroup::is_single_main(&self.engine.kv_cache_groups) {
            return Err(
                "--global-l3-blocks holds whole blocks of one cache group: it needs one KV cache \
                 group of a main-attention kind (--kv-cache-groups)"
                    .to_string(),
            );
        }
        check_nonneg_timing_ms("--global-l3-ms-per-token", ms)?;
        if ms > 0.0 && blocks == 0 {
            return Err(
                "--global-l3-ms-per-token prices restores from the shared tier: it needs \
                 --global-l3-blocks"
                    .to_string(),
            );
        }
        Ok(())
    }

    fn check_prefix_hit_step(&self) -> Result<(), String> {
        let Some(step) = self.engine.prefix_hit_step else {
            return Ok(());
        };
        let bs = self.engine.block_size;
        if step == 0 || step % bs != 0 {
            return Err(format!(
                "--prefix-hit-step must be a positive multiple of --block-size ({bs}), got {step}"
            ));
        }
        Ok(())
    }

    pub fn bootstrap_port_for(&self, index: u16) -> Option<u16> {
        if !self.role.is_some_and(Role::hosts_rendezvous) {
            return None;
        }
        self.bootstrap_base_port?.checked_add(index)
    }

    pub(crate) fn grpc_kv_zmq_slots(&self) -> u64 {
        u64::from(self.grpc_count) * u64::from(self.grpc_dp_size.max(1))
    }

    pub(crate) fn zmq_kv_dp_rank(&self, engine_index: u32) -> Option<i32> {
        (engine_index > 0 || self.zmq_count > 1)
            .then(|| i32::try_from(engine_index).unwrap_or(i32::MAX))
    }

    pub(crate) fn check_kv_zmq_ports(&self, n: u64) -> Result<Option<(u16, Option<u16>)>, String> {
        let rb = self.kv_events_zmq_replay_base_port;
        let Some(pub_base) = self.kv_events_zmq_base_port else {
            let e = "--kv-events-zmq-replay-base-port requires --kv-events-zmq-base-port";
            return rb.map_or(Ok(None), |_| Err(e.into()));
        };
        if !self.engine.prefix_cache {
            return Err("--kv-events-zmq-base-port needs --prefix-cache true".into());
        } else if self.grpc_dp_size > 1 && rb.is_none() {
            return Err("--grpc-dp-size above 1 requires --kv-events-zmq-replay-base-port".into());
        } else if pub_base == 0 || rb == Some(0) {
            return Err("--kv-events-zmq-{base,replay-base}-port must be non-zero".into());
        }
        let (g, z) = (self.grpc_count, self.zmq_count);
        let dp = u64::from(self.grpc_dp_size.max(1));
        let g_slots = u64::from(g.max(u16::from(z == 0))) * dp;
        let z_slots = u64::from(z > 0) * (u64::from(self.zmq_start_index) + u64::from(z));
        // Reserve 0..zmq_start_index for lower sibling ranks sharing the same host/bases.
        let slots = (g_slots + z_slots).max(n);
        let (ps, last, max) = (u64::from(pub_base), slots - 1, u64::from(u16::MAX));
        let (pe, rr) = match rb.map(u64::from) {
            None => (ps + last * 2 + u64::from(self.kv_events_replay), None),
            Some(r) => (ps + last, self.kv_events_replay.then_some((r, r + last))),
        };
        let reason = match rr {
            _ if pe > max || rr.is_some_and(|(_, re)| re > max) => "port overflows u16",
            Some((rs, re)) if ps <= re && rs <= pe => "PUB/replay overlap",
            _ => return Ok(Some((pub_base, rb))),
        };
        let r = rr.map(|(a, b)| format!(", --kv-events-zmq-replay-base-port {a}..={b}"));
        let s = r.as_deref().unwrap_or("");
        let b = format!("--kv-events-zmq-base-port {ps}..={pe}{s}; {slots} slots");
        Err(format!("kv-events ZMQ {reason} ({b})"))
    }

    fn kv_zmq_at(&self, index: u32, dp_rank: Option<i32>) -> Result<Option<KvZmqConfig>, String> {
        let slot = u64::from(index);
        let (Some((base, r)), true) = (self.check_kv_zmq_ports(slot + 1)?, self.realistic) else {
            return Ok(None);
        };
        let port = (u64::from(base) + slot * (u64::from(r.is_none()) + 1)) as u16;
        let rp = r.map_or_else(|| u64::from(port) + 1, |rb| u64::from(rb) + slot) as u16;
        Ok(Some(KvZmqConfig {
            host: self.host.clone(),
            port,
            replay_port: self.kv_events_replay.then_some(rp),
            topic: self.kv_events_topic.clone(),
            buffer_steps: self.kv_events_buffer_steps,
            dp_rank,
            wire: self.kv_events_wire,
        }))
    }

    /// ZMQ KV-event publisher config for flat slot `index` (gRPC workers first, then ZMQ ranks).
    pub fn try_kv_zmq_for(&self, index: u32, dp_rank: i32) -> Result<Option<KvZmqConfig>, String> {
        let grpc = self.zmq_count == 0 || u64::from(index) < self.grpc_kv_zmq_slots();
        let multi = dp_rank > 0
            || if grpc {
                self.grpc_dp_size > 1
            } else {
                self.zmq_count > 1
            };
        self.kv_zmq_at(index, multi.then_some(dp_rank))
    }

    /// ZMQ KV-event publisher config for gRPC worker `worker_index` and data-parallel rank `dp_rank`.
    pub fn try_kv_zmq_for_grpc(
        &self,
        worker_index: u32,
        dp_rank: u32,
    ) -> Result<Option<KvZmqConfig>, String> {
        self.check_kv_zmq_ports(1)?;
        let dp = u32::from(self.grpc_dp_size.max(1));
        if dp_rank >= dp {
            return Err(format!("gRPC DP rank {dp_rank} out of range (dp={dp})"));
        }
        let slot = u64::from(worker_index) * u64::from(dp) + u64::from(dp_rank);
        let slot = u32::try_from(slot).map_err(|_| "kv-events ZMQ slot overflows u32")?;
        self.kv_zmq_at(slot, (self.grpc_dp_size > 1).then_some(dp_rank as i32))
    }

    /// ZMQ KV-event publisher config for ZMQ EngineCore rank `engine_index`.
    pub fn try_kv_zmq_for_zmq(&self, engine_index: u32) -> Result<Option<KvZmqConfig>, String> {
        self.check_kv_zmq_ports(1)?;
        let slot = self.grpc_kv_zmq_slots() + u64::from(engine_index);
        let slot = u32::try_from(slot).map_err(|_| "kv-events ZMQ slot overflows u32")?;
        self.kv_zmq_at(slot, self.zmq_kv_dp_rank(engine_index))
    }

    /// Test-only shorthand over [`Config::try_kv_zmq_for`].
    #[cfg(test)]
    pub(crate) fn kv_zmq_for(&self, index: u32, dp_rank: i32) -> Option<KvZmqConfig> {
        self.try_kv_zmq_for(index, dp_rank).ok().flatten()
    }
}

fn value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse<T: std::str::FromStr>(raw: String, flag: &str) -> Result<T, String> {
    raw.parse()
        .map_err(|_| format!("invalid value for {flag}: {raw}"))
}

fn parse_ids(raw: String, flag: &str) -> Result<Vec<u32>, String> {
    raw.split(',')
        .map(|id| {
            id.trim()
                .parse()
                .map_err(|_| format!("invalid value for {flag}: {raw}"))
        })
        .collect()
}

pub(crate) fn parse_port(raw: &str) -> Option<u16> {
    raw.trim().parse::<u16>().ok().filter(|&port| port != 0)
}

fn parse_per_worker<T: std::str::FromStr>(
    raw: String,
    flag: &str,
    into: &mut BTreeMap<String, T>,
) -> Result<(), String> {
    for item in raw.split(',') {
        let Some((worker, v)) = item.split_once('=') else {
            return Err(format!(
                "invalid value for {flag}: {item} (want worker=value)"
            ));
        };
        let worker = worker.trim();
        let v = v
            .trim()
            .parse()
            .map_err(|_| format!("invalid value for {flag}: {item}"))?;
        if into.insert(worker.to_string(), v).is_some() {
            return Err(format!("{flag} names {worker} twice"));
        }
    }
    Ok(())
}

fn parse_load_values(
    raw: &str,
    flag: &str,
    into: &mut BTreeMap<String, Vec<NamedValue>>,
) -> Result<(), String> {
    for item in raw.split(',') {
        let invalid =
            || format!("invalid value for {flag}: {item} (want worker=name:value[:unit[:age_ms]])");
        let (worker, stated) = item.split_once('=').ok_or_else(invalid)?;
        let mut parts = stated.splitn(4, ':').map(str::trim);
        let name = parts.next().unwrap_or_default();
        let value = parts
            .next()
            .and_then(|value| value.parse::<f64>().ok())
            .ok_or_else(invalid)?;
        let unit = parts.next().unwrap_or_default();
        let age_ms = parts
            .next()
            .map(str::parse::<u32>)
            .transpose()
            .map_err(|_| invalid())?;
        into.entry(worker.trim().to_string())
            .or_default()
            .push(NamedValue {
                name: name.to_string(),
                unit: unit.to_string(),
                value,
                age_ms,
            });
    }
    Ok(())
}

fn parse_kv_cache_groups(raw: String, flag: &str) -> Result<Vec<KvCacheGroup>, String> {
    let invalid = || format!("invalid value for {flag}: {raw}");
    let groups = raw
        .split(',')
        .map(|item| {
            let item = item.trim();
            let (kind, window) = item.split_once(':').unwrap_or((item, ""));
            let windowed = KvCacheGroup::WINDOW_KINDS.contains(&kind);
            if !windowed && !KvCacheGroup::UNWINDOWED_KINDS.contains(&kind) {
                return Err(format!(
                    "{flag}: unknown cache group kind {kind:?} (one of {})",
                    KvCacheGroup::KINDS_HELP
                ));
            }
            let sliding_window: u32 = if window.is_empty() {
                0
            } else {
                window.parse().map_err(|_| invalid())?
            };
            if windowed && sliding_window == 0 {
                return Err(format!(
                    "{flag}: {kind} needs its window in tokens, as {kind}:<tokens>"
                ));
            }
            if !windowed && !window.is_empty() {
                return Err(format!("{flag}: {kind} has no window"));
            }
            Ok(KvCacheGroup {
                kind: kind.to_string(),
                sliding_window,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    KvCacheGroup::validate(&groups).map_err(|e| format!("{flag}: {e}"))?;
    Ok(groups)
}

pub fn usage() -> String {
    "mock-worker — multi-port mock HTTP/gRPC inference workers for SMG scale testing\n\n\
     Flags:\n\
       --host <addr>            bind address (default 127.0.0.1)\n\
       --http-base-port <port>  first HTTP port (default 9000)\n\
       --http-count <n>         number of HTTP workers (default 0)\n\
       --grpc-base-port <port>  first gRPC port (required if --grpc-count > 0)\n\
       --grpc-count <n>         number of gRPC workers (default 0)\n\
       --grpc-dp-size <n>       data-parallel ranks per gRPC worker (default 1; realistic engine only):\n\
                                dp_size advertised, one engine per rank, a pinned request runs on its\n\
                                rank, an unpinned one on the rank with the fewest of its own requests,\n\
                                GetLoads and the KV-event stream report per rank; ZMQ KV publishing\n\
                                needs --kv-events-zmq-replay-base-port (contiguous pub_base+i/+replay)\n\
       --grpc-wire <tokenspeed|vllm|sglang|trtllm>  the scheduler proto the gRPC workers serve\n\
                                (default tokenspeed): the same answers, engine and ranks behind\n\
                                each, and the roles behind each but trtllm;\n\
                                the gateway detects the runtime from it (--capture: tokenspeed only)\n\
       --grpc-max-message-bytes <n>  largest gRPC message a worker decodes or encodes, in bytes\n\
                                (default none, as the engine servicers; tonic's own default is 4 MiB)\n\
       --grpc-kv-events <bool>  serve the gRPC subscription to KV-cache events (default true);\n\
                                false refuses it as an engine without the call does, while the\n\
                                engines keep their prefix cache and the load records stay served\n\
       --zmq-wire <vllm|tokenspeed|sglang>  the engine wire the ZMQ ranks speak (default vllm;\n\
                                tokenspeed serves v0.1.1; sglang serves canned v0.5.21 ranks)\n\
       --zmq-handshake <addr>   frontend ipc:// handshake addr (required if --zmq-count > 0)\n\
       --zmq-count <n>          number of ZMQ mock EngineCore ranks (default 0)\n\
       --zmq-start-index <n>    engine index of the first ZMQ rank (default 0)\n\
       --zmq-step-ms <ms>       the ranks' step period: one output message per period with the next\n\
                                token of every running request (an engine's step; a faster request\n\
                                waits its turn); 0 sends one message per token (default 0)\n\
       --zmq-lockstep           the ranks step as one lockstep data-parallel group: they sync every\n\
                                step, park together when idle and wake on the frontend's wave start\n\
                                (needs --zmq-count of 2 or more and --zmq-step-ms); off, every rank\n\
                                is an independent engine\n\
       --zmq-add-delay-ms <ms>  how long after reading an add a rank's loop sees it, as an engine's\n\
                                input thread preprocesses a request first (a wave start lands at\n\
                                once; default 0)\n\
       --zmq-disable-log-stats <bool>  on --zmq-wire vllm, omit scheduler_stats and scheduling\n\
                                events on every batch from the first on (as vLLM\n\
                                --disable-log-stats; default false; keeps prefill_stats and batch\n\
                                timestamps)\n\
       --model <id|dir>         advertised model id, or a model directory whose\n\
                                generation_config.json gives the sampling defaults gRPC\n\
                                workers report (default mock-model)\n\
       --tokenizer <path>       tokenizer path for gRPC autoload (default = model)\n\
       --advertised-tokenizer-path <path>  override tokenizer path advertised in GetModelInfo\n\
       --tokenizer-bundle <dir> zip and stream tokenizer files from <dir> on GetTokenizer\n\
       --gen-ms <ms>            canned per-request latency (default 0)\n\
       --output-tokens <n>      output tokens per request when unspecified (default 8)\n\
       --output-prefix-ids <a,b,..>  token ids every output starts with, before the synthetic ids\n\
                                (a stream shaped for a gateway that parses the engine's tokens: the\n\
                                canned gRPC/ZMQ workers and the realistic engine; default none)\n\
       --server-arg <key>=<value>  a server argument the gRPC workers state, as a text, in their\n\
                                server info; repeat it for more\n\
       --capture <path>         append each gRPC Generate request to <path> as a JSON line\n\
       --script <path>          scripted answers (JSONL keyed by the prompt's token ids), served on\n\
                                every wire ahead of the engine; the admin API enqueues more\n\
       --record-upstream <url>  the gRPC workers run no engine: each forwards every call to the\n\
                                engine at <url> (http://host:port or grpc://host:port) and hands\n\
                                its answer back as it came (with --record); --script, --engine and\n\
                                --worker-type do not reach a gRPC worker that records\n\
       --record <path>          with --record-upstream: append each Generate exchange to <path> as\n\
                                lines --script replays, and the engine's info answers and one\n\
                                tokenizer fetch to <path> with its extension replaced by\n\
                                info.jsonl\n\
     \n\
     Realistic engine simulator (vLLM pass loop over a block-level KV pool; opt-in):\n\
       --engine <canned|realistic>  engine mode (default canned)\n\
       --output-seed <request-id|prompt>  synthetic output identity (default request-id);\n\
                                prompt ignores transport IDs for repeatable cross-router output\n\
       --timing <polynomial|linear|fit:<path>>  pass duration model (default polynomial);\n\
                                fit:<path> reads a hardware calibration JSON (point tables or polynomials,\n\
                                KV capacity, block size, per-request overhead; flags given explicitly win)\n\
       --prefill-poly <a,b,c>   prefill ms = a + b*T + c*T^2 over uncached tokens T in the pass\n\
                                (default 16.50142,1.518344e-2,4.209989e-7; finite, within +-86400000)\n\
       --decode-poly <a,b,c>    decode ms = max(1, a + b*u + c*u^2) over KV utilisation u\n\
                                (default 5.74,54.01,-25.74; finite, within +-86400000)\n\
       --prefill-tps <f>        linear model: prefill tokens/sec (default 8000; finite, at least 1; selects linear)\n\
       --decode-base-ms <f>     linear model: fixed decode-step ms (default 6.0; 0 to 86400000)\n\
       --decode-per-req-ms <f>  linear model: decode ms per running request (default 0.35; 0 to 86400000)\n\
       --max-batched-tokens <n> token budget per pass (default 8192)\n\
       --max-running <n>        max sequences per pass (default 256)\n\
       --kv-tokens <n>          KV cache capacity in tokens (default 524288)\n\
       --kv-blocks <n>          KV cache capacity in blocks (overrides --kv-tokens)\n\
       --worker-kv-tokens <worker=n,..>  the named workers' KV capacity in tokens instead, at\n\
                                most the fleet's or a calibration's pool (grpc:<port>,\n\
                                http:<port> or zmq:<index>; a generating worker, or a gRPC or ZMQ\n\
                                prefill worker under --prefill-engine true); their decode\n\
                                keeps the fleet's step time: a pool's size is room, not speed\n\
       --worker-pass-time-scale <worker=f,..>  the named workers' passes take f times the\n\
                                timing model's duration (0.001 to 1000; above 1 a slower engine)\n\
       --worker-load-values <worker=name:value[:unit[:age_ms]],..>  named values the named\n\
                                workers state on every load report (GetLoads, /v1/loads, the\n\
                                pushed record), as given; a worker named again states one\n\
                                more, and grpc:<port>:r<k> names one rank's own list\n\
       --global-l3-blocks <n>   process-wide shared KV tier every engine writes to and restores\n\
                                prefixes from, in blocks (default 0: off; a generating worker's\n\
                                realistic engine or a gRPC or ZMQ prefill worker's under\n\
                                --prefill-engine true, --prefix-cache true and one main-attention\n\
                                cache group only)\n\
       --global-l3-ms-per-token <f>  pass time per token restored from the shared tier (default 0;\n\
                                0 to 86400000; needs --global-l3-blocks)\n\
       --request-overhead-ms <f>  fixed per-request latency added to every event of a stream\n\
                                (default 0; 0 to 86400000)\n\
       --block-size <n>         cache block/page size in tokens (default 16)\n\
       --prefix-cache <bool>    enable prefix caching + KV events (default true)\n\
       --prefix-hit-step <n>    round reused prefix hits down to a multiple of n tokens, a\n\
                                positive multiple of --block-size (default off: reuse by block)\n\
       --prefill-first <bool>   SGLang-style: a pass with prefill runs prefill only (default false)\n\
       --prefill-plan-ahead <bool>  with --prefill-first true: fix the next pass when a\n\
                                prefill-only pass is put together or prefill work is left waiting,\n\
                                so arrivals during that pass wait until the pass after (default\n\
                                false; needs --prefill-first true)\n\
       --reserve-full-isl <bool>  admit a prompt only with KV room for all of it beyond its cached\n\
                                blocks, head-of-line (vLLM's scheduler_reserve_full_isl; default true)\n\
       --context-length <n>     advertised context length (default 32768)\n\
       --media-tokens-per-item <n>  prompt tokens each image, audio or video part of an HTTP chat\n\
                                or Messages request adds where it stands; set, the generate\n\
                                routes take a body past 2 MiB (default 0)\n\
       --kv-events-zmq-base-port <port>  ZMQ KV-event publishers (needs --prefix-cache true):\n\
                                stride-2 (base+2i/+1), or contiguous base+i with replay-base below\n\
                                (required when --grpc-dp-size > 1)\n\
       --kv-events-zmq-replay-base-port <port>  contiguous replay base (replay_base+i)\n\
       --kv-events-replay <bool>  serve replay requests on the ROUTER port (default true)\n\
       --kv-events-topic <s>    topic frame (default empty, as vLLM)\n\
       --kv-events-buffer-steps <n>  batches kept for replay (default 10000)\n\
       --kv-events-wire <vllm|sglang>  which engine's publisher to imitate (default vllm)\n\
       --kv-cache-groups <kind[:window],...>  the KV cache groups a realistic engine publishes, exactly
                                one of them a main-attention kind, at any index (default full_attention),
                                one to eight of full_attention, mla_attention, sink_full_attention,
                                sliding_window:<tokens>, sliding_window_mla:<tokens> and mamba: a
                                window group retains the window tail and a Mamba group the state block
                                at both prompt replay boundaries (resend at prompt tokens minus one and
                                extension at prompt tokens, floored to blocks) plus the latest computed
                                decode block past the prompt when a request is freed, as vLLM 0.35.0
                                retains them by default (one main-attention group on the SGLang wire)\n\
       --loads-like <mock|vllm>  kept for starts that name it: both values report the same\n\
                                figures (the vLLM servicer fills all the simulator knows)\n\
       --step-reports <bool>    the load record says the wire reports every scheduler step (as\n\
                                vLLM's stats-only step batches do) instead of token batches only\n\
                                (default false): decides which bound the gateway judges the\n\
                                engine's silence against\n\
       --supports-vision <bool> what the gRPC workers' model info says of vision input from\n\
                                their start (default: no entry, so an encode worker on the vLLM\n\
                                wire says true and every other worker false); the gateway\n\
                                refuses an image request to vLLM-wire workers that all say\n\
                                false; the admin API's info patch sets the same entry later\n\
       --admin-port <port>      process-wide admin API: fleet, request records with the\n\
                                arrival-time oracle, cache dumps, resets (default off)\n\
       --worker-type <prefill|decode|encode>  the role of the HTTP workers alone, or of the gRPC\n\
                                workers and ZMQ ranks together, in a disaggregated fleet\n\
                                (default none): a prefill worker answers every request with the\n\
                                prompt side's completion alone (no output, no script), a decode\n\
                                worker generates as a regular one, an encode worker answers the\n\
                                encoder's side of the media handoff (the vllm gRPC wire's encoder\n\
                                completion, the tokenspeed and sglang wires' encoder service); each\n\
                                advertises the role in its server info (disaggregation_mode; kv_role and\n\
                                ec_role behind their connectors on the vllm wire)\n\
       --kv-connector <mooncake|nixl|moriio>  KV transfer connector for disaggregated HTTP\n\
                                and vLLM gRPC prefill hand-off and vLLM gRPC server info (default\n\
                                mooncake; also takes MooncakeConnector|NixlConnector|MoRIIOConnector;\n\
                                needs --worker-type prefill or decode; ZMQ prefill does not emit\n\
                                kv_transfer_params yet; overridden by --server-arg\n\
                                kv_connector=... and POST /admin/info/{port})\n\
       --encode-ms-per-item <ms>  how long an encode worker takes for each media reference it\n\
                                encodes (default 0): an admitted request's answer waits that\n\
                                long for each reference it takes, and a prefill worker on the\n\
                                tokenspeed or sglang wire holds its answer that long for each\n\
                                media item an encode worker encodes for it; a nonzero value\n\
                                needs --worker-type encode, or prefill on gRPC workers of\n\
                                those wires with no ZMQ rank\n\
       --bootstrap-base-port <port>  first bootstrap port of the prefill or encode workers: worker\n\
                                i binds base+i (a ZMQ rank I binds base+grpc_count+I, after the\n\
                                gRPC workers), accepts and closes each connection (the gateway's\n\
                                probe) and advertises it (disaggregation_bootstrap_port)\n\
                                (default none; a ZMQ prefill rank needs one)\n\
       --prefill-engine <bool>  a gRPC prefill worker or ZMQ prefill rank runs each prompt on its\n\
                                realistic engine as a request of no output, so its prefix cache,\n\
                                its request records, its KV events and its load record see the\n\
                                prompt, and answers the prompt side once the prompt is prefilled\n\
                                (on gRPC with cached_tokens; on ZMQ with one terminal output\n\
                                carrying prefill_stats and scheduling events; default false:\n\
                                answered without the engine); needs --engine realistic and\n\
                                --worker-type prefill on gRPC workers or ZMQ ranks\n\
       --drain-timeout-secs <s> on SIGTERM or SIGINT, how long the requests in flight may\n\
                                finish before the process exits regardless (default 5)\n\
     \n\
     Environment:\n\
       SMG_PAIRING_PROTOCOL=<name>  advertised by every gRPC worker as pairing_protocol, as the engine\n\
                                servicers do: the gateway pairs a prefill and a decode that name the\n\
                                same one (default none advertised)\n"
        .to_string()
}

const SAMPLING_DEFAULT_KEYS: [&str; 5] = [
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
];

pub fn sampling_defaults_json(model_dir: &Path) -> String {
    if !model_dir.is_dir() {
        return String::new();
    }
    let path = model_dir.join("generation_config.json");
    let raw = match std::fs::read_to_string(&path) {
        Ok(raw) => raw,
        // A model without the file declares no defaults; any other failure to read it is
        // warned, so a bed with a broken fixture does not read like such a model.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return String::new(),
        Err(e) => {
            tracing::warn!("{}: not read, no sampling defaults: {e}", path.display());
            return String::new();
        }
    };
    let config = match serde_json::from_str::<serde_json::Value>(&raw) {
        Ok(serde_json::Value::Object(config)) => config,
        Ok(_) => {
            tracing::warn!(
                "{}: not a JSON object, no sampling defaults",
                path.display()
            );
            return String::new();
        }
        Err(e) => {
            tracing::warn!(
                "{}: does not parse, no sampling defaults: {e}",
                path.display()
            );
            return String::new();
        }
    };
    let defaults: serde_json::Map<String, serde_json::Value> = SAMPLING_DEFAULT_KEYS
        .iter()
        .filter_map(|&key| {
            config
                .get(key)
                .filter(|value| !value.is_null())
                .map(|value| (key.to_string(), value.clone()))
        })
        .collect();
    if defaults.is_empty() {
        String::new()
    } else {
        serde_json::Value::Object(defaults).to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(flags: &[&str]) -> Result<Config, String> {
        Config::parse(flags.iter().map(|flag| (*flag).to_string()))
    }

    #[test]
    fn a_worker_override_changes_the_named_workers_engine_alone() {
        let cfg = parse(&[
            "--engine",
            "realistic",
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "3",
            "--kv-tokens",
            "131072",
            "--worker-kv-tokens",
            "grpc:19001=65536",
            "--worker-pass-time-scale",
            "grpc:19001=2,grpc:19002=0.5",
        ])
        .expect("overrides on two of three workers");
        let named = cfg.engine_for("grpc:19001");
        assert_eq!(named.kv_capacity_tokens, 65_536);
        assert_eq!(named.decode_reference_tokens, Some(131_072));
        assert_eq!(named.pass_time_scale, 2.0);
        let faster = cfg.engine_for("grpc:19002");
        assert_eq!(faster.kv_capacity_tokens, 131_072);
        assert_eq!(faster.decode_reference_tokens, None);
        assert_eq!(faster.pass_time_scale, 0.5);
        let untouched = cfg.engine_for("grpc:19000");
        assert_eq!(untouched.kv_capacity_tokens, 131_072);
        assert_eq!(untouched.pass_time_scale, 1.0);
        let calibrated = Config {
            engine: EngineParams {
                decode_reference_tokens: Some(393_216),
                ..cfg.engine.clone()
            },
            ..cfg
        };
        assert_eq!(
            calibrated.engine_for("grpc:19001").decode_reference_tokens,
            Some(393_216)
        );
    }

    #[test]
    fn load_values_are_stated_per_worker_and_per_rank_in_the_flags_order() {
        let fleet = [
            "--engine",
            "realistic",
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "2",
            "--grpc-dp-size",
            "2",
            "--http-base-port",
            "18000",
            "--http-count",
            "1",
        ];
        let with = |flags: &[&str]| parse(&[&fleet[..], flags].concat());
        let cfg = with(&[
            "--worker-load-values",
            "grpc:19000=queue_age:6.5:ms:37,grpc:19000=read_rate:0.125,grpc:19000:r1=queue_age:1.5:ms",
            "--worker-load-values",
            "http:18000=queue_age:nan",
        ])
        .expect("values on two workers and a rank");
        let value = |name: &str, unit: &str, value: f64, age_ms| NamedValue {
            name: name.to_string(),
            unit: unit.to_string(),
            value,
            age_ms,
        };
        assert_eq!(
            cfg.load_values("grpc:19000", 0),
            [
                value("queue_age", "ms", 6.5, Some(37)),
                value("read_rate", "", 0.125, None)
            ]
        );
        assert_eq!(
            cfg.load_values("grpc:19000", 1),
            [value("queue_age", "ms", 1.5, None)]
        );
        assert!(cfg.load_values("grpc:19001", 0).is_empty());
        let stated = cfg.load_values("http:18000", 0);
        assert!(stated.len() == 1 && stated[0].value.is_nan());
        let refused = |item: &str, reason: &str| {
            let err = with(&["--worker-load-values", item]).expect_err("refused");
            assert!(err.contains(reason), "{item}: {err}");
        };
        for worker in [
            "grpc:19002",
            "http:19000",
            "zmq:0",
            "grpc:19000:r2",
            "grpc:19000:r01",
            "grpc:19000:r+1",
        ] {
            refused(
                &format!("{worker}=queue_age:1"),
                "no gRPC or HTTP worker of this process",
            );
        }
        for item in [
            "grpc:19000",
            "grpc:19000=queue_age",
            "grpc:19000=queue_age:fast",
            "grpc:19000=queue_age:1:ms:soon",
        ] {
            refused(item, "want worker=name:value");
        }
        for (fleet, worker) in [
            (
                ["--zmq-count", "1", "--zmq-handshake", "ipc://unused"],
                "zmq:0",
            ),
            (["--http-count", "1", "--http-base-port", "0"], "http:0"),
        ] {
            parse(&fleet).expect("the fleet alone");
            let item = format!("{worker}=queue_age:1");
            let err = parse(&[&fleet[..], &["--worker-load-values", item.as_str()]].concat())
                .expect_err("refused");
            assert!(
                err.contains("no gRPC or HTTP worker of this process"),
                "{err}"
            );
        }
    }

    #[test]
    fn a_worker_override_is_refused_unless_it_takes() {
        let fleet = [
            "--engine",
            "realistic",
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "2",
            "--http-base-port",
            "18000",
            "--http-count",
            "1",
        ];
        let with = |flags: &[&str]| parse(&[&fleet[..], flags].concat());
        for worker in ["grpc:19000", "grpc:19001", "http:18000"] {
            let flag = format!("{worker}=2");
            with(&["--worker-pass-time-scale", &flag])
                .unwrap_or_else(|e| panic!("{worker} is a worker of the process: {e}"));
        }
        let refused = |flags: &[&str], reason: &str| {
            let err = with(flags).expect_err("refused");
            assert!(err.contains(reason), "{flags:?}: {err}");
        };
        for worker in [
            "grpc:19002",
            "grpc:019001",
            "grpc:+19001",
            "http:19000",
            "zmq:0",
        ] {
            let flag = format!("{worker}=65536");
            refused(&["--worker-kv-tokens", &flag], "no worker of this process");
        }
        refused(
            &["--worker-kv-tokens", "grpc:19000=8"],
            "less than one block",
        );
        refused(
            &["--worker-pass-time-scale", "grpc:19000=1,grpc:19000=2"],
            "names grpc:19000 twice",
        );
        refused(
            &[
                "--worker-pass-time-scale",
                "grpc:19000=1",
                "--worker-pass-time-scale",
                "grpc:19000=2",
            ],
            "names grpc:19000 twice",
        );
        for scale in ["0", "-1", "0.0009", "1001", "inf", "NaN"] {
            let flag = format!("grpc:19000={scale}");
            refused(
                &["--worker-pass-time-scale", &flag],
                "a number from 0.001 to 1000",
            );
        }
        with(&[
            "--worker-pass-time-scale",
            "grpc:19000=0.001,grpc:19001=1000",
        ])
        .expect("the scale's ends");
        refused(
            &["--worker-pass-time-scale", "grpc:19000"],
            "want worker=value",
        );
        let canned = parse(&[
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
            "--worker-kv-tokens",
            "grpc:19000=65536",
        ])
        .expect_err("a canned engine has no pool");
        assert!(canned.contains("needs --engine realistic"), "{canned}");
        refused(
            &[
                "--kv-tokens",
                "131072",
                "--worker-kv-tokens",
                "grpc:19000=262144",
            ],
            "more than 131072, the largest pool its decode cost is measured against",
        );
        refused(
            &[
                "--grpc-dp-size",
                "2",
                "--worker-kv-tokens",
                "grpc:19001:r1=65536",
            ],
            "a rank of grpc:19001",
        );
        for (size, rank) in [("1", "grpc:19000:r0"), ("2", "grpc:19001:r2")] {
            let flag = format!("{rank}=65536");
            refused(
                &["--grpc-dp-size", size, "--worker-kv-tokens", &flag],
                "no worker of this process",
            );
        }
        with(&[
            "--timing",
            "linear",
            "--kv-tokens",
            "131072",
            "--worker-kv-tokens",
            "grpc:19000=262144",
        ])
        .expect("a larger pool under linear timing");
        let dir = tempfile::tempdir().expect("a directory for the calibration");
        let fit = dir.path().join("fit.json");
        std::fs::write(
            &fit,
            r#"{"prefill": [16.5, 0.015, 4e-7], "decode": [5.7, 54.0, -25.7], "kv_capacity_tokens": 393216}"#,
        )
        .expect("write the calibration");
        let timing = format!("fit:{}", fit.display());
        let calibrated = |pool: &str| {
            with(&[
                "--timing",
                &timing,
                "--kv-blocks",
                "8192",
                "--worker-kv-tokens",
                pool,
            ])
        };
        calibrated("grpc:19000=262144").expect("under the calibration's pool");
        let over = calibrated("grpc:19000=400000").expect_err("over the calibration's pool");
        assert!(over.contains("more than 393216"), "{over}");
        let prefill = parse(&[
            "--engine",
            "realistic",
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
            "--worker-type",
            "prefill",
            "--worker-pass-time-scale",
            "grpc:19000=2",
        ])
        .expect_err("a prefill worker runs no passes");
        assert!(
            prefill.contains("workers answer without running"),
            "{prefill}"
        );
        let past_the_ports = parse(&[
            "--engine",
            "realistic",
            "--grpc-base-port",
            "65535",
            "--grpc-count",
            "2",
            "--worker-kv-tokens",
            "grpc:65536=65536",
        ])
        .expect_err("no port is 65536");
        assert!(
            past_the_ports.contains("no worker of this process"),
            "{past_the_ports}"
        );
        let zmq = |worker: &str| {
            let flag = format!("{worker}=65536");
            parse(&[
                "--engine",
                "realistic",
                "--zmq-handshake",
                "ipc:///tmp/unused",
                "--zmq-count",
                "2",
                "--zmq-start-index",
                "4",
                "--worker-kv-tokens",
                &flag,
            ])
        };
        for worker in ["zmq:4", "zmq:5"] {
            zmq(worker).unwrap_or_else(|e| panic!("{worker} is a rank of the process: {e}"));
        }
        for worker in ["zmq:3", "zmq:6"] {
            let err = zmq(worker).expect_err("not a rank of the process");
            assert!(err.contains("no worker of this process"), "{worker}: {err}");
        }
    }

    #[test]
    fn fit_with_decode_table_skips_utilisation_cap_and_reference() {
        let dir = tempfile::tempdir().expect("tempdir for calibration");
        let fit = dir.path().join("fit-batch.json");
        std::fs::write(
            &fit,
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]],
                "decode_table_vs_batch_ms": [[1, 6], [8, 7], [32, 10], [128, 14]],
                "kv_capacity_tokens": 393216}"#,
        )
        .expect("write calibration");
        let timing = format!("fit:{}", fit.display());
        let cfg = parse(&[
            "--engine",
            "realistic",
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
            "--timing",
            &timing,
            "--kv-blocks",
            "8192",
            "--worker-kv-tokens",
            "grpc:19000=400000",
        ])
        .expect("decode table reads no utilisation, so larger worker pool is allowed");
        assert!(!cfg.engine.timing.reads_utilisation());
        assert_eq!(cfg.engine.decode_reference_tokens, None);
        let worker = cfg.engine_for("grpc:19000");
        assert_eq!(worker.kv_capacity_tokens, 400_000);
        assert_eq!(worker.decode_reference_tokens, None);

        let bad = dir.path().join("fit-bad.json");
        std::fs::write(
            &bad,
            r#"{"prefill_table_ms": [[1, 20], [1024, 70]],
                "decode_table_vs_batch_ms": [[0, 6], [8, 7]]}"#,
        )
        .expect("write bad calibration");
        let err = parse(&[
            "--engine",
            "realistic",
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
            "--timing",
            &format!("fit:{}", bad.display()),
        ])
        .expect_err("zero batch in decode table is rejected");
        assert!(err.contains("decode_table_vs_batch_ms"), "{err}");
    }

    #[test]
    fn the_shared_tier_flags_set_the_tier_and_are_refused_where_it_would_not_take() {
        let realistic = [
            "--engine",
            "realistic",
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
        ];
        let with = |flags: &[&str]| parse(&[&realistic[..], flags].concat());
        let cfg = with(&[
            "--global-l3-blocks",
            "4096",
            "--global-l3-ms-per-token",
            "0.002",
        ])
        .expect("a tier");
        assert_eq!(cfg.engine.global_l3_blocks, 4096);
        assert_eq!(cfg.engine.global_l3_ms_per_token, 0.002);
        assert_eq!(with(&[]).expect("no tier").engine.global_l3_blocks, 0);
        let refused = |flags: &[&str], reason: &str| {
            let err = with(flags).expect_err("refused");
            assert!(err.contains(reason), "{flags:?}: {err}");
        };
        refused(
            &["--global-l3-blocks", "4096", "--prefix-cache", "false"],
            "needs --prefix-cache true",
        );
        for role in ["prefill", "encode"] {
            refused(
                &["--global-l3-blocks", "4096", "--worker-type", role],
                "workers answer without running their engine's passes",
            );
        }
        with(&["--global-l3-blocks", "4096", "--worker-type", "decode"])
            .expect("a decode worker runs its engine's passes");
        for groups in ["full_attention,sliding_window:128", "sliding_window:128"] {
            refused(
                &["--global-l3-blocks", "4096", "--kv-cache-groups", groups],
                "one KV cache group of a main-attention kind",
            );
        }
        with(&[
            "--global-l3-blocks",
            "4096",
            "--kv-cache-groups",
            "mla_attention",
        ])
        .expect("one main-attention group of another kind");
        refused(
            &["--global-l3-ms-per-token", "0.002"],
            "needs --global-l3-blocks",
        );
        for price in ["-1", "inf", "NaN", "86400001"] {
            refused(
                &[
                    "--global-l3-blocks",
                    "4096",
                    "--global-l3-ms-per-token",
                    price,
                ],
                "a finite number from 0 to 86400000",
            );
        }
        let canned = parse(&[
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
            "--global-l3-blocks",
            "4096",
        ])
        .expect_err("a canned engine has no tier");
        assert!(canned.contains("needs --engine realistic"), "{canned}");
    }

    #[test]
    fn timing_flags_refuse_non_finite_negative_and_oversized_values() {
        let base = ["--engine", "realistic", "--http-count", "1"];
        let with = |flags: &[&str]| parse(&[&base[..], flags].concat());
        let ms_bad = ["NaN", "inf", "-inf", "-1", "86400001", "1e22", "1e30"];

        with(&[]).expect("defaults parse");
        with(&["--timing", "linear"]).expect("linear defaults parse");

        for (prefix, flag) in [
            (&[][..], "--decode-base-ms"),
            (&[][..], "--decode-per-req-ms"),
            (&[][..], "--request-overhead-ms"),
            (
                &["--global-l3-blocks", "16"][..],
                "--global-l3-ms-per-token",
            ),
        ] {
            for ok in ["0", "86400000"] {
                with(&[prefix, &[flag, ok]].concat())
                    .unwrap_or_else(|e| panic!("{flag} {ok} rejected: {e}"));
            }
            for bad in ms_bad {
                let err = with(&[prefix, &[flag, bad]].concat())
                    .expect_err(&format!("{flag} {bad} refused"));
                assert!(
                    err.contains(flag) && err.contains("from 0 to 86400000"),
                    "{flag} {bad}: {err}"
                );
            }
        }

        for flag in ["--prefill-poly", "--decode-poly"] {
            for ok in ["0,0,0", "-86400000,0,86400000", "5.74,54.01,-25.74"] {
                with(&[flag, ok]).unwrap_or_else(|e| panic!("{flag} {ok} rejected: {e}"));
            }
            for bad in [
                "NaN,0,0",
                "0,inf,0",
                "0,0,-inf",
                "86400001,0,0",
                "0,-86400001,0",
                "0,0,1e22",
                "1e30,0,0",
            ] {
                let err = with(&[flag, bad]).expect_err(&format!("{flag} {bad} refused"));
                assert!(
                    err.contains(flag) && err.contains("from -86400000 to 86400000"),
                    "{flag} {bad}: {err}"
                );
            }
        }

        for ok in ["1", "8000", "1e9"] {
            with(&["--prefill-tps", ok])
                .unwrap_or_else(|e| panic!("--prefill-tps {ok} rejected: {e}"));
        }
        for bad in ["NaN", "inf", "-inf", "0", "-1", "0.001", "0.999"] {
            let err =
                with(&["--prefill-tps", bad]).expect_err(&format!("--prefill-tps {bad} refused"));
            assert!(
                err.contains("--prefill-tps") && err.contains("at least 1"),
                "{bad}: {err}"
            );
        }
    }

    #[test]
    fn the_kv_cache_groups_flag_names_each_group_and_stays_single_on_the_sglang_wire() {
        let grpc = ["--grpc-base-port", "19000", "--grpc-count", "1"];
        let with = |flags: &[&str]| parse(&[&grpc[..], flags].concat());
        let cfg = with(&[
            "--kv-cache-groups",
            "full_attention,sliding_window:128,mamba",
        ])
        .expect("three groups");
        assert_eq!(
            cfg.engine.kv_cache_groups,
            vec![
                KvCacheGroup::full_attention(),
                KvCacheGroup {
                    kind: "sliding_window".to_string(),
                    sliding_window: 128,
                },
                KvCacheGroup {
                    kind: "mamba".to_string(),
                    sliding_window: 0,
                },
            ]
        );
        for spec in [
            "full_attention,mamba",
            "sliding_window:64",
            "sliding_window_mla:64",
        ] {
            let err = with(&["--kv-events-wire", "sglang", "--kv-cache-groups", spec])
                .expect_err("one main-attention group on the SGLang wire");
            assert!(err.contains("one cache group"), "{spec}: {err}");
        }
        for spec in ["full_attention", "mla_attention", "sink_full_attention"] {
            assert!(
                with(&["--kv-events-wire", "sglang", "--kv-cache-groups", spec]).is_ok(),
                "{spec} is a single main-attention group on the SGLang wire"
            );
        }
        for spec in [
            "sliding_window:64",
            "sliding_window:64,mamba",
            "sliding_window:64,full_attention",
            "mamba,full_attention",
            "mamba,mla_attention,sliding_window:32",
        ] {
            let cfg = with(&["--kv-cache-groups", spec]).expect(spec);
            assert_eq!(
                cfg.engine.kv_cache_groups.len(),
                spec.matches(',').count() + 1,
                "{spec}"
            );
        }
        for (spec, reason) in [
            ("sliding_window", "needs its window"),
            ("full_attention,sliding_window_mla:0", "needs its window"),
            ("mamba:128", "has no window"),
            ("full_attention:64", "has no window"),
            ("swa:128", "unknown cache group kind"),
            ("sliding-window:128", "unknown cache group kind"),
            ("mamba", "starts with a window group"),
            ("mamba,sliding_window:64", "starts with a window group"),
            (
                "full_attention,mla_attention",
                "at most one group is the main-attention group",
            ),
            (
                "full_attention,mamba,mamba,mamba,mamba,mamba,mamba,mamba,mamba",
                "takes one to eight groups",
            ),
        ] {
            let err = with(&["--kv-cache-groups", spec]).expect_err(spec);
            assert!(err.contains(reason), "{spec}: {err}");
        }
    }

    #[test]
    fn the_grpc_wire_defaults_to_tokenspeed_and_takes_the_four_names() {
        let grpc = ["--grpc-base-port", "19000", "--grpc-count", "1"];
        assert_eq!(
            parse(&grpc).expect("defaults").grpc_wire,
            SchedulerWire::TokenSpeed
        );
        for (name, wire) in [
            ("tokenspeed", SchedulerWire::TokenSpeed),
            ("vllm", SchedulerWire::Vllm),
            ("sglang", SchedulerWire::Sglang),
            ("trtllm", SchedulerWire::Trtllm),
        ] {
            let cfg = parse(&[&grpc[..], &["--grpc-wire", name]].concat()).expect(name);
            assert_eq!(cfg.grpc_wire, wire);
            assert_eq!(cfg.grpc_wire.as_str(), name);
        }
        let last = parse(&[&grpc[..], &["--grpc-wire", "vllm", "--grpc-wire", "sglang"]].concat())
            .expect("two flags");
        assert_eq!(last.grpc_wire, SchedulerWire::Sglang);
        let refused =
            parse(&[&grpc[..], &["--grpc-wire", "mlx"]].concat()).expect_err("an unknown wire");
        assert!(
            refused.contains("--grpc-wire must be tokenspeed|vllm|sglang|trtllm, got mlx"),
            "{refused}"
        );
    }

    #[test]
    fn a_role_on_the_trtllm_wire_is_refused_at_the_start() {
        let grpc = [
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
            "--grpc-wire",
            "trtllm",
        ];
        for role in ["prefill", "decode", "encode"] {
            let refused = parse(&[&grpc[..], &["--worker-type", role]].concat())
                .expect_err("a role on the trtllm wire");
            assert!(
                refused.contains("--worker-type is not served on --grpc-wire trtllm"),
                "{role}: {refused}"
            );
        }
        assert_eq!(
            parse(&grpc).expect("no role").grpc_wire,
            SchedulerWire::Trtllm
        );
    }

    #[test]
    fn a_capture_needs_the_tokenspeed_wire() {
        let flags = [
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
            "--capture",
            "/tmp/requests.jsonl",
        ];
        assert!(parse(&flags).is_ok(), "the default wire captures");
        let refused = parse(&[&flags[..], &["--grpc-wire", "vllm"]].concat())
            .expect_err("a capture on the vllm wire");
        assert!(
            refused.contains("--capture") && refused.contains("not vllm"),
            "{refused}"
        );
    }

    #[test]
    fn sampling_defaults_are_the_generation_configs_advertised_keys() {
        let dir = tempfile::tempdir().expect("a model directory");
        std::fs::write(
            dir.path().join("generation_config.json"),
            r#"{"bos_token_id": 1, "do_sample": true, "temperature": 0.7, "top_p": 0.8,
                "top_k": 20, "min_p": null, "repetition_penalty": 1.05, "max_new_tokens": 32}"#,
        )
        .expect("write the config");
        assert_eq!(
            sampling_defaults_json(dir.path()),
            r#"{"temperature":0.7,"top_p":0.8,"top_k":20,"repetition_penalty":1.05}"#
        );
        let flags = ["--grpc-base-port", "19000", "--grpc-count", "1", "--model"];
        let cfg = parse(&[&flags[..], &[dir.path().to_str().expect("utf-8 path")]].concat())
            .expect("a model directory");
        assert_eq!(
            cfg.default_sampling_params_json,
            r#"{"temperature":0.7,"top_p":0.8,"top_k":20,"repetition_penalty":1.05}"#
        );
    }

    #[test]
    fn sampling_defaults_are_empty_without_a_directory_a_config_or_the_keys() {
        assert_eq!(sampling_defaults_json(Path::new("owner/model-id")), "");
        let dir = tempfile::tempdir().expect("a model directory");
        assert_eq!(sampling_defaults_json(dir.path()), "", "no config file");
        let config = dir.path().join("generation_config.json");
        std::fs::write(
            &config,
            r#"{"bos_token_id": 1, "max_new_tokens": 32, "top_k": null}"#,
        )
        .expect("write the config");
        assert_eq!(sampling_defaults_json(dir.path()), "", "none of the keys");
        std::fs::write(&config, "not json").expect("write the config");
        assert_eq!(
            sampling_defaults_json(dir.path()),
            "",
            "a config that does not parse"
        );
        assert_eq!(
            parse(&["--grpc-base-port", "19000", "--grpc-count", "1"])
                .expect("defaults")
                .default_sampling_params_json,
            "",
            "the default model id is no directory"
        );
    }

    #[test]
    fn output_seed_is_explicit_and_rejects_unknown_modes() {
        let grpc = ["--grpc-base-port", "19000", "--grpc-count", "1"];
        assert_eq!(
            parse(&grpc).expect("defaults").engine.output_seed,
            OutputSeed::RequestId
        );
        for (flag, expected) in [
            ("prompt", OutputSeed::Prompt),
            ("request-id", OutputSeed::RequestId),
        ] {
            let cfg =
                parse(&[&grpc[..], &["--output-seed", flag]].concat()).expect("valid seed mode");
            assert_eq!(cfg.engine.output_seed, expected);
        }
        assert!(parse(&[&grpc[..], &["--output-seed", "random"]].concat())
            .expect_err("unknown seed mode")
            .contains("--output-seed must be request-id|prompt"));
    }

    #[test]
    fn publishers_carry_their_worker_rank_and_port() {
        let cfg = Config {
            realistic: true,
            kv_events_zmq_base_port: Some(19_000),
            ..Config::default()
        };
        let grpc = cfg
            .kv_zmq_for(1, 0)
            .expect("publisher for a realistic engine");
        assert_eq!(
            (grpc.port, grpc.replay_port, grpc.dp_rank),
            (19_002, Some(19_003), None)
        );
        let rank = cfg.kv_zmq_for(3, 2).expect("publisher for a ZMQ rank");
        assert_eq!(
            (rank.port, rank.replay_port, rank.dp_rank),
            (19_006, Some(19_007), Some(2))
        );
        assert!(
            Config::default().kv_zmq_for(0, 0).is_none(),
            "no publisher for a canned worker"
        );
    }

    #[test]
    fn contiguous_kv_zmq_ports_use_unit_rank_stride() {
        let zmq_base = [
            "--zmq-handshake",
            "ipc:///tmp/mock-hs",
            "--zmq-count",
            "3",
            "--engine",
            "realistic",
        ];
        let cfg = parse(
            &[
                &zmq_base[..],
                &[
                    "--kv-events-zmq-base-port",
                    "19100",
                    "--kv-events-zmq-replay-base-port",
                    "19110",
                ],
            ]
            .concat(),
        )
        .expect("contiguous ZMQ layout parses");
        let actual: Vec<_> = (0..3u32)
            .map(|r| {
                let kv = cfg
                    .try_kv_zmq_for(r, r as i32)
                    .expect("valid rank config")
                    .expect("rank config");
                assert_eq!(cfg.kv_zmq_for(r, r as i32).as_ref(), Some(&kv));
                (kv.dp_rank, kv.pub_endpoint(), kv.replay_endpoint())
            })
            .collect();
        let expected: Vec<_> = (0..3u32)
            .map(|r| {
                (
                    Some(r as i32),
                    format!("tcp://127.0.0.1:{}", 19100 + r),
                    Some(format!("tcp://127.0.0.1:{}", 19110 + r)),
                )
            })
            .collect();
        assert_eq!(actual, expected);

        assert!(parse(
            &[
                &zmq_base[..],
                &["--kv-events-zmq-replay-base-port", "19110"]
            ]
            .concat()
        )
        .expect_err("replay base without pub base")
        .contains("--kv-events-zmq-replay-base-port requires --kv-events-zmq-base-port"));
        for (pub_base, replay_base) in [
            ("19100", "19100"),
            ("19100", "19101"),
            ("19100", "19102"),
            ("19102", "19100"),
        ] {
            let err = parse(
                &[
                    &zmq_base[..],
                    &[
                        "--kv-events-zmq-base-port",
                        pub_base,
                        "--kv-events-zmq-replay-base-port",
                        replay_base,
                    ],
                ]
                .concat(),
            )
            .expect_err("overlapping port ranges must fail");
            let ps: u32 = pub_base.parse().expect("pub base");
            let rs: u32 = replay_base.parse().expect("replay base");
            assert!(err.contains("overlap"), "{err}");
            assert!(
                err.contains(&format!(
                    "--kv-events-zmq-base-port {ps}..={}, --kv-events-zmq-replay-base-port {rs}..={}; 3 slots",
                    ps + 2,
                    rs + 2
                )),
                "{err}"
            );
        }
        assert!(parse(
            &[
                &zmq_base[..],
                &[
                    "--kv-events-zmq-base-port",
                    "19100",
                    "--kv-events-zmq-replay-base-port",
                    "19103",
                ],
            ]
            .concat(),
        )
        .is_ok());
        assert!(parse(
            &[
                &zmq_base[..],
                &[
                    "--kv-events-zmq-base-port",
                    "19103",
                    "--kv-events-zmq-replay-base-port",
                    "19100",
                ],
            ]
            .concat(),
        )
        .is_ok());
        for (pub_base, replay_base) in [("65533", "19100"), ("19100", "65533")] {
            assert!(parse(
                &[
                    &zmq_base[..],
                    &[
                        "--kv-events-zmq-base-port",
                        pub_base,
                        "--kv-events-zmq-replay-base-port",
                        replay_base,
                    ],
                ]
                .concat(),
            )
            .is_ok());
        }
        for (pub_base, replay_base) in [("65534", "19100"), ("19100", "65534")] {
            let err = parse(
                &[
                    &zmq_base[..],
                    &[
                        "--kv-events-zmq-base-port",
                        pub_base,
                        "--kv-events-zmq-replay-base-port",
                        replay_base,
                    ],
                ]
                .concat(),
            )
            .expect_err("u16 overflow must fail");
            let ps: u32 = pub_base.parse().expect("pub base");
            let rs: u32 = replay_base.parse().expect("replay base");
            assert!(err.contains("overflows u16"), "{err}");
            assert!(
                err.contains(&format!(
                    "--kv-events-zmq-base-port {ps}..={}, --kv-events-zmq-replay-base-port {rs}..={}; 3 slots",
                    ps + 2,
                    rs + 2
                )),
                "{err}"
            );
        }
        for (pub_base, replay_base) in [("0", "19100"), ("19100", "0")] {
            assert!(parse(
                &[
                    &zmq_base[..],
                    &[
                        "--kv-events-zmq-base-port",
                        pub_base,
                        "--kv-events-zmq-replay-base-port",
                        replay_base,
                    ],
                ]
                .concat(),
            )
            .expect_err("zero base port must fail")
            .contains("non-zero"));
        }
        assert!(parse(&[
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
            "--zmq-count",
            "0",
            "--zmq-start-index",
            "5",
            "--engine",
            "realistic",
            "--kv-events-zmq-base-port",
            "19100",
            "--kv-events-zmq-replay-base-port",
            "19101",
        ])
        .is_ok());
        assert!(parse(&[
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
            "--engine",
            "realistic",
            "--kv-events-zmq-base-port",
            "19100",
        ])
        .is_ok());
        assert!(usage().contains("--kv-events-zmq-replay-base-port"));
    }

    #[test]
    fn mixed_single_rank_grpc_and_zmq_share_contiguous_kv_zmq_slots() {
        let mixed_base = [
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
            "--zmq-handshake",
            "ipc:///tmp/mock-hs",
            "--zmq-count",
            "2",
            "--engine",
            "realistic",
            "--kv-events-zmq-base-port",
            "19100",
        ];
        assert!(parse(
            &[
                &mixed_base[..],
                &["--kv-events-zmq-replay-base-port", "19102"]
            ]
            .concat()
        )
        .expect_err("mixed 1+2=3 slots overlap at 19102")
        .contains("overlap"));
        let mixed = parse(
            &[
                &mixed_base[..],
                &["--kv-events-zmq-replay-base-port", "19103"],
            ]
            .concat(),
        )
        .expect("mixed 1 gRPC + 2 ZMQ fits at 19103");
        let g0 = mixed.kv_zmq_for(0, 0).expect("grpc slot 0");
        let z0 = mixed.kv_zmq_for(1, 0).expect("zmq slot 1");
        let z1 = mixed.kv_zmq_for(2, 1).expect("zmq slot 2");
        assert_eq!(
            (g0.port, g0.replay_port, g0.dp_rank),
            (19100, Some(19103), None)
        );
        assert_eq!(
            (z0.port, z0.replay_port, z0.dp_rank),
            (19101, Some(19104), Some(0))
        );
        assert_eq!(
            (z1.port, z1.replay_port, z1.dp_rank),
            (19102, Some(19105), Some(1))
        );

        let mixed_single_zmq = parse(&[
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
            "--zmq-handshake",
            "ipc:///tmp/mock-hs",
            "--zmq-count",
            "1",
            "--engine",
            "realistic",
            "--kv-events-zmq-base-port",
            "19100",
            "--kv-events-zmq-replay-base-port",
            "19110",
        ])
        .expect("mixed 1 gRPC + 1 ZMQ");
        assert_eq!(mixed_single_zmq.kv_zmq_for(0, 0).expect("g0").dp_rank, None);
        assert_eq!(mixed_single_zmq.kv_zmq_for(1, 0).expect("z0").dp_rank, None);
    }

    #[test]
    fn try_kv_zmq_for_validates_programmatic_config_literals_and_slot_overflow() {
        assert_eq!(Config::default().try_kv_zmq_for(0, 0), Ok(None));

        let replay_only = Config {
            realistic: true,
            kv_events_zmq_replay_base_port: Some(19110),
            ..Config::default()
        };
        assert!(replay_only
            .try_kv_zmq_for(0, 0)
            .expect_err("replay base without pub base must error")
            .contains("--kv-events-zmq-replay-base-port requires --kv-events-zmq-base-port"));

        let standalone = Config {
            realistic: true,
            kv_events_zmq_base_port: Some(19100),
            ..Config::default()
        };
        let r0 = standalone
            .try_kv_zmq_for(0, 0)
            .expect("standalone listener valid")
            .expect("standalone config");
        assert_eq!(
            (r0.port, r0.replay_port, r0.dp_rank),
            (19100, Some(19101), None)
        );

        let standalone_dp_no_replay = Config {
            realistic: true,
            grpc_dp_size: 2,
            kv_events_zmq_base_port: Some(19100),
            ..Config::default()
        };
        assert!(standalone_dp_no_replay
            .try_kv_zmq_for(0, 0)
            .expect_err("standalone dp>1 without replay base must error")
            .contains("--grpc-dp-size above 1 requires --kv-events-zmq-replay-base-port"));

        let standalone_dp_overlap = Config {
            kv_events_zmq_replay_base_port: Some(19101),
            ..standalone_dp_no_replay.clone()
        };
        assert!(standalone_dp_overlap
            .try_kv_zmq_for_grpc(0, 0)
            .expect_err("standalone dp=2 reserves 2 slots and detects overlap at 19101")
            .contains("overlap"));

        let standalone_dp = Config {
            kv_events_zmq_replay_base_port: Some(19102),
            ..standalone_dp_no_replay
        };
        let r0 = standalone_dp
            .try_kv_zmq_for_grpc(0, 0)
            .expect("standalone dp=2 rank 0 ok")
            .expect("rank 0 config");
        let r1 = standalone_dp
            .try_kv_zmq_for_grpc(0, 1)
            .expect("standalone dp=2 rank 1 ok")
            .expect("rank 1 config");
        assert_eq!(
            (r0.port, r0.replay_port, r0.dp_rank),
            (19100, Some(19102), Some(0))
        );
        assert_eq!(
            (r1.port, r1.replay_port, r1.dp_rank),
            (19101, Some(19103), Some(1))
        );
        assert_eq!(standalone_dp.try_kv_zmq_for(0, 0), Ok(Some(r0)));
        assert_eq!(standalone_dp.try_kv_zmq_for(1, 1), Ok(Some(r1)));

        let replay_edge = Config {
            realistic: true,
            grpc_count: 1,
            kv_events_zmq_base_port: Some(19100),
            kv_events_zmq_replay_base_port: Some(u16::MAX),
            ..Config::default()
        };
        let s0 = replay_edge
            .try_kv_zmq_for(0, 0)
            .expect("slot 0 fits u16::MAX")
            .expect("slot 0");
        assert_eq!((s0.port, s0.replay_port), (19100, Some(u16::MAX)));
        assert!(replay_edge
            .try_kv_zmq_for(1, 0)
            .expect_err("slot 1 replay overflows u16")
            .contains("overflows u16"));
        assert!(replay_edge.kv_zmq_for(1, 0).is_none());

        let pub_edge = Config {
            realistic: true,
            grpc_count: 1,
            kv_events_zmq_base_port: Some(u16::MAX),
            kv_events_replay: false,
            ..Config::default()
        };
        assert_eq!(
            pub_edge
                .try_kv_zmq_for(0, 0)
                .expect("slot 0 ok")
                .expect("slot 0")
                .port,
            u16::MAX
        );
        assert!(pub_edge
            .try_kv_zmq_for(1, 0)
            .expect_err("slot 1 PUB overflows u16")
            .contains("overflows u16"));

        let stride_replay_edge = Config {
            realistic: true,
            grpc_count: 1,
            kv_events_zmq_base_port: Some(65_533),
            ..Config::default()
        };
        assert!(stride_replay_edge
            .try_kv_zmq_for(1, 0)
            .expect_err("slot 1 stride-2 replay 65536 overflows u16")
            .contains("overflows u16"));
    }

    #[test]
    fn try_kv_zmq_for_detects_slot_overlap_when_counts_are_default() {
        let colliding = Config {
            realistic: true,
            grpc_count: 0,
            zmq_count: 0,
            kv_events_zmq_base_port: Some(19_100),
            kv_events_zmq_replay_base_port: Some(19_101),
            ..Config::default()
        };
        let s0 = colliding
            .try_kv_zmq_for(0, 0)
            .expect("slot 0 does not overlap")
            .expect("slot 0 config");
        assert_eq!((s0.port, s0.replay_port), (19_100, Some(19_101)));
        assert!(colliding
            .try_kv_zmq_for(1, 1)
            .expect_err("slot 1 collides with slot 0 replay port")
            .contains("overlap"));
        assert!(colliding.kv_zmq_for(1, 1).is_none());

        let disjoint = Config {
            kv_events_zmq_replay_base_port: Some(19_102),
            ..colliding
        };
        let s1 = disjoint
            .try_kv_zmq_for(1, 1)
            .expect("slot 1 fits with 19100/19102")
            .expect("slot 1 config");
        assert_eq!(
            (s1.port, s1.replay_port, s1.dp_rank),
            (19_101, Some(19_103), Some(1))
        );
    }

    #[test]
    fn stride_two_kv_zmq_ports_validate_zero_and_u16_bounds() {
        let one = [
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
            "--engine",
            "realistic",
        ];
        assert!(
            parse(&[&one[..], &["--kv-events-zmq-base-port", "0"]].concat())
                .expect_err("stride-2 base 0 must fail")
                .contains("non-zero")
        );
        let stride_err = parse(&[&one[..], &["--kv-events-zmq-base-port", "65535"]].concat())
            .expect_err("1-rank base 65535 with replay on overflows u16");
        assert!(stride_err.contains("overflows u16"), "{stride_err}");
        assert!(
            stride_err.contains("--kv-events-zmq-base-port 65535..=65536; 1 slots"),
            "{stride_err}"
        );
        let one_ok = parse(&[&one[..], &["--kv-events-zmq-base-port", "65534"]].concat())
            .expect("1-rank base 65534 with replay on fits");
        let kv = one_ok.kv_zmq_for(0, 0).expect("slot 0");
        assert_eq!((kv.port, kv.replay_port), (65534, Some(65535)));

        let one_no_replay = parse(
            &[
                &one[..],
                &[
                    "--kv-events-zmq-base-port",
                    "65535",
                    "--kv-events-replay",
                    "false",
                ],
            ]
            .concat(),
        )
        .expect("1-rank base 65535 with replay off fits");
        let kv = one_no_replay.kv_zmq_for(0, 0).expect("slot 0");
        assert_eq!((kv.port, kv.replay_port), (65535, None));

        let two = [
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "2",
            "--engine",
            "realistic",
        ];
        assert!(
            parse(&[&two[..], &["--kv-events-zmq-base-port", "65533"]].concat())
                .expect_err("2-rank base 65533 with replay on overflows u16")
                .contains("overflows u16")
        );
        let two_ok = parse(&[&two[..], &["--kv-events-zmq-base-port", "65532"]].concat())
            .expect("2-rank base 65532 with replay on fits");
        let kv = two_ok.kv_zmq_for(1, 0).expect("slot 1");
        assert_eq!((kv.port, kv.replay_port), (65534, Some(65535)));

        let two_no_replay = parse(
            &[
                &two[..],
                &[
                    "--kv-events-zmq-base-port",
                    "65533",
                    "--kv-events-replay",
                    "false",
                ],
            ]
            .concat(),
        )
        .expect("2-rank base 65533 with replay off fits");
        let kv = two_no_replay.kv_zmq_for(1, 0).expect("slot 1");
        assert_eq!((kv.port, kv.replay_port), (65535, None));
        assert!(parse(
            &[
                &two[..],
                &[
                    "--kv-events-zmq-base-port",
                    "65534",
                    "--kv-events-replay",
                    "false",
                ],
            ]
            .concat()
        )
        .expect_err("2-rank base 65534 with replay off overflows u16")
        .contains("overflows u16"));
    }

    #[test]
    fn zmq_start_index_reserves_lower_sibling_rank_slots() {
        let base = [
            "--zmq-handshake",
            "ipc:///tmp/mock-hs",
            "--zmq-start-index",
            "4",
            "--zmq-count",
            "2",
            "--engine",
            "realistic",
        ];
        for replay in ["19102", "19105"] {
            assert!(parse(
                &[
                    &base[..],
                    &[
                        "--kv-events-zmq-base-port",
                        "19100",
                        "--kv-events-zmq-replay-base-port",
                        replay,
                    ],
                ]
                .concat()
            )
            .expect_err("sibling ranks 0..4 reserve 19100..=19105")
            .contains("overlap"));
        }
        let cfg = parse(
            &[
                &base[..],
                &[
                    "--kv-events-zmq-base-port",
                    "19100",
                    "--kv-events-zmq-replay-base-port",
                    "19106",
                ],
            ]
            .concat(),
        )
        .expect("non-overlapping bases accept split DP process");
        let r4 = cfg.kv_zmq_for(4, 4).expect("rank 4");
        let r5 = cfg.kv_zmq_for(5, 5).expect("rank 5");
        assert_eq!(
            (r4.port, r4.replay_port, r4.dp_rank),
            (19104, Some(19110), Some(4))
        );
        assert_eq!(
            (r5.port, r5.replay_port, r5.dp_rank),
            (19105, Some(19111), Some(5))
        );
        let r4 = cfg.try_kv_zmq_for_zmq(4).expect("rank 4").expect("cfg");
        let r5 = cfg.try_kv_zmq_for_zmq(5).expect("rank 5").expect("cfg");
        assert_eq!(
            (r4.port, r4.replay_port, r4.dp_rank),
            (19104, Some(19110), Some(4))
        );
        assert_eq!(
            (r5.port, r5.replay_port, r5.dp_rank),
            (19105, Some(19111), Some(5))
        );
    }

    #[test]
    fn kv_zmq_rejects_disabled_prefix_cache_and_guards_in_process_literals() {
        let err = parse(&[
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
            "--engine",
            "realistic",
            "--prefix-cache",
            "false",
            "--kv-events-zmq-base-port",
            "19100",
        ])
        .expect_err("--kv-events-zmq-base-port requires --prefix-cache true");
        assert!(err.contains("--prefix-cache true"), "{err}");

        let mut literal_no_cache = Config {
            realistic: true,
            grpc_count: 1,
            kv_events_zmq_base_port: Some(19100),
            ..Config::default()
        };
        literal_no_cache.engine.prefix_cache = false;
        assert!(literal_no_cache
            .try_kv_zmq_for(0, 0)
            .expect_err("programmatic literal without prefix cache must error")
            .contains("--prefix-cache true"));
        assert!(literal_no_cache.kv_zmq_for(0, 0).is_none());

        let canned = parse(&[
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
            "--engine",
            "canned",
            "--kv-events-zmq-base-port",
            "19100",
        ])
        .expect("parses");
        assert_eq!(canned.try_kv_zmq_for(0, 0), Ok(None));
        assert!(canned.kv_zmq_for(0, 0).is_none());
    }

    #[test]
    fn contiguous_kv_zmq_ports_skip_replay_checks_when_replay_disabled() {
        let base = [
            "--zmq-handshake",
            "ipc:///tmp/mock-hs",
            "--zmq-count",
            "2",
            "--engine",
            "realistic",
            "--kv-events-replay",
            "false",
        ];
        for replay_base in ["19101", "65535"] {
            let cfg = parse(
                &[
                    &base[..],
                    &[
                        "--kv-events-zmq-base-port",
                        "19100",
                        "--kv-events-zmq-replay-base-port",
                        replay_base,
                    ],
                ]
                .concat(),
            )
            .expect("replay overlap and overflow are ignored when --kv-events-replay is false");
            let r0 = cfg.kv_zmq_for(0, 0).expect("rank 0");
            let r1 = cfg.kv_zmq_for(1, 1).expect("rank 1");
            assert_eq!(
                (r0.port, r0.replay_port, r0.dp_rank),
                (19100, None, Some(0))
            );
            assert_eq!(
                (r1.port, r1.replay_port, r1.dp_rank),
                (19101, None, Some(1))
            );
        }
        assert!(parse(
            &[
                &base[..],
                &[
                    "--kv-events-zmq-base-port",
                    "65535",
                    "--kv-events-zmq-replay-base-port",
                    "19100",
                ],
            ]
            .concat()
        )
        .expect_err("PUB u16 overflow must still fail when replay is disabled")
        .contains("overflows u16"));
    }

    #[tokio::test]
    async fn zero_kv_events_buffer_steps_advertises_one_in_handshake_config() {
        let cfg = parse(&[
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
            "--engine",
            "realistic",
            "--kv-events-zmq-base-port",
            "19100",
            "--kv-events-buffer-steps",
            "0",
        ])
        .expect("--kv-events-buffer-steps 0 parses");
        let kv = cfg.kv_zmq_for(0, 0).expect("kv config");
        let bound = crate::kv_zmq::bind_ephemeral(false)
            .await
            .expect("ephemeral bind");
        assert_eq!(
            bound
                .handshake_config(&kv, true)
                .expect("concrete loopback endpoint")
                .buffer_steps,
            1
        );
        bound.close().await;
    }

    #[test]
    fn multi_rank_grpc_kv_zmq_requires_replay_base_and_computes_contiguous_slots() {
        let grpc = [
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "2",
            "--engine",
            "realistic",
            "--grpc-dp-size",
            "3",
        ];
        assert_eq!(
            parse(&grpc)
                .expect("ranks on the realistic engine")
                .grpc_dp_size,
            3
        );
        assert!(
            parse(&[&grpc[..], &["--kv-events-zmq-base-port", "19100"]].concat())
                .expect_err("no per-rank stride-2 publisher ports")
                .contains("--grpc-dp-size above 1 requires --kv-events-zmq-replay-base-port")
        );
        assert!(parse(
            &[
                &grpc[..],
                &[
                    "--kv-events-zmq-base-port",
                    "19100",
                    "--kv-events-zmq-replay-base-port",
                    "19105",
                ],
            ]
            .concat()
        )
        .expect_err("2 workers * 3 ranks = 6 slots overlap at 19105")
        .contains("overlap"));

        let cfg = parse(
            &[
                &grpc[..],
                &[
                    "--kv-events-zmq-base-port",
                    "19100",
                    "--kv-events-zmq-replay-base-port",
                    "19106",
                ],
            ]
            .concat(),
        )
        .expect("6 contiguous slots fit at 19100/19106");
        let w1r1 = cfg
            .try_kv_zmq_for_grpc(1, 1)
            .expect("worker 1 rank 1 valid")
            .expect("worker 1 rank 1 config");
        assert_eq!(
            (w1r1.port, w1r1.replay_port, w1r1.dp_rank),
            (19104, Some(19110), Some(1))
        );
        let w1r2 = cfg
            .try_kv_zmq_for_grpc(1, 2)
            .expect("worker 1 rank 2 valid")
            .expect("worker 1 rank 2 config");
        assert_eq!(
            (w1r2.port, w1r2.replay_port, w1r2.dp_rank),
            (19105, Some(19111), Some(2))
        );
        assert!(cfg
            .try_kv_zmq_for_grpc(0, 3)
            .expect_err("dp_rank == dp_size rejected")
            .contains("out of range"));
        assert!(cfg
            .try_kv_zmq_for_grpc(0, 4)
            .expect_err("dp_rank > dp_size rejected")
            .contains("out of range"));
        assert!(cfg
            .try_kv_zmq_for_grpc(u32::MAX, 0)
            .expect_err("u32 slot overflow rejected")
            .contains("overflows u32"));

        let unconfigured_dp = Config {
            realistic: true,
            grpc_dp_size: 2,
            ..Config::default()
        };
        assert_eq!(unconfigured_dp.try_kv_zmq_for_grpc(0, 0), Ok(None));
        assert!(unconfigured_dp
            .try_kv_zmq_for_grpc(u32::MAX, 0)
            .expect_err("u32 slot overflow rejected even without base port")
            .contains("overflows u32"));

        let bad_flags = Config {
            realistic: false,
            grpc_dp_size: 2,
            kv_events_zmq_base_port: Some(19100),
            ..Config::default()
        };
        assert!(bad_flags
            .try_kv_zmq_for_grpc(0, 5)
            .expect_err("flag error takes precedence over dp_rank range and canned mode")
            .contains("--grpc-dp-size above 1 requires --kv-events-zmq-replay-base-port"));

        let single_rank = Config {
            realistic: true,
            grpc_count: 1,
            grpc_dp_size: 1,
            kv_events_zmq_base_port: Some(19100),
            ..Config::default()
        };
        assert_eq!(
            single_rank
                .try_kv_zmq_for_grpc(0, 0)
                .expect("single rank ok")
                .expect("cfg")
                .dp_rank,
            None
        );
        assert_eq!(
            single_rank
                .try_kv_zmq_for(0, 0)
                .expect("single rank flat slot 0")
                .expect("cfg")
                .dp_rank,
            None
        );
        assert_eq!(
            single_rank
                .try_kv_zmq_for(0, 1)
                .expect("explicit dp_rank>0 on grpc slot")
                .expect("cfg")
                .dp_rank,
            Some(1)
        );
        let zero_dp = Config {
            grpc_dp_size: 0,
            ..single_rank
        };
        assert_eq!(
            zero_dp
                .try_kv_zmq_for_grpc(0, 0)
                .expect("dp_size 0 clamped to 1")
                .expect("cfg")
                .dp_rank,
            None
        );
        assert!(zero_dp
            .try_kv_zmq_for_grpc(0, 1)
            .expect_err("rank 1 out of range for clamped dp 1")
            .contains("out of range"));

        let zmq_only_dp = parse(&[
            "--zmq-handshake",
            "ipc:///tmp/mock-hs",
            "--zmq-count",
            "2",
            "--grpc-dp-size",
            "2",
            "--engine",
            "realistic",
            "--kv-events-zmq-base-port",
            "19100",
            "--kv-events-zmq-replay-base-port",
            "19102",
        ])
        .expect("zmq-only fleet with grpc_dp_size=2 reserves 0 gRPC slots");
        assert_eq!(zmq_only_dp.grpc_kv_zmq_slots(), 0);

        let mixed = parse(&[
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
            "--grpc-dp-size",
            "2",
            "--zmq-handshake",
            "ipc:///tmp/mock-hs",
            "--zmq-count",
            "2",
            "--engine",
            "realistic",
            "--kv-events-zmq-base-port",
            "19100",
            "--kv-events-zmq-replay-base-port",
            "19104",
        ])
        .expect("mixed 1*2 gRPC + 2 ZMQ = 4 slots");
        assert_eq!(mixed.grpc_kv_zmq_slots(), 2);
        let g0 = mixed
            .try_kv_zmq_for_grpc(0, 0)
            .expect("g0")
            .expect("g0 cfg");
        let g1 = mixed
            .try_kv_zmq_for_grpc(0, 1)
            .expect("g1")
            .expect("g1 cfg");
        let z0 = mixed.try_kv_zmq_for(2, 0).expect("z0").expect("z0 cfg");
        let z1 = mixed.try_kv_zmq_for(3, 1).expect("z1").expect("z1 cfg");
        assert_eq!(
            (g0.port, g0.replay_port, g0.dp_rank),
            (19100, Some(19104), Some(0))
        );
        assert_eq!(
            (g1.port, g1.replay_port, g1.dp_rank),
            (19101, Some(19105), Some(1))
        );
        assert_eq!(
            (z0.port, z0.replay_port, z0.dp_rank),
            (19102, Some(19106), Some(0))
        );
        assert_eq!(
            (z1.port, z1.replay_port, z1.dp_rank),
            (19103, Some(19107), Some(1))
        );

        let mixed_one_zmq = Config {
            zmq_count: 1,
            ..mixed
        };
        assert_eq!(
            mixed_one_zmq
                .try_kv_zmq_for(0, 0)
                .expect("grpc slot 0")
                .expect("cfg")
                .dp_rank,
            Some(0)
        );
        assert_eq!(
            mixed_one_zmq
                .try_kv_zmq_for(1, 1)
                .expect("grpc slot 1")
                .expect("cfg")
                .dp_rank,
            Some(1)
        );
        assert_eq!(
            mixed_one_zmq
                .try_kv_zmq_for(2, 0)
                .expect("lone zmq slot 2")
                .expect("cfg")
                .dp_rank,
            None
        );
        assert_eq!(
            mixed_one_zmq
                .try_kv_zmq_for(3, 1)
                .expect("zmq slot 3 rank 1")
                .expect("cfg")
                .dp_rank,
            Some(1)
        );

        let mz0 = mixed_one_zmq
            .try_kv_zmq_for_zmq(0)
            .expect("mixed_one_zmq rank 0")
            .expect("cfg");
        let mz1 = mixed_one_zmq
            .try_kv_zmq_for_zmq(1)
            .expect("mixed_one_zmq rank 1")
            .expect("cfg");
        assert_eq!(
            (mz0.port, mz0.replay_port, mz0.dp_rank),
            (19102, Some(19106), None)
        );
        assert_eq!(
            (mz1.port, mz1.replay_port, mz1.dp_rank),
            (19103, Some(19107), Some(1))
        );
        assert!(mixed_one_zmq
            .try_kv_zmq_for_zmq(u32::MAX)
            .expect_err("mixed u32 slot overflow rejected")
            .contains("overflows u32"));

        let mixed_two_zmq = Config {
            zmq_count: 2,
            ..mixed_one_zmq.clone()
        };
        assert_eq!(mixed_two_zmq.try_kv_zmq_for_zmq(0), Ok(Some(z0)));
        assert_eq!(mixed_two_zmq.try_kv_zmq_for_zmq(1), Ok(Some(z1)));

        let zonly0 = zmq_only_dp
            .try_kv_zmq_for_zmq(0)
            .expect("zmq-only dp rank 0")
            .expect("cfg");
        let zonly1 = zmq_only_dp
            .try_kv_zmq_for_zmq(1)
            .expect("zmq-only dp rank 1")
            .expect("cfg");
        assert_eq!(
            (zonly0.port, zonly0.replay_port, zonly0.dp_rank),
            (19100, Some(19102), Some(0))
        );
        assert_eq!(
            (zonly1.port, zonly1.replay_port, zonly1.dp_rank),
            (19101, Some(19103), Some(1))
        );

        let zmq_only_one_dp = Config {
            zmq_count: 1,
            ..zmq_only_dp
        };
        assert_eq!(
            zmq_only_one_dp
                .try_kv_zmq_for(0, 0)
                .expect("lone zmq with grpc_dp_size=2")
                .expect("cfg")
                .dp_rank,
            None
        );
        assert_eq!(
            zmq_only_one_dp
                .try_kv_zmq_for_zmq(0)
                .expect("lone zmq rank 0")
                .expect("cfg")
                .dp_rank,
            None
        );
        assert_eq!(
            zmq_only_one_dp
                .try_kv_zmq_for_zmq(1)
                .expect("lone zmq rank 1")
                .expect("cfg")
                .dp_rank,
            Some(1)
        );

        let canned_mixed = Config {
            realistic: false,
            ..mixed_two_zmq
        };
        assert_eq!(canned_mixed.try_kv_zmq_for_zmq(0), Ok(None));

        let unconfigured_mixed = Config {
            grpc_count: 1,
            ..unconfigured_dp
        };
        assert_eq!(unconfigured_mixed.try_kv_zmq_for_zmq(0), Ok(None));
        assert!(unconfigured_mixed
            .try_kv_zmq_for_zmq(u32::MAX)
            .expect_err("u32 slot overflow rejected even without base port")
            .contains("overflows u32"));

        let bad_flags_mixed = Config {
            grpc_count: 1,
            ..bad_flags
        };
        assert!(bad_flags_mixed
            .try_kv_zmq_for_zmq(u32::MAX)
            .expect_err("flag error takes precedence over slot overflow")
            .contains("--grpc-dp-size above 1 requires --kv-events-zmq-replay-base-port"));

        let zmq_u16_overflow = Config {
            realistic: true,
            zmq_count: 1,
            kv_events_zmq_base_port: Some(19_100),
            kv_events_zmq_replay_base_port: Some(u16::MAX),
            ..Config::default()
        };
        assert!(zmq_u16_overflow
            .try_kv_zmq_for_zmq(1)
            .expect_err("u16 port overflow rejected")
            .contains("overflows u16"));
    }

    #[test]
    fn drain_timeout_flag_is_seconds_and_must_be_a_duration() {
        let grpc = ["--grpc-base-port", "19000", "--grpc-count", "1"];
        let cfg = parse(&grpc).expect("gRPC flags parse");
        assert_eq!(
            cfg.drain_timeout,
            Duration::from_secs(5),
            "the default drain"
        );

        let cfg = parse(&[&grpc[..], &["--drain-timeout-secs", "0.5"]].concat())
            .expect("fractional seconds parse");
        assert_eq!(cfg.drain_timeout, Duration::from_millis(500));
        assert!(
            parse(&[&grpc[..], &["--drain-timeout-secs", "-1"]].concat()).is_err(),
            "a negative drain is refused"
        );
        assert!(parse(&[&grpc[..], &["--drain-timeout-secs", "soon"]].concat()).is_err());
    }

    #[test]
    fn output_prefix_ids_are_a_comma_separated_list() {
        let grpc = ["--grpc-base-port", "19000", "--grpc-count", "1"];
        let cfg = parse(&grpc).expect("gRPC flags parse");
        assert!(cfg.engine.output_prefix.is_empty(), "none by default");
        let mut flags = grpc.to_vec();
        flags.extend(["--output-prefix-ids", "200005, 17196,200008"]);
        let cfg = parse(&flags).expect("a list of ids parses");
        assert_eq!(cfg.engine.output_prefix, vec![200_005, 17_196, 200_008]);
        let mut flags = grpc.to_vec();
        flags.extend(["--output-prefix-ids", "200005,x"]);
        assert!(
            parse(&flags).is_err(),
            "a value that is not an id is refused"
        );
    }

    #[test]
    fn server_arg_flags_state_server_arguments() {
        let grpc = ["--grpc-base-port", "19000", "--grpc-count", "1"];
        let stated = ["--server-arg", "a=1", "--server-arg", r#"b=["x=y"]"#];
        let cfg = parse(&[&grpc[..], &stated].concat()).expect("--server-arg parses");
        let args: Vec<(&str, &str)> = cfg
            .server_args
            .iter()
            .map(|(key, text)| (key.as_str(), text.as_str()))
            .collect();
        assert_eq!(args, [("a", "1"), ("b", r#"["x=y"]"#)]);

        let bare = parse(&[&grpc[..], &["--server-arg", "a"]].concat()).expect_err("no value");
        assert!(
            bare.contains("--server-arg must be <key>=<value>"),
            "{bare}"
        );
    }

    #[test]
    fn capture_flag_sets_the_capture_path() {
        let grpc = ["--grpc-base-port", "19000", "--grpc-count", "1"];
        let cfg = parse(&grpc).expect("gRPC flags parse");
        assert_eq!(cfg.replay.capture, None, "capture is off by default");

        let cfg = parse(&[&grpc[..], &["--capture", "/tmp/generate.jsonl"]].concat())
            .expect("--capture parses");
        assert_eq!(
            cfg.replay.capture,
            Some(PathBuf::from("/tmp/generate.jsonl"))
        );
    }

    #[test]
    fn script_flag_sets_the_script_path() {
        let grpc = ["--grpc-base-port", "19000", "--grpc-count", "1"];
        let cfg = parse(&grpc).expect("gRPC flags parse");
        assert_eq!(cfg.replay.script, None, "no script by default");

        let cfg = parse(&[&grpc[..], &["--script", "/tmp/answers.jsonl"]].concat())
            .expect("--script parses");
        assert_eq!(cfg.replay.script, Some(PathBuf::from("/tmp/answers.jsonl")));
    }

    #[test]
    fn record_flags_come_as_a_pair() {
        let grpc = ["--grpc-base-port", "19000", "--grpc-count", "1"];
        let upstream = ["--record-upstream", "grpc://127.0.0.1:50051"];
        let file = ["--record", "/tmp/session.jsonl"];
        let cfg = parse(&[&grpc[..], &upstream, &file].concat()).expect("the pair parses");
        assert_eq!(
            cfg.replay.record_upstream.as_deref(),
            Some("grpc://127.0.0.1:50051")
        );
        assert_eq!(cfg.replay.record, Some(PathBuf::from("/tmp/session.jsonl")));

        for alone in [&upstream, &file] {
            let refused = parse(&[&grpc[..], alone].concat()).expect_err("one without the other");
            assert!(refused.contains("come as a pair"), "{refused}");
        }

        let http = ["--http-base-port", "9000", "--http-count", "1"];
        let refused = parse(&[&http[..], &upstream, &file].concat()).expect_err("no gRPC worker");
        assert!(refused.contains("needs --grpc-count"), "{refused}");
        let capture = ["--capture", "/tmp/generate.jsonl"];
        let refused = parse(&[&grpc[..], &upstream, &file, &capture].concat())
            .expect_err("a capture file beside the recorder");
        assert!(refused.contains("do not go together"), "{refused}");
    }

    #[test]
    fn the_encode_role_is_the_three_grpc_wires() {
        let grpc = ["--grpc-base-port", "19000", "--grpc-count", "2"];
        for wire in ["vllm", "tokenspeed", "sglang"] {
            let encode =
                parse(&[&grpc[..], &["--grpc-wire", wire, "--worker-type", "encode"]].concat())
                    .expect("encode workers on a wire with an encoder");
            assert_eq!(encode.role, Some(Role::Encode));
            assert_eq!(encode.bootstrap_port_for(0), None, "no port given");
        }
        let hosting = parse(
            &[
                &grpc[..],
                &[
                    "--grpc-wire",
                    "tokenspeed",
                    "--worker-type",
                    "encode",
                    "--bootstrap-base-port",
                    "8998",
                ],
            ]
            .concat(),
        )
        .expect("an encode worker hosts the rendezvous when told to");
        assert_eq!(
            (hosting.bootstrap_port_for(0), hosting.bootstrap_port_for(1)),
            (Some(8998), Some(8999))
        );
        let default_wire = parse(&[&grpc[..], &["--worker-type", "encode"]].concat())
            .expect("the default wire is tokenspeed, which has an encoder");
        assert_eq!(default_wire.grpc_wire, SchedulerWire::TokenSpeed);
    }

    #[test]
    fn encode_ms_per_item_needs_the_encode_role_or_a_waiting_prefill() {
        let grpc = ["--grpc-base-port", "19000", "--grpc-count", "1"];
        let encode = ["--worker-type", "encode"];
        let prefill = ["--worker-type", "prefill"];
        let priced = ["--encode-ms-per-item", "25"];
        let cfg = parse(&[&grpc[..], &encode, &priced].concat()).expect("an encode worker");
        assert_eq!(cfg.encode_ms_per_item, 25);
        let cfg = parse(&[&grpc[..], &encode].concat()).expect("an encode worker");
        assert_eq!(cfg.encode_ms_per_item, 0, "no cost by default");
        for wire in ["tokenspeed", "sglang"] {
            let cfg = parse(&[&grpc[..], &prefill, &["--grpc-wire", wire], &priced].concat())
                .expect("a prefill worker that waits for its encode");
            assert_eq!(cfg.encode_ms_per_item, 25, "{wire}");
        }
        let regular: &[&str] = &[];
        for role in [
            &[&prefill[..], &["--grpc-wire", "vllm"]].concat()[..],
            regular,
        ] {
            let err = parse(&[&grpc[..], role, &priced].concat())
                .expect_err("no encode role and no wait, no media to price");
            assert!(err.contains("needs --worker-type encode"), "{err}");
        }
        let http = ["--http-base-port", "18000", "--http-count", "1"];
        let zmq = [
            "--zmq-count",
            "1",
            "--zmq-handshake",
            "ipc://unused",
            "--bootstrap-base-port",
            "8998",
        ];
        for workers in [&http[..], &zmq[..], &[&grpc[..], &zmq].concat()[..]] {
            let err = parse(&[workers, &prefill, &["--grpc-wire", "tokenspeed"], &priced].concat())
                .expect_err("a prefill answer that does not wait");
            assert!(err.contains("needs --worker-type encode"), "{err}");
        }
    }

    #[test]
    fn prefill_engine_is_a_realistic_grpc_or_zmq_prefill_flag() {
        let grpc: &[&str] = &["--grpc-base-port", "19000", "--grpc-count", "1"];
        let http: &[&str] = &["--http-base-port", "18000", "--http-count", "1"];
        let zmq: &[&str] = &["--zmq-count", "1", "--zmq-handshake", "ipc://unused"];
        let bootstrap: &[&str] = &["--bootstrap-base-port", "8998"];
        let realistic: &[&str] = &["--engine", "realistic"];
        let prefill: &[&str] = &["--worker-type", "prefill"];
        let decode: &[&str] = &["--worker-type", "decode"];
        let on: &[&str] = &["--prefill-engine", "true"];
        let refused = |flags: &[&[&str]], why: &str| {
            let error = parse(&flags.concat()).expect_err(why);
            assert!(
                error.contains("--prefill-engine true needs"),
                "{why}: {error}"
            );
        };
        refused(&[grpc, prefill, on], "the canned engine on gRPC");
        refused(&[grpc, realistic, on], "no worker type on gRPC");
        refused(&[grpc, realistic, decode, on], "a gRPC decode worker");
        refused(
            &[http, realistic, prefill, on],
            "HTTP workers alone in the prefill role",
        );
        refused(&[zmq, bootstrap, prefill, on], "the canned engine on ZMQ");
        refused(&[zmq, realistic, on], "no worker type on ZMQ");
        refused(&[zmq, realistic, decode, on], "a ZMQ decode rank");
        let off = parse(&[grpc, &["--prefill-engine", "false"]].concat())
            .expect("false on a regular worker");
        assert!(!off.prefill_engine);
        let start = [grpc, realistic, prefill, on].concat();
        assert!(
            parse(&start)
                .expect("a realistic gRPC prefill worker")
                .prefill_engine
        );
        let zmq_start = [zmq, bootstrap, realistic, prefill, on].concat();
        assert!(
            parse(&zmq_start)
                .expect("a realistic ZMQ prefill rank")
                .prefill_engine
        );
        assert!(
            parse(&[grpc, zmq, bootstrap, realistic, prefill, on].concat())
                .expect("realistic gRPC and ZMQ prefill workers together")
                .prefill_engine
        );

        let scale: &[&str] = &["--worker-pass-time-scale", "grpc:19000=2"];
        let pool: &[&str] = &["--worker-kv-tokens", "grpc:19000=4096"];
        let tier: &[&str] = &["--global-l3-blocks", "64"];
        let cfg = parse(&[&start[..], scale, pool, tier].concat())
            .expect("the overrides and the tier beside --prefill-engine true");
        assert_eq!(cfg.worker_pass_time_scale.get("grpc:19000"), Some(&2.0));
        assert_eq!(cfg.worker_kv_tokens.get("grpc:19000"), Some(&4096));
        assert_eq!(cfg.engine.global_l3_blocks, 64);
        let without = [grpc, realistic, prefill].concat();
        for flag in [scale, pool, tier] {
            let error = parse(&[&without[..], flag].concat())
                .expect_err("a prefill worker without its engine runs no passes");
            assert!(error.contains("workers answer without running"), "{error}");
        }
        let zmq_scale: &[&str] = &["--worker-pass-time-scale", "zmq:0=2"];
        let zmq_pool: &[&str] = &["--worker-kv-tokens", "zmq:0=4096"];
        let zmq_cfg = parse(&[&zmq_start[..], zmq_scale, zmq_pool, tier].concat())
            .expect("ZMQ overrides and the tier beside --prefill-engine true");
        assert_eq!(zmq_cfg.worker_pass_time_scale.get("zmq:0"), Some(&2.0));
        assert_eq!(zmq_cfg.worker_kv_tokens.get("zmq:0"), Some(&4096));
        assert_eq!(zmq_cfg.engine.global_l3_blocks, 64);
        let zmq_without = [zmq, bootstrap, realistic, prefill].concat();
        for flag in [zmq_scale, zmq_pool, tier] {
            let error = parse(&[&zmq_without[..], flag].concat())
                .expect_err("a ZMQ prefill rank without its engine runs no passes");
            assert!(error.contains("workers answer without running"), "{error}");
        }
        let error = parse(
            &[
                &start[..],
                http,
                &["--worker-pass-time-scale", "http:18000=2"],
            ]
            .concat(),
        )
        .expect_err("an HTTP prefill worker answers without its engine");
        assert!(error.contains("workers answer without running"), "{error}");
    }

    #[test]
    fn the_prefill_and_decode_roles_are_the_http_side_or_the_grpc_and_zmq_side() {
        let grpc = ["--grpc-base-port", "19000", "--grpc-count", "2"];
        let cfg = parse(&grpc).expect("gRPC flags parse");
        assert_eq!((cfg.role, cfg.bootstrap_base_port), (None, None));
        assert_eq!(cfg.bootstrap_port_for(0), None, "a regular worker");

        let prefill = parse(
            &[
                &grpc[..],
                &["--worker-type", "prefill", "--bootstrap-base-port", "8998"],
            ]
            .concat(),
        )
        .expect("prefill workers with bootstrap ports");
        assert_eq!(prefill.role, Some(Role::Prefill));
        assert_eq!(
            (prefill.bootstrap_port_for(0), prefill.bootstrap_port_for(1)),
            (Some(8998), Some(8999)),
            "worker i binds base + i"
        );
        let unbound = parse(&[&grpc[..], &["--worker-type", "prefill"]].concat())
            .expect("a prefill worker without a bootstrap port");
        assert_eq!(unbound.bootstrap_port_for(0), None);

        let decode =
            parse(&[&grpc[..], &["--worker-type", "decode"]].concat()).expect("decode workers");
        assert_eq!(decode.role, Some(Role::Decode));
        assert_eq!(decode.bootstrap_port_for(0), None, "a decode binds no port");

        assert!(parse(&[&grpc[..], &["--worker-type", "embed"]].concat())
            .expect_err("no such role")
            .contains("--worker-type must be prefill|decode|encode"));

        assert_eq!(Config::default().kv_connector, KvConnector::Mooncake);
        for (raw, want) in [
            ("mooncake", KvConnector::Mooncake),
            ("MooncakeConnector", KvConnector::Mooncake),
            ("nixl", KvConnector::Nixl),
            ("NixlConnector", KvConnector::Nixl),
            ("moriio", KvConnector::MoriIo),
            ("MoRIIOConnector", KvConnector::MoriIo),
        ] {
            let parsed = parse(&[
                "--http-count",
                "1",
                "--worker-type",
                "prefill",
                "--kv-connector",
                raw,
            ])
            .expect(raw);
            assert_eq!(parsed.kv_connector, want, "{raw}");
        }
        assert!(parse(&[
            "--http-count",
            "1",
            "--worker-type",
            "prefill",
            "--kv-connector",
            "other",
        ])
        .expect_err("unknown connector")
        .contains("--kv-connector must be mooncake|nixl|moriio"));
        assert!(parse(&["--http-count", "1", "--kv-connector", "nixl"])
            .expect_err("connector without role")
            .contains("needs --worker-type prefill or decode"));
        assert!(parse(&[
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
            "--worker-type",
            "encode",
            "--kv-connector",
            "nixl",
        ])
        .expect_err("connector on encode role")
        .contains("needs --worker-type prefill or decode"));
        let mut cfg = parse(&[
            "--http-count",
            "1",
            "--worker-type",
            "prefill",
            "--kv-connector",
            "nixl",
            "--server-arg",
            "kv_connector=MoRIIOConnector",
        ])
        .expect("connector with server-arg");
        let mut patch = BTreeMap::new();
        assert_eq!(
            cfg.effective_kv_connector(&patch),
            Some(KvConnector::MoriIo)
        );
        patch.insert("kv_connector".to_string(), serde_json::json!("mooncake"));
        assert_eq!(
            cfg.effective_kv_connector(&patch),
            Some(KvConnector::Mooncake)
        );
        patch.insert(
            "kv_connector".to_string(),
            serde_json::json!("LMCacheConnectorV1"),
        );
        assert_eq!(cfg.effective_kv_connector(&patch), None);
        patch.clear();
        cfg.server_args
            .insert("kv_connector".to_string(), "LMCacheConnectorV1".to_string());
        assert_eq!(cfg.effective_kv_connector(&patch), None);
        cfg.server_args.clear();
        assert_eq!(cfg.effective_kv_connector(&patch), Some(KvConnector::Nixl));

        for key in ["moriio_handshake_port", "moriio_notify_port"] {
            for valid in ["7301", " 7301 "] {
                let arg = format!("{key}={valid}");
                assert!(
                    parse(&["--http-count", "1", "--server-arg", &arg]).is_ok(),
                    "{arg}"
                );
            }
            for invalid in ["0", "70000", "", "abc"] {
                let arg = format!("{key}={invalid}");
                let err = parse(&["--http-count", "1", "--server-arg", &arg]).expect_err(&arg);
                assert!(
                    err.contains(&format!(
                        "--server-arg {key} must be a port in 1-65535, got {invalid}"
                    )),
                    "{arg}: {err}"
                );
            }
        }
        let http = ["--http-base-port", "18000", "--http-count", "2"];
        let http_prefill = parse(
            &[
                &http[..],
                &["--worker-type", "prefill", "--bootstrap-base-port", "8998"],
            ]
            .concat(),
        )
        .expect("HTTP prefill workers with bootstrap ports");
        assert_eq!(http_prefill.role, Some(Role::Prefill));
        assert_eq!(
            (
                http_prefill.bootstrap_port_for(0),
                http_prefill.bootstrap_port_for(1)
            ),
            (Some(8998), Some(8999)),
            "HTTP worker i binds base + i as a gRPC worker does"
        );
        assert_eq!(
            parse(&[&http[..], &["--worker-type", "decode"]].concat())
                .expect("HTTP decode workers")
                .role,
            Some(Role::Decode)
        );
        assert!(parse(&[&http[..], &["--worker-type", "encode"]].concat())
            .expect_err("the HTTP workers have no encode role")
            .contains("HTTP workers have no encode role"));
        assert!(
            parse(&[&grpc[..], &["--http-count", "1", "--worker-type", "decode"]].concat())
                .expect_err("the HTTP workers alone or the gRPC workers and ZMQ ranks together take the role")
                .contains("not both")
        );
        let zmq = [
            "--zmq-handshake",
            "ipc:///tmp/mock-handshake",
            "--zmq-count",
            "1",
        ];
        let zmq_prefill = parse(
            &[
                &zmq[..],
                &["--worker-type", "prefill", "--bootstrap-base-port", "8998"],
            ]
            .concat(),
        )
        .expect("ZMQ prefill ranks");
        assert_eq!(zmq_prefill.role, Some(Role::Prefill));
        assert_eq!(
            zmq_prefill.bootstrap_port_for(zmq_prefill.grpc_count),
            Some(8998),
            "the first rank's port, numbered after the gRPC workers"
        );
        assert!(parse(&[&zmq[..], &["--worker-type", "prefill"]].concat())
            .expect_err("a ZMQ prefill rank needs its bootstrap port")
            .contains("needs --bootstrap-base-port"));
        let both = parse(
            &[
                &grpc[..],
                &zmq[..],
                &["--worker-type", "prefill", "--bootstrap-base-port", "8998"],
            ]
            .concat(),
        )
        .expect("gRPC workers and ZMQ ranks take the role together");
        assert_eq!(
            (
                both.bootstrap_port_for(0),
                both.bootstrap_port_for(both.grpc_count)
            ),
            (Some(8998), Some(9000)),
            "the gRPC workers take base + i, the first rank the port after them"
        );
        assert!(parse(&[&zmq[..], &["--worker-type", "encode"]].concat())
            .expect_err("the ZMQ ranks have no encode role")
            .contains("not encode"));
        assert!(
            parse(&[&zmq[..], &["--http-count", "1", "--worker-type", "decode"]].concat())
                .expect_err("the HTTP workers alone or the gRPC workers and ZMQ ranks together take the role")
                .contains("not both")
        );
        assert!(parse(
            &[
                &grpc[..],
                &["--worker-type", "decode", "--bootstrap-base-port", "8998"],
            ]
            .concat()
        )
        .expect_err("a decode binds no bootstrap port")
        .contains("needs --worker-type prefill or encode"));
        assert!(
            parse(&[&grpc[..], &["--bootstrap-base-port", "8998"]].concat()).is_err(),
            "a regular worker binds no bootstrap port"
        );
    }

    #[test]
    fn grpc_message_limit_is_off_by_default_and_settable() {
        let grpc = ["--grpc-base-port", "19000", "--grpc-count", "1"];
        let cfg = parse(&grpc).expect("gRPC flags parse");
        assert_eq!(
            cfg.grpc_max_message_bytes,
            usize::MAX,
            "no limit by default"
        );

        let cfg = parse(&[&grpc[..], &["--grpc-max-message-bytes", "4194304"]].concat())
            .expect("--grpc-max-message-bytes parses");
        assert_eq!(cfg.grpc_max_message_bytes, 4_194_304);
    }

    #[test]
    fn zmq_step_ms_default_zero_and_takes_milliseconds() {
        let zmq = [
            "--zmq-handshake",
            "ipc:///tmp/mock-handshake",
            "--zmq-count",
            "1",
        ];
        assert_eq!(parse(&zmq).expect("defaults").zmq_step_ms, 0);
        let stepping = parse(&[&zmq[..], &["--zmq-step-ms", "5"]].concat()).expect("a period");
        assert_eq!(stepping.zmq_step_ms, 5);
        let refused = parse(&[&zmq[..], &["--zmq-step-ms", "soon"]].concat())
            .expect_err("not a number of milliseconds");
        assert!(refused.contains("--zmq-step-ms"), "{refused}");
    }

    #[test]
    fn zmq_lockstep_needs_two_ranks_and_a_step_period() {
        let two = [
            "--zmq-handshake",
            "ipc:///tmp/mock-handshake",
            "--zmq-count",
            "2",
        ];
        assert!(!parse(&two).expect("independent ranks").zmq_lockstep);
        let group = parse(
            &[
                &two[..],
                &[
                    "--zmq-lockstep",
                    "--zmq-step-ms",
                    "5",
                    "--zmq-add-delay-ms",
                    "20",
                ],
            ]
            .concat(),
        )
        .expect("a group");
        assert!(group.zmq_lockstep);
        assert_eq!(group.zmq_add_delay_ms, 20);
        let one_rank = parse(
            &[
                "--zmq-handshake",
                "ipc:///tmp/mock-handshake",
                "--zmq-count",
                "1",
                "--zmq-lockstep",
                "--zmq-step-ms",
                "5",
            ][..],
        )
        .expect_err("one rank is no group");
        assert!(one_rank.contains("--zmq-count"), "{one_rank}");
        let no_period =
            parse(&[&two[..], &["--zmq-lockstep"]].concat()).expect_err("no step period");
        assert!(no_period.contains("--zmq-step-ms"), "{no_period}");
    }

    #[test]
    fn zmq_disable_log_stats_defaults_off_accepts_vllm_and_refuses_other_wires_and_no_zmq() {
        let base = ["--zmq-handshake", "ipc://unused", "--zmq-count", "1"];
        assert!(!parse(&base).expect("default off").zmq_disable_log_stats);
        assert!(
            parse(&[&base[..], &["--zmq-disable-log-stats", "true"]].concat())
                .expect("canned vllm accepts true")
                .zmq_disable_log_stats
        );
        assert!(
            parse(
                &[
                    &base[..],
                    &["--engine", "realistic", "--zmq-disable-log-stats", "true"],
                ]
                .concat()
            )
            .expect("realistic vllm accepts true")
            .zmq_disable_log_stats
        );
        assert!(
            !parse(&[&base[..], &["--zmq-disable-log-stats", "false"]].concat())
                .expect("explicit false")
                .zmq_disable_log_stats
        );
        let bad = parse(&[&base[..], &["--zmq-disable-log-stats", "maybe"]].concat())
            .expect_err("invalid bool refused");
        assert!(bad.contains("--zmq-disable-log-stats"), "{bad}");

        let want_ts = "--zmq-disable-log-stats is not served on --zmq-wire tokenspeed: TokenSpeed has no vLLM log_stats";
        let want_sg = "--zmq-disable-log-stats is not served on --zmq-wire sglang: SGLang has no vLLM log_stats";
        let want_no_zmq =
            "--zmq-disable-log-stats needs --zmq-count of 1 or more: it applies to vLLM ZMQ ranks";

        for (wire, want) in [("tokenspeed", want_ts), ("sglang", want_sg)] {
            let err = parse(
                &[
                    &base[..],
                    &["--zmq-wire", wire, "--zmq-disable-log-stats", "true"],
                ]
                .concat(),
            )
            .expect_err(&format!("must refuse on {wire}"));
            assert_eq!(err, want, "{wire}");
        }
        let ts_real = parse(
            &[
                &base[..],
                &[
                    "--zmq-wire",
                    "tokenspeed",
                    "--engine",
                    "realistic",
                    "--zmq-disable-log-stats",
                    "true",
                ],
            ]
            .concat(),
        )
        .expect_err("must refuse realistic tokenspeed");
        assert_eq!(ts_real, want_ts);

        for no_zmq in [
            &["--http-count", "1", "--zmq-disable-log-stats", "true"][..],
            &[
                "--grpc-count",
                "1",
                "--grpc-base-port",
                "50000",
                "--zmq-disable-log-stats",
                "true",
            ][..],
        ] {
            let err = parse(no_zmq).expect_err("must refuse without ZMQ ranks");
            assert_eq!(err, want_no_zmq, "{no_zmq:?}");
        }
    }

    #[test]
    fn zmq_wire_defaults_to_vllm_and_refuses_unserved_tokenspeed_settings() {
        let base = ["--zmq-handshake", "ipc://unused", "--zmq-count", "1"];
        assert_eq!(parse(&base).expect("default wire").zmq_wire, ZmqWire::Vllm);
        assert_eq!(
            parse(&[&base[..], &["--zmq-wire", "vllm"]].concat())
                .expect("explicit vllm")
                .zmq_wire,
            ZmqWire::Vllm
        );
        let ts = [&base[..], &["--zmq-wire", "tokenspeed"]].concat();
        assert_eq!(
            parse(&ts).expect("canned tokenspeed").zmq_wire,
            ZmqWire::TokenSpeed
        );
        let ts_real =
            parse(&[&ts[..], &["--engine", "realistic"]].concat()).expect("realistic tokenspeed");
        assert_eq!(ts_real.zmq_wire, ZmqWire::TokenSpeed);
        assert!(ts_real.realistic);
        let unknown = parse(&[&base[..], &["--zmq-wire", "trtllm"]].concat())
            .expect_err("unknown wire is refused");
        assert!(unknown.contains("--zmq-wire"), "{unknown}");

        let refused_cases: &[(&[&str], &str)] = &[
            (&["--zmq-lockstep"], "no lockstep waves"),
            (&["--zmq-step-ms", "5"], "--zmq-step-ms"),
            (&["--zmq-add-delay-ms", "10"], "--zmq-add-delay-ms"),
            (
                &["--worker-type", "prefill", "--bootstrap-base-port", "9000"],
                "--worker-type prefill",
            ),
            (&["--worker-type", "decode"], "--worker-type decode"),
            (&["--worker-type", "encode"], "--worker-type encode"),
            (&["--script", "answers.jsonl"], "--script"),
            (
                &["--kv-events-zmq-base-port", "5557"],
                "--kv-events-zmq-base-port",
            ),
        ];
        let ts_realistic = [&ts[..], &["--engine", "realistic"]].concat();
        for mode in [&ts[..], &ts_realistic[..]] {
            for (extra, needle) in refused_cases {
                let args = [mode, extra].concat();
                let err = parse(&args).expect_err(&format!("must refuse {extra:?}"));
                assert!(
                    err.contains(needle) && err.contains("--zmq-wire tokenspeed"),
                    "expected {needle:?} and --zmq-wire tokenspeed in {err:?}"
                );
            }
        }
        let realistic_overhead =
            parse(&[&ts_realistic[..], &["--request-overhead-ms", "5"]].concat())
                .expect("realistic tokenspeed accepts --request-overhead-ms");
        assert!(realistic_overhead.realistic);
        assert_eq!(realistic_overhead.engine.request_overhead_ms, 5.0);
        for bad_overhead in ["NaN", "inf", "-1"] {
            let overhead_err =
                parse(&[&ts_realistic[..], &["--request-overhead-ms", bad_overhead]].concat())
                    .expect_err(&format!(
                        "must refuse invalid --request-overhead-ms {bad_overhead}"
                    ));
            assert!(
                overhead_err.contains("--request-overhead-ms"),
                "{overhead_err}"
            );
        }
        let canned_overhead = parse(&[&ts[..], &["--request-overhead-ms", "5"]].concat())
            .expect("canned tokenspeed still accepts --request-overhead-ms");
        assert!(!canned_overhead.realistic);
        assert_eq!(canned_overhead.engine.request_overhead_ms, 5.0);
        let dir = tempfile::tempdir().expect("tempdir for timing file");
        let fit = dir.path().join("overhead.json");
        std::fs::write(
            &fit,
            r#"{"prefill": [16.5, 0.015, 4e-7], "decode": [5.7, 54.0, -25.7], "request_overhead_ms": 5.0}"#,
        )
        .expect("write timing file");
        let timing = format!("fit:{}", fit.display());
        let from_fit = parse(&[&ts_realistic[..], &["--timing", &timing]].concat())
            .expect("realistic tokenspeed accepts timing file request_overhead_ms > 0");
        assert_eq!(from_fit.engine.request_overhead_ms, 5.0);
        let overridden = parse(
            &[
                &ts_realistic[..],
                &["--timing", &timing, "--request-overhead-ms", "0"],
            ]
            .concat(),
        )
        .expect("explicit --request-overhead-ms 0 overrides timing file");
        assert_eq!(overridden.engine.request_overhead_ms, 0.0);
    }

    #[test]
    fn zmq_wire_sglang_accepts_canned_and_refuses_unserved_settings() {
        let base = [
            "--zmq-handshake",
            "ipc://unused",
            "--zmq-count",
            "1",
            "--zmq-wire",
            "sglang",
        ];
        assert_eq!(
            parse(&base).expect("canned sglang").zmq_wire,
            ZmqWire::Sglang
        );
        let refused_cases: &[(&[&str], &str)] = &[
            (&["--zmq-lockstep"], "no lockstep waves"),
            (&["--engine", "realistic"], "--engine realistic"),
            (&["--zmq-step-ms", "5"], "--zmq-step-ms"),
            (&["--zmq-add-delay-ms", "10"], "--zmq-add-delay-ms"),
            (
                &["--worker-type", "prefill", "--bootstrap-base-port", "9000"],
                "--worker-type prefill",
            ),
            (&["--worker-type", "decode"], "--worker-type decode"),
            (&["--worker-type", "encode"], "--worker-type encode"),
            (&["--script", "answers.jsonl"], "--script"),
            (
                &["--kv-events-zmq-base-port", "5557"],
                "--kv-events-zmq-base-port",
            ),
        ];
        for (extra, needle) in refused_cases {
            let args = [&base[..], extra].concat();
            let err = parse(&args).expect_err(&format!("must refuse {extra:?}"));
            assert!(
                err.contains(needle) && err.contains("--zmq-wire sglang"),
                "expected {needle:?} and --zmq-wire sglang in {err:?}"
            );
        }

        // Last valid and first invalid (start_index, count) pairs against u16::MAX.
        for (start, count) in [("65534", "2"), ("65535", "1")] {
            let ok = parse(&[
                "--zmq-handshake",
                "ipc://unused",
                "--zmq-wire",
                "sglang",
                "--zmq-start-index",
                start,
                "--zmq-count",
                count,
            ]);
            assert!(ok.is_ok(), "pair ({start}, {count}) must succeed: {ok:?}");
        }
        for (start, count) in [("65535", "2"), ("65536", "1")] {
            let err = parse(&[
                "--zmq-handshake",
                "ipc://unused",
                "--zmq-wire",
                "sglang",
                "--zmq-start-index",
                start,
                "--zmq-count",
                count,
            ])
            .expect_err(&format!("pair ({start}, {count}) must be refused"));
            assert!(
                err.contains("--zmq-start-index")
                    && err.contains("--zmq-count")
                    && err.contains("--zmq-wire sglang"),
                "expected both flags and wire name in {err:?}"
            );
        }
    }

    #[test]
    fn realistic_mode_refuses_zero_scheduling_limits_across_wires() {
        let realistic_wires: &[&[&str]] = &[
            &["--http-count", "1", "--engine", "realistic"],
            &[
                "--grpc-count",
                "1",
                "--grpc-base-port",
                "19000",
                "--engine",
                "realistic",
            ],
            &[
                "--zmq-handshake",
                "ipc://unused",
                "--zmq-count",
                "1",
                "--engine",
                "realistic",
            ],
            &[
                "--zmq-handshake",
                "ipc://unused",
                "--zmq-count",
                "1",
                "--zmq-wire",
                "tokenspeed",
                "--engine",
                "realistic",
            ],
        ];
        for wire in realistic_wires {
            for (flag, needle) in [
                (&["--max-running", "0"][..], "--max-running"),
                (&["--max-batched-tokens", "0"][..], "--max-batched-tokens"),
            ] {
                let args = [*wire, flag].concat();
                let err = parse(&args).expect_err(&format!("must refuse {args:?}"));
                assert!(
                    err.contains(needle) && err.contains("--engine realistic"),
                    "expected {needle:?} and --engine realistic in {err:?}"
                );
            }
        }
        // Canned workers ignore Engine scheduling limits and remain unaffected.
        for canned in [
            &[
                "--http-count",
                "1",
                "--max-running",
                "0",
                "--max-batched-tokens",
                "0",
            ][..],
            &[
                "--zmq-handshake",
                "ipc://unused",
                "--zmq-count",
                "1",
                "--zmq-wire",
                "tokenspeed",
                "--max-running",
                "0",
                "--max-batched-tokens",
                "0",
            ][..],
        ] {
            assert!(
                !parse(canned)
                    .expect("canned zero limits stay accepted")
                    .realistic
            );
        }
    }

    #[test]
    fn block_size_must_be_at_least_one() {
        let flag = parse(&["--http-count", "1", "--block-size", "0"])
            .expect_err("zero --block-size is refused");
        assert!(flag.contains("--block-size"), "{flag}");

        let dir = tempfile::tempdir().expect("tempdir for calibration");
        let fit = dir.path().join("zero-block.json");
        std::fs::write(
            &fit,
            r#"{"prefill": [16.5, 0.015, 4e-7], "decode": [5.7, 54.0, -25.7], "block_size": 0}"#,
        )
        .expect("write calibration");
        let timing = format!("fit:{}", fit.display());
        let from_fit = parse(&["--http-count", "1", "--timing", &timing])
            .expect_err("zero calibration block_size is refused");
        assert!(from_fit.contains("--block-size"), "{from_fit}");

        let overridden = parse(&[
            "--http-count",
            "1",
            "--timing",
            &timing,
            "--block-size",
            "16",
        ])
        .expect("explicit --block-size overrides zero in calibration");
        assert_eq!(overridden.engine.block_size, 16);
    }

    #[test]
    fn prefix_hit_step_requires_a_positive_multiple_of_block_size() {
        let with = |extra: &str| {
            let mut flags: Vec<&str> = "--engine realistic --grpc-base-port 19000 --grpc-count 1"
                .split_whitespace()
                .collect();
            flags.extend(extra.split_whitespace());
            parse(&flags)
        };
        assert_eq!(with("").unwrap().engine.prefix_hit_step, None);
        for (extra, want) in [
            ("--block-size 64 --prefix-hit-step 256", (64, Some(256))),
            ("--prefix-hit-step 256 --block-size 64", (64, Some(256))),
            (
                "--block-size 64 --kv-blocks 16 --prefix-hit-step 64",
                (64, Some(64)),
            ),
        ] {
            let cfg = with(extra).unwrap_or_else(|e| panic!("{extra}: {e}"));
            assert_eq!((cfg.engine.block_size, cfg.engine.prefix_hit_step), want);
            assert_eq!(cfg.engine_for("grpc:19000").prefix_hit_step, want.1);
        }
        for bad in [
            "--block-size 64 --prefix-hit-step 0",
            "--block-size 64 --prefix-hit-step 32",
            "--block-size 64 --prefix-hit-step 100",
            "--prefix-hit-step 32 --block-size 64",
            "--prefix-hit-step nope",
        ] {
            let err = with(bad).expect_err("non-multiple step refused");
            assert!(err.contains("--prefix-hit-step"), "{bad}: {err}");
        }
        let zero_bs = with("--block-size 0 --prefix-hit-step 16").expect_err("zero block size");
        assert!(zero_bs.contains("--block-size"), "{zero_bs}");
        let dir = tempfile::tempdir().unwrap();
        let fit = dir.path().join("fit.json");
        let cal = r#"{"prefill":[16.5,0.015,4e-7],"decode":[5.7,54.0,-25.7],"block_size":64}"#;
        std::fs::write(&fit, cal).unwrap();
        let t = format!("--timing fit:{}", fit.display());
        let err = with(&format!("{t} --prefix-hit-step 32")).unwrap_err();
        assert!(err.contains("--prefix-hit-step"), "{err}");
        let ok = with(&format!("{t} --kv-blocks 16 --prefix-hit-step 256")).unwrap();
        assert_eq!(
            (ok.engine.block_size, ok.engine.prefix_hit_step),
            (64, Some(256))
        );
        let ov = with(&format!("{t} --block-size 32 --prefix-hit-step 32")).unwrap();
        assert_eq!(
            (ov.engine.block_size, ov.engine.prefix_hit_step),
            (32, Some(32))
        );
    }

    #[test]
    fn zmq_context_length_must_be_at_least_one() {
        let err = parse(&[
            "--zmq-handshake",
            "ipc:///tmp/mock-handshake",
            "--zmq-count",
            "1",
            "--context-length",
            "0",
        ])
        .expect_err("zero --context-length is refused for ZMQ ranks");
        assert!(err.contains("--context-length"), "{err}");

        let ok = parse(&["--http-count", "1", "--context-length", "0"])
            .expect("HTTP keeps zero --context-length accepted");
        assert_eq!(ok.context_length, 0);
    }

    #[test]
    fn advertised_tokenizer_path_overrides_get_model_info_only() {
        let plain = parse(&[
            "--grpc-base-port",
            "50051",
            "--grpc-count",
            "1",
            "--tokenizer",
            "/local/tok",
        ])
        .expect("plain");
        assert_eq!(plain.tokenizer_path, "/local/tok");
        assert_eq!(plain.advertised_tokenizer_path(), "/local/tok");

        let remote = parse(&[
            "--grpc-base-port",
            "50051",
            "--grpc-count",
            "1",
            "--tokenizer",
            "/local/tok",
            "--advertised-tokenizer-path",
            "/absent/tok",
            "--tokenizer-bundle",
            "/local/tok",
        ])
        .expect("remote");
        assert_eq!(remote.tokenizer_path, "/local/tok");
        assert_eq!(remote.advertised_tokenizer_path(), "/absent/tok");
        assert_eq!(remote.tokenizer_bundle, Some(PathBuf::from("/local/tok")));
    }

    #[test]
    fn advertised_tokenizer_path_on_the_trtllm_wire_is_refused() {
        let refused = parse(&[
            "--grpc-base-port",
            "50051",
            "--grpc-count",
            "1",
            "--grpc-wire",
            "trtllm",
            "--advertised-tokenizer-path",
            "/absent/tok",
        ])
        .expect_err("advertised tokenizer path on trtllm wire");
        assert!(
            refused.contains("--advertised-tokenizer-path is not served on --grpc-wire trtllm"),
            "{refused}"
        );
        for wire in ["tokenspeed", "vllm", "sglang"] {
            let ok = parse(&[
                "--grpc-base-port",
                "50051",
                "--grpc-count",
                "1",
                "--grpc-wire",
                wire,
                "--advertised-tokenizer-path",
                "/absent/tok",
            ])
            .expect(wire);
            assert_eq!(ok.advertised_tokenizer_path(), "/absent/tok");
        }
    }

    #[test]
    fn prefill_plan_ahead_defaults_off_and_needs_prefill_first() {
        let with = |flags: &[&str]| parse(&[&["--http-count", "1"][..], flags].concat());
        assert!(!with(&[]).expect("defaults").engine.prefill_plan_ahead);
        assert!(
            !with(&["--prefill-plan-ahead", "false"])
                .expect("explicit false")
                .engine
                .prefill_plan_ahead
        );
        let on = with(&["--prefill-first", "true", "--prefill-plan-ahead", "true"]).expect("on");
        assert!(on.engine.prefill_first && on.engine.prefill_plan_ahead);
        for flags in [
            &["--prefill-plan-ahead", "true"][..],
            &["--prefill-first", "false", "--prefill-plan-ahead", "true"][..],
        ] {
            let err = with(flags).expect_err("needs --prefill-first true");
            assert!(
                err.contains("--prefill-plan-ahead") && err.contains("--prefill-first"),
                "{err}"
            );
        }
    }
}
