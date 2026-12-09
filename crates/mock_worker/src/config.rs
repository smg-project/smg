//! Runtime configuration for the mock worker fleet, parsed from CLI flags.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Duration,
};

use smg_grpc_client::common_proto::NamedValue;

use crate::{
    engine::{Calibration, EngineParams, KvCacheGroup, LoadsLike, OutputSeed, TimingModel},
    kv_zmq::{KvZmqConfig, Wire},
};

/// Configuration shared by every mocked HTTP and gRPC worker in the process.
#[derive(Debug, Clone)]
pub struct Config {
    /// Bind address for every listener.
    pub host: String,
    /// First HTTP port; `http_count` workers bind `[http_base_port, +count)`.
    pub http_base_port: u16,
    /// Number of HTTP workers to start.
    pub http_count: u16,
    /// First gRPC port; `grpc_count` workers bind `[grpc_base_port, +count)`.
    pub grpc_base_port: u16,
    /// Number of gRPC workers to start.
    pub grpc_count: u16,
    /// Data-parallel ranks per gRPC worker (realistic engines only): the
    /// worker advertises `dp_size`, runs one engine per rank, places a request
    /// on its `data_parallel_rank` when pinned and on the rank with the fewest
    /// requests of its own otherwise, and reports one `GetLoads` entry and one
    /// KV-event stream per rank. 1 (the default) is a single-rank engine.
    pub grpc_dp_size: u16,
    /// The scheduler proto the gRPC workers serve (`--grpc-wire`). The
    /// gateway tells a worker's runtime by the proto whose health check it
    /// answers, so a worker serves exactly one.
    pub grpc_wire: SchedulerWire,
    /// Frontend handshake `ipc://` address ZMQ mock engines connect to (they
    /// dial the SMG/test frontend, which binds the sockets).
    pub zmq_handshake: Option<String>,
    /// Number of ZMQ mock EngineCore ranks to start (each a DP rank).
    pub zmq_count: u16,
    /// Engine index of the first ZMQ rank; ranks use `[start, start+count)`.
    pub zmq_start_index: u32,
    /// A ZMQ rank's step period in milliseconds. When set, the rank sends an
    /// engine's steps: one message per period carrying the next output of
    /// every request that has one; a request that produced faster than the
    /// period waits its turn, one output per step. Zero, the default, sends
    /// one message per token as it comes, the shape the tests have read so
    /// far.
    pub zmq_step_ms: u64,
    /// Whether the ZMQ ranks of this process step as one lockstep
    /// data-parallel group (`--zmq-lockstep`): they advertise the group's
    /// size at the handshake, sync every step, park together when no rank
    /// has work (each reports the drained wave) and wake on the frontend's
    /// wave start, the engine side of the wave protocol the gateway's
    /// connector drives. Off, the default, every rank is an independent
    /// engine.
    pub zmq_lockstep: bool,
    /// How long after reading an add a ZMQ rank's loop sees it, in
    /// milliseconds (`--zmq-add-delay-ms`): an engine's input thread decodes
    /// and preprocesses a request before its loop does, a wave start it hands
    /// over at once. Zero, the default, hands an add over as it is read.
    pub zmq_add_delay_ms: u64,
    /// Model id advertised by every worker (one model, many replicas).
    pub model_id: String,
    /// Tokenizer path advertised by gRPC workers (for gateway autoload).
    pub tokenizer_path: String,
    /// The model's sampling defaults as a gRPC worker's model info reports
    /// them: the compact JSON of the `generation_config.json` keys an engine
    /// servicer advertises (`temperature`, `top_p`, `top_k`, `min_p`,
    /// `repetition_penalty`), read from the model directory at startup; empty
    /// when the model is not a directory or its config declares none.
    pub default_sampling_params_json: String,
    /// Simulated per-request generation latency (canned mode only).
    pub gen_delay: Duration,
    /// Number of canned output tokens per generation; also the default output
    /// length for realistic mode when a request omits `max_tokens`.
    pub output_tokens: u32,
    /// When true, each worker runs the realistic continuous-batching engine
    /// simulator ([`EngineParams`]); when false, the cheap canned path.
    pub realistic: bool,
    /// Engine-simulator parameters (only used when `realistic`).
    pub engine: EngineParams,
    /// Per-worker KV pools in tokens, in place of the fleet's
    /// (`--worker-kv-tokens`), keyed by the worker's name as it registers
    /// itself (`grpc:<port>`, `http:<port>`, `zmq:<index>`; a data-parallel
    /// worker's ranks share its entry).
    pub worker_kv_tokens: BTreeMap<String, u64>,
    /// Per-worker pass-time scales (`--worker-pass-time-scale`,
    /// [`EngineParams::pass_time_scale`]), keyed the same way.
    pub worker_pass_time_scale: BTreeMap<String, f64>,
    /// Named values the named workers state in their load reports
    /// (`--worker-load-values`), keyed the same way; a data-parallel rank's
    /// own name (`grpc:<port>:r<k>`) states that rank's list in place of
    /// its worker's. A worker states its list as given, in the flag's
    /// order and under no bound, on every load path it has: each wire's
    /// `GetLoads`, `/v1/loads` and the pushed load record.
    pub worker_load_values: BTreeMap<String, Vec<NamedValue>>,
    /// Extra `server_args` entries the gRPC `GetServerInfo` advertises, as
    /// string values (e.g. `rl.control_url`). Empty leaves `server_args` unset.
    pub server_args: BTreeMap<String, String>,
    /// Weight version stamped on every gRPC generate chunk and completion;
    /// `None` leaves the field unset, like an engine that predates it.
    pub weight_version: Option<String>,
    /// Port of the process-wide admin API (fleet, request records, cache
    /// dumps, resets); off when `None`.
    pub admin_port: Option<u16>,
    /// How long a termination signal (SIGTERM or SIGINT) lets the requests
    /// in flight finish before the process exits regardless; no worker
    /// accepts new work from the signal on.
    pub drain_timeout: Duration,
    /// Context length advertised to the gateway (`max_context_length`,
    /// `max_req_input_len`, `max_model_len`).
    pub context_length: u32,
    /// Prompt tokens each image, audio or video part of an HTTP chat or
    /// Messages request adds where the part stands among the tokens of its
    /// text: what the prefill and the usage of a simulated or scripted answer
    /// count for the item. The HTTP wires otherwise read a
    /// prompt by its text alone (the gRPC wires get the prompt with its media
    /// expanded by the gateway), so none is the default. Set, the HTTP
    /// generate routes also take a body past axum's 2 MiB default.
    pub media_tokens_per_item: u32,
    /// Largest gRPC message a worker decodes or encodes, in bytes. A gateway
    /// sends a prompt's token ids as one `Generate`, and a million of them are
    /// a few megabytes; tonic's own default (4 MiB) refuses that, while the
    /// engine servicers run without a limit, so none is the default.
    pub grpc_max_message_bytes: usize,
    /// Whether the gRPC wires serve the subscription to KV-cache events
    /// (`--grpc-kv-events`). With false it is refused as by an engine
    /// without the call, so a gateway hears no KV event from this process
    /// over gRPC, while the engines keep their prefix cache and the load
    /// records alone stay served. The ZMQ publishers are not touched.
    pub grpc_kv_events: bool,
    /// The API key every gRPC call must carry as `authorization: Bearer KEY`,
    /// on every service, health included; a call without it, or with another,
    /// is refused `UNAUTHENTICATED`. `None`, the default, asks for no key.
    pub grpc_api_key: Option<ApiKey>,
    /// vLLM-wire ZMQ KV-event publishers (realistic engines only): the first
    /// PUB port; worker `i` publishes on `base + 2i` and answers replay on
    /// `base + 2i + 1`. Off when `None`.
    pub kv_events_zmq_base_port: Option<u16>,
    /// Whether the publishers serve replay requests (ROUTER at `port + 1`).
    pub kv_events_replay: bool,
    /// Topic frame of every published message (vLLM's default is empty).
    pub kv_events_topic: String,
    /// Batches each publisher keeps for replay.
    pub kv_events_buffer_steps: usize,
    /// Which engine's wire the publishers speak.
    pub kv_events_wire: Wire,
    /// Which backend's load report the workers imitate (`GetLoads`, `/v1/loads`).
    pub loads_like: LoadsLike,
    /// What the load record says of the mock's wire: `true` imitates an
    /// engine that reports every scheduler step (vLLM's stats-only step
    /// batches), `false` (the default) a wire that carries token batches
    /// only, whose silence the gateway judges against its prefill bound.
    pub step_reports: bool,
    /// What the gRPC workers' model info says of vision input from their
    /// start (`--supports-vision`): the `supports_vision` entry of the info
    /// the admin API patches, seeded. Unset, each wire answers as it does
    /// with no entry.
    pub supports_vision: Option<bool>,
    /// The role of a process's HTTP workers alone, or of its gRPC workers
    /// and ZMQ ranks together, in a disaggregated fleet
    /// (`--worker-type`): a prefill worker answers every request with the
    /// prompt side's completion alone and binds its bootstrap port, a decode
    /// worker generates as a regular one, an encode worker answers the
    /// encoder's side of the media handoff (the vLLM gRPC wire's encoder
    /// completion with the media identity and a transfer handle per item,
    /// the TokenSpeed and the SGLang gRPC wires' encoder service); each
    /// advertises the role in its
    /// server info as the engines do (`disaggregation_mode`, or `kv_role`
    /// and `ec_role` behind their connectors on the vLLM wire; the ZMQ ranks
    /// declare it in their handshake). One process gives the role to its HTTP
    /// workers alone or to its gRPC workers and ZMQ ranks together, the encode
    /// role to the gRPC wire's alone. `None` is a regular worker.
    pub role: Option<Role>,
    /// How long an encode worker takes for each media reference it encodes,
    /// in milliseconds (`--encode-ms-per-item`): an admitted request's answer
    /// waits that long for each reference it takes, on every wire of the
    /// encode role, so a bench of media processing holds a known engine-side
    /// cost per item. A prefill served by gRPC workers of the TokenSpeed or
    /// SGLang wire with no ZMQ rank, whose engine waits on the embeddings an
    /// encode worker sends it, holds its answer that long for each media item
    /// an encode worker encodes for the request. Zero, the default, answers
    /// once the request is admitted.
    pub encode_ms_per_item: u64,
    /// First bootstrap port of the prefill or encode workers
    /// (`--bootstrap-base-port`): worker `i` binds `base + i` (a ZMQ rank `I`
    /// binds `base + grpc_count + I`, after the gRPC workers), where a
    /// partner's engine would rendezvous for the handoff, and advertises it
    /// (`disaggregation_bootstrap_port`); the gateway probes it. `None` binds
    /// and advertises nothing, and is refused for a ZMQ prefill rank: its
    /// handshake is the only place the port reaches the gateway.
    pub bootstrap_base_port: Option<u16>,
    /// Whether a gRPC worker in the prefill role runs each prompt on its
    /// realistic engine (`--prefill-engine`): the prompt is admitted as a
    /// request of no output, so the engine's prefix cache, its request
    /// records, its KV events and its load record see it, and the prompt
    /// side's completion carries the engine's cached count once the engine
    /// has prefilled the prompt. False answers without the engine.
    pub prefill_engine: bool,
    /// The pairing protocol the process environment names
    /// (`SMG_PAIRING_PROTOCOL`), advertised in the gRPC workers' server args
    /// as the engine servicers advertise theirs (`pairing_protocol`): the
    /// gateway pairs a prefill and a decode worker on it alone when set.
    pub pairing_protocol: Option<String>,
    /// Settings for replay testing (gRPC workers only).
    pub replay: ReplayConfig,
}

/// A worker's API key, its debug form redacted, so no print of a [`Config`]
/// holds it.
#[derive(Clone, PartialEq, Eq)]
pub struct ApiKey(pub String);

impl std::fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ApiKey(<redacted>)")
    }
}

/// Settings for replaying recorded requests through the gateway against
/// this mock. Kept in one struct so that adding a replay flag does not
/// touch every `Config` literal.
#[derive(Debug, Clone, Default)]
pub struct ReplayConfig {
    /// `--capture PATH`: append every gRPC `Generate` request to `PATH`,
    /// one JSON object per line.
    pub capture: Option<PathBuf>,
    /// `--script PATH`: a JSONL of scripted answers keyed by the prompt's
    /// token ids, served on every wire ahead of the engine
    /// ([`crate::script`]).
    pub script: Option<PathBuf>,
    /// `--record-upstream URL`: the gRPC workers serve no engine of their
    /// own: every call is forwarded to the engine at `URL` and its answer
    /// handed back as it came.
    pub record_upstream: Option<String>,
    /// `--record PATH`: beside `--record-upstream`, append every `Generate`
    /// exchange to `PATH` as lines `--script` reads.
    pub record: Option<PathBuf>,
}

/// A worker's role in a disaggregated fleet (`--worker-type`, on the HTTP
/// workers, the gRPC workers and the ZMQ ranks; the gateway's worker API
/// spells it `worker_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Answers every request with the prompt side's completion alone and
    /// binds its bootstrap port: the side a gateway in PD mode sends the
    /// prompt to first.
    Prefill,
    /// Generates as a regular worker: the side whose output the client reads.
    Decode,
    /// Answers the encoder's side of a request's media handoff and binds its
    /// bootstrap port when given one: the side a gateway in
    /// encode-prefill-decode mode sends a request's media to first. On the
    /// vLLM wire that is the encoder's completion to every request (no
    /// output, the media identity, one encoder-cache transfer handle per
    /// media item), as its scheduler proto carries the handoff; on the
    /// TokenSpeed wire it is the engine's encoder service beside the
    /// scheduler, whose `Encode` accepts the media with its rendezvous rooms
    /// while `Generate` is refused; on the SGLang wire it is the engine's
    /// encoder service on the scheduler's port, whose `Encode` accepts a
    /// request's media references of one modality, beside a prefill worker
    /// that answers the prepared layout first and a decode worker that
    /// takes it. The HTTP workers have no encode role.
    Encode,
}

impl Role {
    /// The role as the engines' server args spell it (`disaggregation_mode`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Encode => "encode",
        }
    }

    /// Whether this role binds a bootstrap port when given one: the sides a
    /// partner's engine comes to for a handoff (a decode partner to the
    /// prefill side's, a prefill partner to the encoder's).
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

/// The scheduler proto a gRPC worker serves (`--grpc-wire`): four of the
/// engine wires the gateway's gRPC client speaks (all but MLX). The canned and
/// scripted answers, the realistic engine and the rank placement are the
/// same behind each, and so are the roles but on the TensorRT-LLM wire, which
/// takes none; the wire module shapes the messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SchedulerWire {
    #[default]
    TokenSpeed,
    Vllm,
    Sglang,
    /// The TensorRT-LLM engine's service, served with no role.
    Trtllm,
}

impl SchedulerWire {
    /// Whether this wire's load report counts the context tokens a rank's
    /// requests hold (`num_resident_tokens`). On such a wire the polled
    /// answer and the pushed record both carry the figure; on a wire whose
    /// engine reports none, neither does.
    pub fn counts_resident_tokens(self) -> bool {
        matches!(self, Self::TokenSpeed)
    }

    /// The field of this wire's generate request that carries a disaggregated
    /// request's KV rendezvous (the prefill side's bootstrap server and the
    /// room both sides meet under, or the vLLM connector's parameters).
    pub fn rendezvous_field(self) -> &'static str {
        match self {
            Self::TokenSpeed => "kv_bootstrap_info",
            Self::Vllm => "kv_transfer_params_json",
            Self::Sglang | Self::Trtllm => "disaggregated_params",
        }
    }

    /// Whether the gateway names the rendezvous to this wire's prefill side
    /// as well as its decode side. TokenSpeed and SGLang send one bootstrap
    /// triple to both halves of a pair. vLLM's connector parameters go to the
    /// decode side, which pulls the KV from the prefill they name, and reach
    /// the prefill only when the gateway relays a connector's own, so a
    /// prefill on that wire takes a request without them.
    pub fn prefill_takes_rendezvous(self) -> bool {
        !matches!(self, Self::Vllm)
    }

    /// The wire as the flag spells it, and as the gateway names the runtime.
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

/// Timing flags collected while parsing; resolved into one [`TimingModel`]
/// at the end so flag order does not matter.
#[derive(Default)]
struct TimingFlags {
    /// `polynomial`, `linear` or `fit:<path>`.
    kind: Option<String>,
    prefill_poly: Option<[f64; 3]>,
    decode_poly: Option<[f64; 3]>,
    prefill_tps: Option<f64>,
    decode_base_ms: Option<f64>,
    decode_per_req_ms: Option<f64>,
}

impl TimingFlags {
    /// The model, and the calibration it came from (for its capacity and overhead).
    fn resolve(self) -> Result<(TimingModel, Option<Calibration>), String> {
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
            zmq_handshake: None,
            zmq_count: 0,
            zmq_start_index: 0,
            zmq_step_ms: 0,
            zmq_lockstep: false,
            zmq_add_delay_ms: 0,
            model_id: "mock-model".to_string(),
            tokenizer_path: String::new(),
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
            kv_events_replay: true,
            kv_events_topic: String::new(),
            kv_events_buffer_steps: 10_000,
            kv_events_wire: Wire::Vllm,
            loads_like: LoadsLike::Mock,
            step_reports: false,
            supports_vision: None,
            role: None,
            encode_ms_per_item: 0,
            bootstrap_base_port: None,
            prefill_engine: false,
            pairing_protocol: None,
            replay: ReplayConfig::default(),
        }
    }
}

impl Config {
    /// Parse the configuration from `std::env::args`, falling back to
    /// defaults, with what the environment names (`SMG_PAIRING_PROTOCOL`).
    /// A recorder the flags ask for is checked here: an address that does
    /// not parse or names no scheme, or one of its two files that cannot be
    /// opened, is an error.
    pub fn from_args() -> Result<Self, String> {
        let mut cfg = Self::parse(std::env::args().skip(1))?;
        cfg.pairing_protocol = std::env::var("SMG_PAIRING_PROTOCOL")
            .ok()
            .map(|protocol| protocol.trim().to_string())
            .filter(|protocol| !protocol.is_empty());
        // A recorder that cannot start is a config error: each gRPC worker
        // opens it again, and one that cannot would stop while the process
        // kept running, so it is checked once here.
        crate::grpc::recorder_starts(&cfg)
            .map_err(|e| format!("cannot start the recorder: {e}"))?;
        Ok(cfg)
    }

    /// Parse the configuration from command-line flags, without the program
    /// name.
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
                "--zmq-handshake" => cfg.zmq_handshake = Some(value(&mut args, &flag)?),
                "--zmq-count" => cfg.zmq_count = parse(value(&mut args, &flag)?, &flag)?,
                "--zmq-step-ms" => cfg.zmq_step_ms = parse(value(&mut args, &flag)?, &flag)?,
                "--zmq-start-index" => {
                    cfg.zmq_start_index = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--zmq-lockstep" => cfg.zmq_lockstep = true,
                "--zmq-add-delay-ms" => {
                    cfg.zmq_add_delay_ms = parse(value(&mut args, &flag)?, &flag)?;
                }
                "--model" => cfg.model_id = value(&mut args, &flag)?,
                "--tokenizer" => cfg.tokenizer_path = value(&mut args, &flag)?,
                "--gen-ms" => {
                    cfg.gen_delay = Duration::from_millis(parse(value(&mut args, &flag)?, &flag)?);
                }
                "--output-tokens" => cfg.output_tokens = parse(value(&mut args, &flag)?, &flag)?,
                "--output-prefix-ids" => {
                    cfg.engine.output_prefix = parse_ids(value(&mut args, &flag)?, &flag)?;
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
            // The calibration's block size, capacity and overhead apply unless
            // the flags say otherwise.
            if let (Some(bs), false) = (c.block_size, block_size_given) {
                cfg.engine.block_size = bs;
            }
            if let (Some(tokens), false, None) = (c.kv_capacity_tokens, kv_tokens_given, kv_blocks)
            {
                cfg.engine.kv_capacity_tokens = tokens;
            }
            // The decode fit was measured against the calibration's pool: a
            // smaller pool from the flags changes room, not step time.
            if c.kv_capacity_tokens.is_some() {
                cfg.engine.decode_reference_tokens = c.kv_capacity_tokens;
            }
            if !overhead_given {
                cfg.engine.request_overhead_ms = c.request_overhead_ms;
            }
        }
        if let Some(blocks) = kv_blocks {
            cfg.engine.kv_capacity_tokens = blocks * u64::from(cfg.engine.block_size);
        }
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
        if cfg.kv_events_wire == Wire::Sglang && cfg.engine.kv_cache_groups.len() > 1 {
            return Err(
                "--kv-cache-groups names several groups, but the SGLang wire (--kv-events-wire \
                 sglang) publishes one cache group"
                    .to_string(),
            );
        }
        if cfg.grpc_dp_size > 1 && cfg.kv_events_zmq_base_port.is_some() {
            return Err(
                "--grpc-dp-size above 1 does not publish over --kv-events-zmq-base-port \
                 (the publisher ports are per worker, so it would carry rank 0 alone)"
                    .to_string(),
            );
        }
        if cfg.zmq_count > 0 && cfg.zmq_handshake.is_none() {
            return Err("--zmq-handshake <ipc://…> is required when --zmq-count > 0".to_string());
        }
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
            // Only a gRPC prefill answer waits: an HTTP worker or a ZMQ rank
            // answers at once and would drop the cost.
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
                && cfg.grpc_count > 0
                && cfg.zmq_count == 0)
        {
            return Err(
                "--prefill-engine true needs --engine realistic and --worker-type prefill on \
                 gRPC workers, with no ZMQ rank: an HTTP worker and a ZMQ rank in the prefill \
                 role answer the prompt side without the engine"
                    .to_string(),
            );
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
    /// The engine of the worker named `worker` (`grpc:<port>`, `http:<port>`,
    /// `zmq:<index>`; every rank of a worker of several): the fleet's, with
    /// the worker's own KV pool (`--worker-kv-tokens`) and pass-time scale
    /// (`--worker-pass-time-scale`). Its own pool changes how much it holds,
    /// not how long its steps take: its decode cost keeps the fleet's pool as
    /// its reference, unless a calibration gave the reference. Its synthetic
    /// output keeps to the ids the worker's tokenizer decodes, where
    /// `--tokenizer` names local files; an HTTP worker sends text and no id,
    /// so its engine keeps the ids drawn and loads no tokenizer for them.
    pub fn engine_for(&self, worker: &str) -> EngineParams {
        let mut params = self.engine.clone();
        if let Some(&tokens) = self.worker_kv_tokens.get(worker) {
            params
                .decode_reference_tokens
                .get_or_insert(params.kv_capacity_tokens);
            params.kv_capacity_tokens = tokens;
        }
        if let Some(&scale) = self.worker_pass_time_scale.get(worker) {
            params.pass_time_scale = scale;
        }
        if !worker.starts_with("http:") {
            params.output_table = crate::script::output_table(self);
        }
        params
    }

    /// The named values rank `rank` of the worker named `worker` states in
    /// its load reports (`--worker-load-values`): the rank's own list where
    /// its name (`<worker>:r<rank>`) has one, else its worker's, else none.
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

    /// Refuse named values no report would state: those of a name that is
    /// no gRPC or HTTP worker of this process and no rank of one. A ZMQ
    /// rank's report has no place for a named value. A rank is named as
    /// the ranks are listed, `r1` and never `r01` ([`Self::worker_of_rank`]):
    /// under another spelling its list would be taken and never read.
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

    /// Whether the gRPC workers of `role` run their engine's passes: the
    /// decode role, and the prefill role under `--prefill-engine true`.
    fn runs_passes(&self, role: Role) -> bool {
        role == Role::Decode || (role == Role::Prefill && self.prefill_engine)
    }

    /// Refuse a per-worker override that would not take: one on a canned
    /// engine or on a prefill or encode worker (neither runs its engine's
    /// passes; a gRPC prefill worker under `--prefill-engine true` does and
    /// takes one), one naming no worker of this process (a data-parallel rank's
    /// name included: an override names the whole worker), a pool under one
    /// block or, where decode reads utilisation, over the largest pool its
    /// cost is measured against, and a scale outside 0.001 to 1000.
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
            // Under `--prefill-engine true` the prefill role's gRPC workers
            // run their engine; its HTTP workers answer without it.
            let on_engine = self.role == Some(Role::Decode) || worker.starts_with("grpc:");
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
        // Past the pool a utilisation-based decode cost is measured against,
        // the cost stops growing; the linear model reads no utilisation.
        let reads_utilisation = !matches!(self.engine.timing, TimingModel::Linear { .. });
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

    /// Whether `worker` is the name of one of this process's workers, as it
    /// registers it: `grpc:<port>` and `http:<port>` on their wire's ports,
    /// `zmq:<index>` on the ZMQ ranks' engine indexes. A listener is named
    /// by the port it binds, so port 0 names no worker: one on an assigned
    /// port has no name a flag can state.
    fn serves(&self, worker: &str) -> bool {
        let Some((wire, id)) = worker.split_once(':') else {
            return false;
        };
        // A decimal id with no sign or leading zero, as the name is written.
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

    /// The worker a data-parallel rank's name (`grpc:<port>:r<k>`, as the
    /// admin API lists the ranks) belongs to, when it is a rank of one of
    /// this process's gRPC workers.
    fn worker_of_rank<'a>(&self, name: &'a str) -> Option<&'a str> {
        let (whole, rank) = name.rsplit_once(":r")?;
        // A decimal rank with no sign or leading zero, as the ranks are listed.
        let rank = rank
            .parse::<u16>()
            .ok()
            .filter(|parsed| parsed.to_string() == rank)?;
        let is_rank = self.grpc_dp_size > 1 && rank < self.grpc_dp_size;
        (is_rank && whole.starts_with("grpc:") && self.serves(whole)).then_some(whole)
    }

    /// Refuse the shared KV tier's flags where the tier would not take: on a
    /// canned engine, on prefill or encode workers (neither runs its engine's
    /// passes, which write and restore the tier; gRPC prefill workers under
    /// `--prefill-engine true` do and take it), with prefix caching off (a
    /// restore continues a prefix hit), on an engine whose cache groups are
    /// not one main-attention group (the tier holds whole blocks of one
    /// group), and a restore price with no tier or one that is not a finite
    /// number of at least 0.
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
        let one_main_group = matches!(
            self.engine.kv_cache_groups.as_slice(),
            [group] if KvCacheGroup::MAIN_KINDS.contains(&group.kind.as_str())
        );
        if blocks > 0 && !one_main_group {
            return Err(
                "--global-l3-blocks holds whole blocks of one cache group: it needs one KV cache \
                 group of a main-attention kind (--kv-cache-groups)"
                    .to_string(),
            );
        }
        if !(ms.is_finite() && ms >= 0.0) {
            return Err(format!(
                "--global-l3-ms-per-token must be a finite number of at least 0, got {ms}"
            ));
        }
        if ms > 0.0 && blocks == 0 {
            return Err(
                "--global-l3-ms-per-token prices restores from the shared tier: it needs \
                 --global-l3-blocks"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// The bootstrap port of worker number `index` (its offset from its
    /// wire's base port, `--grpc-base-port` or `--http-base-port`):
    /// `--bootstrap-base-port` plus the offset for a
    /// prefill or encode worker given one, `None` for every other worker.
    pub fn bootstrap_port_for(&self, index: u16) -> Option<u16> {
        if !self.role.is_some_and(Role::hosts_rendezvous) {
            return None;
        }
        self.bootstrap_base_port?.checked_add(index)
    }

    /// The KV-event publisher of worker number `index` (gRPC workers first,
    /// then ZMQ ranks), when publishing is on and the engine is realistic.
    /// `dp_rank` is the rank the engine advertises: 0 for a gRPC worker, the
    /// engine index for a ZMQ rank. The publisher names it where this process
    /// shows an engine of several ranks: a ZMQ rank past rank 0, or one of
    /// several ZMQ ranks of this process (a gRPC worker publishes for one rank
    /// alone). A ZMQ rank 0 alone in its process names none, also as rank 0
    /// of a group split over processes, which it cannot tell from an engine
    /// of one rank.
    pub(crate) fn kv_zmq_for(&self, index: u16, dp_rank: i32) -> Option<KvZmqConfig> {
        if !self.realistic {
            return None;
        }
        let several_ranks = index >= self.grpc_count && (dp_rank > 0 || self.zmq_count > 1);
        let base = self.kv_events_zmq_base_port?;
        let port = base.checked_add(index.checked_mul(2)?)?;
        Some(KvZmqConfig {
            host: self.host.clone(),
            port,
            replay: self.kv_events_replay,
            topic: self.kv_events_topic.clone(),
            buffer_steps: self.kv_events_buffer_steps,
            dp_rank: several_ranks.then_some(dp_rank),
            wire: self.kv_events_wire,
        })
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

/// A comma-separated list of token ids.
fn parse_ids(raw: String, flag: &str) -> Result<Vec<u32>, String> {
    raw.split(',')
        .map(|id| {
            id.trim()
                .parse()
                .map_err(|_| format!("invalid value for {flag}: {raw}"))
        })
        .collect()
}

/// `worker=value,...`: a setting per worker, keyed by the worker's name, each
/// worker named once over every use of the flag.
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

/// `worker=name:value[:unit[:age_ms]],...`: the named values a worker
/// states in its load reports. A worker named again states one more value,
/// in the flag's order. The value is any number a float reads, one that is
/// not finite included, and a name may be empty or stated twice: a bed
/// states what a report's bounds drop.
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

/// `kind[:window],...`: the KV cache groups a realistic engine publishes,
/// exactly one of them its main-attention group, at any index (`full_attention`
/// alone by default; a hybrid engine adds `sliding_window:<tokens>` or `mamba`
/// groups, and may publish its main group behind them).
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
    if groups.is_empty() || groups.len() > 8 {
        return Err(format!("{flag} takes one to eight groups"));
    }
    let main = groups
        .iter()
        .filter(|group| KvCacheGroup::MAIN_KINDS.contains(&group.kind.as_str()))
        .count();
    if main > 1 {
        return Err(format!(
            "{flag}: at most one group is the main-attention group (one of {}), at any index; got {main}",
            KvCacheGroup::MAIN_KINDS.join(", ")
        ));
    }
    // A model without a main-attention group (every attention layer a
    // sliding window) starts with its window group.
    if main == 0 && !KvCacheGroup::WINDOW_KINDS.contains(&groups[0].kind.as_str()) {
        return Err(format!(
            "{flag}: a model without a main-attention group starts with a window group (one of {}), not {}",
            KvCacheGroup::WINDOW_KINDS.join(", "),
            groups[0].kind
        ));
    }
    Ok(groups)
}

/// The flags, as `--help` prints them.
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
                                GetLoads and the KV-event stream report per rank; no\n\
                                --kv-events-zmq-base-port publisher (it would carry rank 0 alone)\n\
       --grpc-wire <tokenspeed|vllm|sglang|trtllm>  the scheduler proto the gRPC workers serve\n\
                                (default tokenspeed): the same answers, engine and ranks behind\n\
                                each, and the roles behind each but trtllm;\n\
                                the gateway detects the runtime from it (--capture: tokenspeed only)\n\
       --grpc-max-message-bytes <n>  largest gRPC message a worker decodes or encodes, in bytes\n\
                                (default none, as the engine servicers; tonic's own default is 4 MiB)\n\
       --grpc-kv-events <bool>  serve the gRPC subscription to KV-cache events (default true);\n\
                                false refuses it as an engine without the call does, while the\n\
                                engines keep their prefix cache and the load records stay served\n\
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
       --model <id|dir>         advertised model id, or a model directory whose\n\
                                generation_config.json gives the sampling defaults gRPC\n\
                                workers report (default mock-model)\n\
       --tokenizer <path>       tokenizer path for gRPC autoload (default = model)\n\
       --gen-ms <ms>            canned per-request latency (default 0)\n\
       --output-tokens <n>      output tokens per request when unspecified (default 8)\n\
       --output-prefix-ids <a,b,..>  token ids every output starts with, before the synthetic ids\n\
                                (a stream shaped for a gateway that parses the engine's tokens: the\n\
                                canned gRPC/ZMQ workers and the realistic engine; default none)\n\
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
                                fit:<path> reads a hardware calibration JSON (polynomials, KV capacity,\n\
                                block size, per-request overhead; flags given explicitly win)\n\
       --prefill-poly <a,b,c>   prefill ms = a + b*T + c*T^2 over uncached tokens T in the pass\n\
                                (default 16.50142,1.518344e-2,4.209989e-7)\n\
       --decode-poly <a,b,c>    decode ms = max(1, a + b*u + c*u^2) over KV utilisation u\n\
                                (default 5.74,54.01,-25.74)\n\
       --prefill-tps <f>        linear model: prefill tokens/sec (default 8000; selects linear)\n\
       --decode-base-ms <f>     linear model: fixed decode-step ms (default 6.0)\n\
       --decode-per-req-ms <f>  linear model: decode ms per running request (default 0.35)\n\
       --max-batched-tokens <n> token budget per pass (default 8192)\n\
       --max-running <n>        max sequences per pass (default 256)\n\
       --kv-tokens <n>          KV cache capacity in tokens (default 524288)\n\
       --kv-blocks <n>          KV cache capacity in blocks (overrides --kv-tokens)\n\
       --worker-kv-tokens <worker=n,..>  the named workers' KV capacity in tokens instead, at\n\
                                most the fleet's or a calibration's pool (grpc:<port>,\n\
                                http:<port> or zmq:<index>; a generating worker, or a gRPC\n\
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
                                realistic engine or a gRPC prefill worker's under\n\
                                --prefill-engine true, --prefix-cache true and one main-attention\n\
                                cache group only)\n\
       --global-l3-ms-per-token <f>  pass time per token restored from the shared tier (default 0;\n\
                                needs --global-l3-blocks)\n\
       --request-overhead-ms <f>  fixed per-request latency added to every event of a stream (default 0)\n\
       --block-size <n>         cache block/page size in tokens (default 16)\n\
       --prefix-cache <bool>    enable prefix caching + KV events (default true)\n\
       --prefill-first <bool>   SGLang-style: a pass with prefill runs prefill only (default false)\n\
       --reserve-full-isl <bool>  admit a prompt only with KV room for all of it beyond its cached\n\
                                blocks, head-of-line (vLLM's scheduler_reserve_full_isl; default true)\n\
       --context-length <n>     advertised context length (default 32768)\n\
       --media-tokens-per-item <n>  prompt tokens each image, audio or video part of an HTTP chat\n\
                                or Messages request adds where it stands; set, the generate\n\
                                routes take a body past 2 MiB (default 0)\n\
       --kv-events-zmq-base-port <port>  vLLM-wire ZMQ KV-event publishers: worker i publishes\n\
                                on base+2i (PUB) and replays on base+2i+1 (ROUTER) (default off)\n\
       --kv-events-replay <bool>  serve replay requests on the ROUTER port (default true)\n\
       --kv-events-topic <s>    topic frame (default empty, as vLLM)\n\
       --kv-events-buffer-steps <n>  batches kept for replay (default 10000)\n\
       --kv-events-wire <vllm|sglang>  which engine's publisher to imitate (default vllm)\n\
       --kv-cache-groups <kind[:window],...>  the KV cache groups a realistic engine publishes, exactly
                                one of them a main-attention kind, at any index (default full_attention),
                                one to eight of full_attention, mla_attention, sink_full_attention,
                                sliding_window:<tokens>, sliding_window_mla:<tokens> and mamba: a
                                window group's stores name the window tail and a Mamba group's the
                                state block at the prompt's replay boundary, as vLLM 0.31.0 retains
                                them by default (one group on the SGLang wire)\n\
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
       --prefill-engine <bool>  a gRPC prefill worker runs each prompt on its realistic engine as\n\
                                a request of no output, so its prefix cache, its request records,\n\
                                its KV events and its load record see the prompt, and answers the\n\
                                prompt side with the engine's cached count once the prompt is\n\
                                prefilled (default false: answered without the engine); needs\n\
                                --engine realistic and gRPC workers with no ZMQ rank\n\
       --drain-timeout-secs <s> on SIGTERM or SIGINT, how long the requests in flight may\n\
                                finish before the process exits regardless (default 5)\n\
     \n\
     Environment:\n\
       SMG_PAIRING_PROTOCOL=<name>  advertised by every gRPC worker as pairing_protocol, as the engine\n\
                                servicers do: the gateway pairs a prefill and a decode that name the\n\
                                same one (default none advertised)\n"
        .to_string()
}

/// The `generation_config.json` keys an engine servicer reports as the
/// model's sampling defaults, in the order they are written.
const SAMPLING_DEFAULT_KEYS: [&str; 5] = [
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
];

/// The sampling defaults of the model at `model_dir`, as an engine servicer
/// reports them: the compact JSON of `SAMPLING_DEFAULT_KEYS` present and
/// non-null in `generation_config.json`. Empty when `model_dir` is not a
/// directory (a model id, a file), has no such config, the file does not
/// parse, or it declares none of the keys.
pub fn sampling_defaults_json(model_dir: &Path) -> String {
    if !model_dir.is_dir() {
        return String::new();
    }
    let path = model_dir.join("generation_config.json");
    let raw = match std::fs::read_to_string(&path) {
        Ok(raw) => raw,
        // A model without the file declares no defaults; anything else that
        // keeps the file from being read is said, so a bed with a broken
        // fixture does not read like such a model.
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

    /// A per-worker override changes the named worker's engine alone: its
    /// pool, with the fleet's pool kept as its decode reference (or a
    /// calibration's, when one gave it), and its pass-time scale.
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

    /// `--worker-load-values` gives a worker its named values in the flag's
    /// order, a worker named again one more, and a rank's own name that
    /// rank's list in place of its worker's. A value that is not finite is
    /// stated as given. A name that is no gRPC or HTTP worker of the process
    /// and no rank of one is refused, a rank spelled another way than its
    /// report names it among them, and so is an item with no number.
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
        // Two workers this process serves and no flag can give a value: a
        // ZMQ rank, whose report has no place for one, and an HTTP worker
        // on an assigned port, which is named by the port it binds.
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

    /// A per-worker override that would not take is refused: one on a canned
    /// engine or a prefill worker, one naming no worker of the process (as
    /// no worker is named, past the port range, or a data-parallel rank), one
    /// naming a worker twice, a pool under one block or over the fleet's and
    /// a calibration's (any size under linear timing), a scale outside 0.001
    /// to 1000, an item with no `=`.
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
        // A rank the worker does not have is no worker either.
        for (size, rank) in [("1", "grpc:19000:r0"), ("2", "grpc:19001:r2")] {
            let flag = format!("{rank}=65536");
            refused(
                &["--grpc-dp-size", size, "--worker-kv-tokens", &flag],
                "no worker of this process",
            );
        }
        // The linear model's decode reads no utilisation, so no pool is too large.
        with(&[
            "--timing",
            "linear",
            "--kv-tokens",
            "131072",
            "--worker-kv-tokens",
            "grpc:19000=262144",
        ])
        .expect("a larger pool under linear timing");
        // A calibration's pool is the reference: a worker may take up to it.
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
        // ZMQ ranks are named by engine index, from --zmq-start-index on.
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

    /// The shared tier's flags set the engines' tier and are refused where
    /// it would not take: a canned engine, a prefill or encode worker (a
    /// decode worker takes it), prefix caching off, a hybrid engine's several
    /// cache groups, a restore price with no tier, a price that is not a
    /// finite number of at least 0.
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
        for price in ["-1", "inf", "NaN"] {
            refused(
                &[
                    "--global-l3-blocks",
                    "4096",
                    "--global-l3-ms-per-token",
                    price,
                ],
                "a finite number of at least 0",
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

    /// `--kv-cache-groups` names each group's kind and window in order, the
    /// main-attention group one of them at any index; the SGLang wire has no
    /// cache groups, so several are refused there.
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
        let err = with(&[
            "--kv-events-wire",
            "sglang",
            "--kv-cache-groups",
            "full_attention,mamba",
        ])
        .expect_err("one group on the SGLang wire");
        assert!(err.contains("one cache group"), "{err}");
        assert!(
            with(&[
                "--kv-events-wire",
                "sglang",
                "--kv-cache-groups",
                "full_attention"
            ])
            .is_ok(),
            "one group is the SGLang wire's shape"
        );
        // A model without a main-attention group, and the main group at any
        // index: behind a window group, or last.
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
        ] {
            let err = with(&["--kv-cache-groups", spec]).expect_err(spec);
            assert!(err.contains(reason), "{spec}: {err}");
        }
    }

    /// The gRPC workers serve the tokenspeed wire unless `--grpc-wire` names
    /// another; a wire the gateway's client does not speak is refused, and
    /// the last flag wins, as a class's own argument after a lane's.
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

    /// A worker of the TensorRT-LLM wire takes no role: the start refuses
    /// each role with it, and takes the wire with no role.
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

    /// The capture file's keys are the tokenspeed request's field names, so a
    /// capture on another wire is refused rather than misnamed.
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
        // The parsed configuration reads the directory it was given as the model.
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
        // A gRPC worker publishes as rank 0 on base + 2 * index.
        let grpc = cfg
            .kv_zmq_for(1, 0)
            .expect("publisher for a realistic engine");
        assert_eq!((grpc.port, grpc.dp_rank), (19_002, None));
        // A ZMQ rank publishes under the rank it advertises, not rank 0.
        let rank = cfg.kv_zmq_for(3, 2).expect("publisher for a ZMQ rank");
        assert_eq!((rank.port, rank.dp_rank), (19_006, Some(2)));
        assert!(
            Config::default().kv_zmq_for(0, 0).is_none(),
            "no publisher for a canned worker"
        );
    }

    #[test]
    fn a_worker_of_several_ranks_has_no_zmq_publisher() {
        let grpc = [
            "--grpc-base-port",
            "19000",
            "--grpc-count",
            "1",
            "--engine",
            "realistic",
            "--grpc-dp-size",
            "2",
        ];
        assert_eq!(
            parse(&grpc)
                .expect("ranks on the realistic engine")
                .grpc_dp_size,
            2
        );
        assert!(
            parse(&[&grpc[..], &["--kv-events-zmq-base-port", "19100"]].concat())
                .expect_err("no per-rank publisher ports")
                .contains("--grpc-dp-size above 1 does not publish")
        );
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

        // A recorder with no gRPC worker records nothing, and a recording
        // worker serves no request of its own to capture: both are refused.
        let http = ["--http-base-port", "9000", "--http-count", "1"];
        let refused = parse(&[&http[..], &upstream, &file].concat()).expect_err("no gRPC worker");
        assert!(refused.contains("needs --grpc-count"), "{refused}");
        let capture = ["--capture", "/tmp/generate.jsonl"];
        let refused = parse(&[&grpc[..], &upstream, &file, &capture].concat())
            .expect_err("a capture file beside the recorder");
        assert!(refused.contains("do not go together"), "{refused}");
    }

    /// The encode role is the three gRPC wires': it parses on the vLLM, the
    /// TokenSpeed and the SGLang wires (the default wire among them) and
    /// binds a bootstrap port when given one as a prefill worker does.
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

    /// `--encode-ms-per-item` prices the media of the encode role and the
    /// wait of a prefill worker on a wire whose engine waits for them: it is
    /// taken beside `--worker-type encode` and beside `--worker-type prefill`
    /// on the tokenspeed and sglang wires, 0 by default, and a nonzero value
    /// is refused for a prefill worker on the vllm wire and for a regular
    /// worker.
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
        // An HTTP prefill worker and a ZMQ rank answer at once: the cost
        // would be dropped, so it is refused there, beside gRPC workers too.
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

    /// `--prefill-engine true` is taken only where the process serves
    /// realistic gRPC workers in the prefill role and no ZMQ rank; such a
    /// worker then takes the overrides of a worker's engine and the shared
    /// tier, which the prefill role refuses without the flag.
    #[test]
    fn prefill_engine_is_a_realistic_grpc_prefill_workers_flag() {
        let grpc: &[&str] = &["--grpc-base-port", "19000", "--grpc-count", "1"];
        let http: &[&str] = &["--http-base-port", "18000", "--http-count", "1"];
        let realistic: &[&str] = &["--engine", "realistic"];
        let prefill: &[&str] = &["--worker-type", "prefill"];
        let on: &[&str] = &["--prefill-engine", "true"];
        let refused = |flags: &[&[&str]], why: &str| {
            let error = parse(&flags.concat()).expect_err(why);
            assert!(
                error.contains("--prefill-engine true needs"),
                "{why}: {error}"
            );
        };
        refused(&[grpc, prefill, on], "the canned engine");
        refused(&[grpc, realistic, on], "no worker type");
        refused(
            &[grpc, realistic, &["--worker-type", "decode"], on],
            "a decode worker",
        );
        refused(
            &[http, realistic, prefill, on],
            "HTTP workers alone in the prefill role",
        );
        refused(
            &[
                grpc,
                realistic,
                prefill,
                on,
                &["--zmq-count", "1", "--zmq-handshake", "ipc://unused"],
                &["--bootstrap-base-port", "8998"],
            ],
            "a ZMQ prefill rank",
        );
        let off = parse(&[grpc, &["--prefill-engine", "false"]].concat())
            .expect("false on a regular worker");
        assert!(!off.prefill_engine);
        let start = [grpc, realistic, prefill, on].concat();
        assert!(
            parse(&start)
                .expect("a realistic gRPC prefill worker")
                .prefill_engine
        );

        // A prefill worker on its engine runs passes: it takes the overrides
        // of a worker's engine and the shared tier, which the role refuses
        // without the flag.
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
        // The flag puts the gRPC workers on their engine, not an HTTP worker
        // of the same process.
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

    /// The prefill and decode roles are a process's HTTP workers' alone or
    /// its gRPC workers' and ZMQ ranks' together, the ranks' bootstrap ports
    /// numbered after the gRPC workers (a ZMQ prefill rank needs the base
    /// port); the encode role is the gRPC wire's alone.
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

    /// A ZMQ rank sends one message per token unless `--zmq-step-ms` gives
    /// it a step period.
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

    /// A lockstep group is several ranks syncing at one step period; the add
    /// hand-over delay is milliseconds and the ranks are independent without
    /// the flag.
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
}
