use std::{collections::HashMap, sync::Arc, time::Duration};

use async_trait::async_trait;
use tokio::sync::OnceCell;
use tracing::{debug, warn};
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use super::{
    data::{WorkerKind, WorkerRegistrationWorkflowData},
    host::{require_host, WorkflowHost},
    runtimes::{zmq_runtime, zmq_runtime_names, DEFAULT_RUNTIME},
    select::find_workers_by_url,
};
use crate::{
    connection::engine::EngineConnectionCache,
    health::resilience::resolve_resilience,
    identity::{
        basic::{
            merge_labels, BasicWorker, ConnectionMode, ExplicitCardFields, RuntimeType, Worker,
            ZmqRankDiscovery, CONTEXT_WINDOW_LABELS, WINDOW_LABELS,
        },
        builder::BasicWorkerBuilder,
        endpoint::Endpoint,
        metadata::{parse_bootstrap_port_label, DISAGGREGATION_BOOTSTRAP_PORT_LABEL},
        running_window::first_count,
    },
    jobs::WorkerRegistrationMode,
    labels::{has_control_character, SUPPORTS_VISION_LABEL},
    model_card::ModelCard,
    model_type::ModelType,
    registry::WorkerOrigin,
    worker::{ConstrainedDecoding, GrammarStart, HealthCheckConfig, WorkerSpec, WorkerType},
    UNKNOWN_MODEL_ID,
};

/// The id of the step that builds a local worker's objects.
pub const CREATE_LOCAL_WORKER_STEP: &str = "create_local_worker";

/// Builds a local registration's workers from the spec and what detection found.
pub struct CreateLocalWorkerStep;

#[async_trait]
impl<H: WorkflowHost> StepExecutor<WorkerRegistrationWorkflowData<H>> for CreateLocalWorkerStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerRegistrationWorkflowData<H>>,
    ) -> WorkflowResult<StepResult> {
        if context.data.worker_kind != Some(WorkerKind::Local) {
            return Ok(StepResult::Skip);
        }

        let (http_client_slot, http_request_base_url, pool_tls_policy_guard) =
            context.data.http_slot_target_with_guard("create_worker")?;
        let http2 = context.data.http2.unwrap_or(false);

        let config = &context.data.config;
        let host = require_host(context.data.host.as_ref())?;
        let registry = host.worker_registry();
        let settings = host.registration_settings();
        let connection_mode =
            context.data.connection_mode.as_ref().ok_or_else(|| {
                WorkflowError::ContextValueNotFound("connection_mode".to_string())
            })?;

        let create_only = context.data.registration_mode == WorkerRegistrationMode::CreateOnly;
        if create_only && registry.get_by_url(&config.url).is_some() {
            return Err(already_exists(&config.url));
        }

        // Validated before merging: a malformed override fails instead of discarding a
        // valid discovered port.
        validate_bootstrap_port_label(&config.labels, &config.url, "create_worker")?;

        // Labels from the spec take precedence over discovered labels.
        let mut labels = merge_labels(&context.data.discovered_labels, &config.labels);

        validate_constrained_decoding_label(&labels, &config.url, "create_worker")?;
        let (kv_connector, kv_role, kv_engine_id) = take_kv_transfer_metadata(config, &mut labels);

        let model_id = resolve_model_id(config, &labels);
        // A ZMQ worker reports no model before creation: when the spec and labels give no
        // identity, use the host's model path.
        let model_id = if model_id == UNKNOWN_MODEL_ID && *connection_mode == ConnectionMode::Zmq {
            settings
                .model_path
                .as_deref()
                .ok_or_else(|| WorkflowError::StepFailed {
                    step_id: StepId::new("create_worker"),
                    message: format!(
                        "ZMQ worker {} has no model identity: EngineCore does not report a \
                         served model name, so --model-path (or a model_id label) is required",
                        Endpoint::redacted_str(&config.url)
                    ),
                })?
        } else {
            model_id
        };

        let (worker_models, explicit_fields) =
            build_worker_models(model_id, config, &labels, &settings.model_aliases);
        let runtime_type = match context.data.detected_runtime_type.as_deref() {
            Some(s) => s.parse::<RuntimeType>().unwrap_or(config.runtime_type),
            None => config.runtime_type,
        };

        let runtime_type = if runtime_type.is_specified() {
            runtime_type
        } else {
            debug!(
                "Runtime type unresolved for {} after detection; defaulting to {DEFAULT_RUNTIME}",
                Endpoint::redacted_str(&config.url)
            );
            DEFAULT_RUNTIME
        };

        validate_overload_overrides(config).map_err(|message| WorkflowError::StepFailed {
            step_id: StepId::new("create_worker"),
            message,
        })?;

        validate_zmq_handshake_override(config, *connection_mode).map_err(|message| {
            WorkflowError::StepFailed {
                step_id: StepId::new("create_worker"),
                message,
            }
        })?;

        if *connection_mode == ConnectionMode::Zmq && zmq_runtime(runtime_type).is_none() {
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new("create_worker"),
                message: format!(
                    "ZMQ worker {} has unsupported runtime {}: only {} are supported over the \
                     ZMQ direct backend",
                    Endpoint::redacted_str(&config.url),
                    runtime_type,
                    zmq_runtime_names()
                ),
            });
        }

        validate_zmq_worker_type(
            *connection_mode,
            runtime_type,
            config.worker_type,
            &config.url,
        )?;

        let url = normalize_url(&config.url, *connection_mode);

        let (resolved_resilience, circuit_breaker) = resolve_resilience(
            &settings.retry,
            &settings.circuit_breaker,
            settings.retries_enabled,
            settings.circuit_breaker_enabled,
            &config.resilience,
        );

        let health_config = resolve_zmq_health_config(
            config.health.apply_to(&settings.health),
            *connection_mode,
            &url,
        );
        let health_endpoint = &settings.health_endpoint;

        let rank_aware = settings.dp_aware_for(config.worker_type);
        let discover_zmq = rank_aware
            && *connection_mode == ConnectionMode::Zmq
            && config.dp_size.is_none()
            && host.discovers_zmq_ranks();
        // The workers standing for this address: the plain one and the rank workers at
        // `{base}@{rank}`, which the base address checked above does not find.
        let standing = find_workers_by_url(registry, &url);
        if create_only && !standing.is_empty() {
            return Err(already_exists(&config.url));
        }

        let existing_group = standing.iter().find_map(|worker| {
            let basic = worker.as_any().downcast_ref::<BasicWorker>()?;
            match &basic.zmq_rank_discovery {
                group @ ZmqRankDiscovery::Expanded { .. } => Some((group, worker.dp_size()?)),
                _ => None,
            }
        });
        let width = if rank_aware {
            existing_group
                .filter(|_| discover_zmq)
                .map(|(_, size)| size)
                .or_else(|| context.data.dp_info.as_ref().map(|info| info.dp_size))
        } else {
            None
        };
        let dp_ranks = dp_rank_expansion(width);

        let mut spec = config.clone();
        spec.url.clone_from(&url);
        spec.dp_base_url = None;
        spec.dp_rank = None;
        spec.dp_size = match connection_mode {
            ConnectionMode::Zmq => config.dp_size,
            // The HTTP prefill token scheduler can pick a rank within a group.
            // Its bootstrap room must agree with the engine's reported width.
            ConnectionMode::Http if !rank_aware && config.worker_type == WorkerType::Prefill => {
                context.data.dp_info.as_ref().map(|info| info.dp_size)
            }
            _ => None,
        };
        spec.kv_connector = None;
        spec.kv_role = None;
        spec.kv_engine_id = None;
        let (overrides, defaults) = settings.overload_for(&spec);

        // The engines of a ZMQ group dial one socket set: its rank workers share a connection.
        let zmq_rank_connection = (*connection_mode == ConnectionMode::Zmq && dp_ranks.len() > 1)
            .then(|| Arc::new(EngineConnectionCache::new(OnceCell::new())));

        let workers: Vec<Arc<dyn Worker>> = dp_ranks
            .into_iter()
            .map(|dp| {
                let mut builder: BasicWorkerBuilder = BasicWorkerBuilder::from_spec(spec.clone())
                    .models(worker_models.clone())
                    .declared_models(&config.models)
                    .connection_mode(*connection_mode)
                    .engine_connector(host.engine_connector())
                    .runtime_type(runtime_type)
                    .circuit_breaker_config(circuit_breaker.clone())
                    .http_client_slot(Arc::clone(&http_client_slot))
                    .http2(http2)
                    .resilience(resolved_resilience.clone())
                    .health_config(health_config.clone())
                    .health_endpoint(health_endpoint)
                    .zmq_startup_timeout(Duration::from_secs(settings.zmq_startup_timeout_secs))
                    .zmq_request_timeout(zmq_request_timeout(&spec, settings.request_timeout_secs))
                    .overload(overrides)
                    .overload_defaults(defaults)
                    .labels(labels_for_rank(&labels, dp, &config.labels))
                    // A later refresh leaves every label in the spec as the operator set it.
                    .discovered_labels(
                        report_for_rank(&context.data.discovered_labels, dp, &labels)
                            .into_iter()
                            .filter(|(key, _)| !config.labels.contains_key(key))
                            .collect(),
                    );

                if let Some((rank, size)) = dp {
                    builder = builder.dp_config(rank, size);
                    if let Some((discovery, _)) = existing_group {
                        builder = builder.zmq_rank_discovery(discovery.clone());
                    }
                } else if discover_zmq {
                    builder = builder.zmq_rank_discovery(ZmqRankDiscovery::AwaitingHandshake);
                }
                if let Some(ref c) = kv_connector {
                    builder = builder.kv_connector(c);
                }
                if let Some(ref r) = kv_role {
                    builder = builder.kv_role(r);
                }
                if let Some(ref e) = kv_engine_id {
                    builder = builder.kv_engine_id(e);
                }
                if let Some(ref address) = config.zmq_handshake_address {
                    builder = builder.zmq_handshake_address(address.clone());
                }
                if let Some(ref req_base) = http_request_base_url {
                    builder = builder.http_request_base_url(req_base.clone());
                }
                if let Some(ref guard) = pool_tls_policy_guard {
                    builder = builder.http_client_policy_guard(guard.clone());
                }
                if let Some(ref slot) = zmq_rank_connection {
                    builder = builder.shared_engine_connection(Arc::clone(slot));
                }
                builder.explicit_card_fields.clone_from(&explicit_fields);
                builder = builder.connect_signal_tx(registry.connect_signal_sender());

                Arc::new(builder.build()) as Arc<dyn Worker>
            })
            .collect();

        // The registry step replaces a worker under its own address alone, so a registration of
        // another shape would leave a worker beside its own and the engine twice.
        let own: Vec<&Arc<dyn Worker>> = standing
            .iter()
            .filter(|stands| {
                registry
                    .get_id_by_url(stands.url())
                    .is_some_and(|id| registry.origin_of(&id) == Some(WorkerOrigin::Local))
            })
            .collect();
        let kept: Vec<&Arc<dyn Worker>> = own
            .iter()
            .copied()
            .filter(|stands| workers.iter().all(|built| built.url() != stands.url()))
            .collect();
        if let Some(first) = kept.iter().min_by_key(|stands| stands.url()) {
            let standing_ranks = own
                .iter()
                .filter(|stands| {
                    Endpoint::parse_with_rank(stands.url()).is_ok_and(|(_, rank)| rank.is_some())
                })
                .count();
            let stands = match (own.len() - standing_ranks, standing_ranks) {
                (1, 0) => "one worker".to_string(),
                (plain, 0) => format!("{plain} workers"),
                (0, 1) => "one rank worker".to_string(),
                (0, ranks) => format!("{ranks} rank workers"),
                (plain, ranks) => format!("{plain} plain and {ranks} rank workers"),
            };
            let built_ranks = workers
                .iter()
                .filter(|built| built.dp_rank().is_some())
                .count();
            let read = match built_ranks {
                0 => "no data-parallel ranks".to_string(),
                ranks => format!("{ranks} data-parallel ranks"),
            };
            let others = match kept.len() - 1 {
                0 => String::new(),
                more => format!(" and {more} more"),
            };
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new("create_worker"),
                message: format!(
                    "Worker {} stands as {stands} and this registration read {read}: it would \
                     leave {}{others} beside its own, so nothing is changed (remove what stands \
                     at the address to register it again)",
                    Endpoint::redacted_str(&config.url),
                    Endpoint::redacted_url(first.url()),
                ),
            });
        }

        if let Some(warning) = unnamed_grammar_start_warning(
            &url,
            *connection_mode,
            runtime_type,
            config.worker_type,
            &context.data.discovered_labels,
            &labels,
        ) {
            warn!("{warning}");
        }

        debug!(
            "Created {} worker(s) for {} ({:?}, {} labels)",
            workers.len(),
            Endpoint::redacted_str(&url),
            connection_mode,
            labels.len()
        );

        context.data.actual_workers = Some(workers);
        context.data.final_labels = labels;
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

/// Fails the `step` when a `disaggregation_bootstrap_port` label is not a port in 1..=65535 or
/// holds a control character.
pub fn validate_bootstrap_port_label(
    labels: &HashMap<String, String>,
    url: &str,
    step: &str,
) -> WorkflowResult<()> {
    let key = DISAGGREGATION_BOOTSTRAP_PORT_LABEL;
    let Some(value) = labels.get(key) else {
        return Ok(());
    };
    if has_control_character(value) {
        return Err(WorkflowError::StepFailed {
            step_id: StepId::new(step),
            message: format!(
                "Worker {}: {key} must not contain control characters",
                Endpoint::redacted_str(url)
            ),
        });
    }
    if parse_bootstrap_port_label(value).is_none() {
        return Err(WorkflowError::StepFailed {
            step_id: StepId::new(step),
            message: format!(
                "Worker {}: {key} must be a valid port in 1..=65535 (got {value:?})",
                Endpoint::redacted_str(url)
            ),
        });
    }
    Ok(())
}

/// Fails the `step` when a `constrained_decoding` label names no known policy or holds a control
/// character.
pub fn validate_constrained_decoding_label(
    labels: &HashMap<String, String>,
    url: &str,
    step: &str,
) -> WorkflowResult<()> {
    match labels.get(ConstrainedDecoding::LABEL) {
        Some(value) => {
            // The value may be the worker's own report and the unknown-policy refusal repeats it,
            // so a control character is refused first without naming the value.
            let policy = if has_control_character(value) {
                Err(format!(
                    "{} must not contain control characters",
                    ConstrainedDecoding::LABEL
                ))
            } else {
                ConstrainedDecoding::parse(value)
            };
            policy.map(drop).map_err(|why| WorkflowError::StepFailed {
                step_id: StepId::new(step),
                message: format!("Worker {}: {why}", Endpoint::redacted_str(url)),
            })
        }
        None => Ok(()),
    }
}

/// The warning, if any, for a generating gRPC-pipeline worker whose `constrained_decoding_start`
/// label is neither `first_token` nor `after_reasoning`.
pub fn unnamed_grammar_start_warning(
    url: &str,
    connection_mode: ConnectionMode,
    runtime_type: RuntimeType,
    worker_type: WorkerType,
    report: &HashMap<String, String>,
    labels: &HashMap<String, String>,
) -> Option<String> {
    let generates = matches!(worker_type, WorkerType::Regular | WorkerType::Decode);
    let carries_a_constraint = matches!(
        runtime_type,
        RuntimeType::Vllm | RuntimeType::Sglang | RuntimeType::Trtllm | RuntimeType::TokenSpeed
    );
    let start = GrammarStart::from_label(labels.get(GrammarStart::LABEL).map(String::as_str));
    let unread = matches!(connection_mode, ConnectionMode::Grpc) && report.is_empty();
    if !connection_mode.uses_grpc_pipeline()
        || !generates
        || !carries_a_constraint
        || unread
        || start != GrammarStart::Unknown
    {
        return None;
    }
    Some(format!(
        "Worker {} names no {} label ({} or {}): on a prompt that leaves the model inside its \
         thought, a forced tool call or a JSON answer is held to its JSON schema alone, which an \
         engine that starts a grammar at the first token applies before the model thinks; set \
         the label on the worker to shape the grammar for its engine",
        Endpoint::redacted_str(url),
        GrammarStart::LABEL,
        GrammarStart::FIRST_TOKEN,
        GrammarStart::AFTER_REASONING,
    ))
}

/// Reads an empty KV transfer value as unset (`None`).
pub fn kv_transfer_value(value: Option<String>) -> Option<String> {
    value.filter(|value| !value.is_empty())
}

fn take_kv_transfer_metadata(
    config: &WorkerSpec,
    labels: &mut HashMap<String, String>,
) -> (Option<String>, Option<String>, Option<String>) {
    let connector_label = kv_transfer_value(labels.remove("kv_connector"));
    let role_label = kv_transfer_value(labels.remove("kv_role"));
    let engine_id_label = kv_transfer_value(labels.remove("kv_engine_id"));
    (
        kv_transfer_value(config.kv_connector.clone()).or(connector_label),
        kv_transfer_value(config.kv_role.clone()).or(role_label),
        kv_transfer_value(config.kv_engine_id.clone()).or(engine_id_label),
    )
}

/// The canonical model ID: the spec's primary model card, else the worker's name or path labels,
/// else [`UNKNOWN_MODEL_ID`].
pub fn resolve_model_id<'a>(
    config: &'a WorkerSpec,
    labels: &'a HashMap<String, String>,
) -> &'a str {
    config
        .models
        .primary()
        .map(|model| model.id.as_str())
        .or_else(|| labels.get("served_model_name").map(String::as_str))
        .or_else(|| labels.get("model_id").map(String::as_str))
        .or_else(|| labels.get("model_path").map(String::as_str))
        .unwrap_or(UNKNOWN_MODEL_ID)
}

/// Upper bound on `LABEL_0..LABEL_{n-1}` entries synthesized from a `num_labels` label.
pub const MAX_SYNTHETIC_CLASS_LABELS: u32 = 4_096;

const WARN_WINDOW: u8 = 1;
const WARN_ID2LABEL: u8 = 2;
const WARN_NUM_LABELS: u8 = 4;

// Marks `family` logged; call only before a warning or a label-only check (`first_count`).
fn warn_once<'a>(warn: Option<&mut (&'a str, u8)>, family: u8) -> Option<&'a str> {
    let (worker, seen) = warn?;
    (*seen & family == 0).then(|| {
        *seen |= family;
        *worker
    })
}

/// The card a worker is registered with: the spec's card for `model_id` completed from the labels,
/// or one from the labels alone, plus the aliases `model_aliases` gives it.
pub fn build_model_card(
    model_id: &str,
    config: &WorkerSpec,
    labels: &HashMap<String, String>,
    model_aliases: &HashMap<String, String>,
) -> ModelCard {
    let name = config.redacted_url();
    let (own, mut warn) = (config.models.find(model_id), (name.as_str(), 0));
    build_model_card_inner(own, model_id, labels, model_aliases, Some(&mut warn), 1)
}

/// As [`build_model_card`], without logging skipped labels.
pub fn build_model_card_quiet(
    model_id: &str,
    config: &WorkerSpec,
    labels: &HashMap<String, String>,
    model_aliases: &HashMap<String, String>,
) -> ModelCard {
    let own = config.models.find(model_id);
    build_model_card_inner(own, model_id, labels, model_aliases, None, 1)
}

fn build_worker_models(
    model_id: &str,
    config: &WorkerSpec,
    labels: &HashMap<String, String>,
    model_aliases: &HashMap<String, String>,
) -> (crate::worker::WorkerModels, Vec<ExplicitCardFields>) {
    let (name, cards) = (config.redacted_url(), config.models.all());
    let matched = cards
        .iter()
        .position(|c| c.id == model_id)
        .or_else(|| cards.iter().position(|c| c.matches(model_id)));
    let primary = matched.map(|i| &cards[i]);
    let rest = cards
        .iter()
        .enumerate()
        .skip(1)
        .filter(|&(i, _)| Some(i) != matched);
    use ExplicitCardFields as F;
    let (count, mut warn) = (1 + rest.clone().count(), (name.as_str(), 0));
    let (models, explicit): (Vec<_>, Vec<_>) = std::iter::once((primary, model_id))
        .chain(rest.map(|(_, c)| (Some(c), c.id.as_str())))
        .map(|(own, id)| {
            let w = Some(&mut warn);
            let card = build_model_card_inner(own, id, labels, model_aliases, w, count);
            (card, own.map_or(F::empty(), F::from_operator_card))
        })
        .unzip();
    (models.into(), explicit)
}

fn build_model_card_inner(
    operator_card: Option<&ModelCard>,
    model_id: &str,
    labels: &HashMap<String, String>,
    model_aliases: &HashMap<String, String>,
    warn: Option<&mut (&str, u8)>,
    cards: usize,
) -> ModelCard {
    let mut card = card_from_labels(operator_card, model_id, labels, warn, cards);

    // Attach each new alias once. The map names an alias once, so only the card's own
    // aliases (searched here) can repeat one.
    let own = card.aliases.len();
    for (alias, canonical) in model_aliases {
        if canonical == &card.id && alias != &card.id && !card.aliases[..own].contains(alias) {
            card.aliases.push(alias.clone());
        }
    }

    card
}

/// Re-derives label-backed fields of a model card by value alone: any field matching
/// `labels_before` follows `labels_now`, even if set by hand. `id2label` and
/// `num_labels` follow together when both match `labels_before`, or when `card` and
/// `labels_before` have no mapping and `labels_now` supplies one. Use
/// [`card_for_worker_labels`] on a live worker; keeps `card.id`, returns changed names.
pub fn model_card_for_labels(
    card: &ModelCard,
    labels_before: &HashMap<String, String>,
    labels_now: &HashMap<String, String>,
) -> (ModelCard, Vec<&'static str>) {
    let empty = ExplicitCardFields::empty();
    card_for_labels(card, labels_before, labels_now, empty, 1)
}

fn card_for_labels(
    card: &ModelCard,
    labels_before: &HashMap<String, String>,
    labels_now: &HashMap<String, String>,
    explicit: ExplicitCardFields,
    cards: usize,
) -> (ModelCard, Vec<&'static str>) {
    use ExplicitCardFields as F;
    let before = card_from_labels(None, &card.id, labels_before, None, cards);
    let now = card_from_labels(None, &card.id, labels_now, None, cards);
    let mut next = card.clone();
    let mut changed = Vec::new();
    if explicit.contains(F::MODEL_TYPE) {
        let vision_before = has_vision_label(labels_before);
        let vision_now = has_vision_label(labels_now);
        if !explicit.contains(F::MODEL_VISION)
            && next.model_type.supports_vision() == vision_before
            && vision_before != vision_now
        {
            next.model_type.set(ModelType::VISION, vision_now);
            changed.push("model_type");
        }
    } else if next.model_type == before.model_type && next.model_type != now.model_type {
        next.model_type = now.model_type;
        changed.push("model_type");
    }
    macro_rules! follow {
        ($($field:ident => $flag:ident),+ $(,)?) => {$(
            if !explicit.contains(F::$flag) && next.$field == before.$field && next.$field != now.$field {
                next.$field = now.$field;
                changed.push(stringify!($field));
            }
        )+};
    }
    follow!(
        hf_model_type => HF_MODEL_TYPE,
        architectures => ARCHITECTURES,
    );
    if explicit.contains(F::NUM_LABELS) {
        if !explicit.contains(F::ID2LABEL) {
            let before_id2label =
                compatible_id2label(labels_before, next.num_labels).unwrap_or_default();
            let now_id2label = compatible_id2label(labels_now, next.num_labels).unwrap_or_default();
            if next.id2label == before_id2label && next.id2label != now_id2label {
                next.id2label = now_id2label;
                changed.push("id2label");
            }
        }
    } else if !explicit.contains(F::ID2LABEL) {
        let class_follows = (next.id2label == before.id2label
            && next.num_labels == before.num_labels)
            || (next.id2label.is_empty() && before.id2label.is_empty() && !now.id2label.is_empty());
        if class_follows {
            if next.id2label != now.id2label {
                next.id2label = now.id2label;
                changed.push("id2label");
            }
            if next.num_labels != now.num_labels {
                next.num_labels = now.num_labels;
                changed.push("num_labels");
            }
        }
    } else {
        follow!(num_labels => NUM_LABELS);
    }
    follow!(
        context_length => CONTEXT_LENGTH,
        tokenizer_path => TOKENIZER_PATH,
        tool_parser => TOOL_PARSER,
        reasoning_parser => REASONING_PARSER,
    );
    (next, changed)
}

/// `hf_model_type` stated on the spec card for `model_id`, ignoring label-filled copies.
pub fn explicit_hf_model_type<'a>(worker: &'a dyn Worker, model_id: &str) -> Option<&'a str> {
    let meta = worker.metadata();
    let (cards, card) = (meta.spec.models.all(), meta.find_model(model_id)?);
    let stated = card.hf_model_type.as_deref()?;
    let (base, addr) = (cards.as_ptr().addr(), std::ptr::from_ref(card).addr());
    let i = addr.checked_sub(base)? / size_of::<ModelCard>();
    let basic = worker.as_any().downcast_ref::<BasicWorker>();
    basic
        .is_none_or(|w| {
            w.explicit_card_fields.len() != cards.len()
                || (cards.get(i).is_some_and(|c| std::ptr::eq(c, card))
                    && w.explicit_card_fields[i].contains(ExplicitCardFields::HF_MODEL_TYPE))
        })
        .then_some(stated)
}

/// As [`model_card_for_labels`], keeping fields from the operator's card at `index`.
pub fn card_for_worker_labels(
    worker: &dyn Worker,
    index: usize,
    card: &ModelCard,
    before: &HashMap<String, String>,
    now: &HashMap<String, String>,
) -> (ModelCard, Vec<&'static str>) {
    let cards = worker.metadata().spec.models.all();
    let explicit = worker
        .as_any()
        .downcast_ref::<BasicWorker>()
        .filter(|_| cards.get(index).is_some_and(|own| own.id == card.id))
        .and_then(|w| w.explicit_card_fields.get(index).copied())
        .unwrap_or_else(ExplicitCardFields::empty);
    card_for_labels(card, before, now, explicit, cards.len())
}

fn has_vision_label(labels: &HashMap<String, String>) -> bool {
    labels
        .get(SUPPORTS_VISION_LABEL)
        .or_else(|| labels.get("has_image_understanding"))
        .is_some_and(|s| s == "true")
}

fn parse_id2label_json(json: &str) -> Option<HashMap<u32, String>> {
    let map = serde_json::from_str::<HashMap<String, String>>(json).ok()?;
    let id2label: HashMap<u32, String> = map
        .into_iter()
        .filter_map(|(k, v)| k.parse::<u32>().ok().map(|i| (i, v)))
        .collect();
    (!id2label.is_empty()).then_some(id2label)
}

fn compatible_id2label(
    labels: &HashMap<String, String>,
    num_labels: u32,
) -> Option<HashMap<u32, String>> {
    let json = labels.get("id2label_json").filter(|s| !s.is_empty())?;
    let id2label = parse_id2label_json(json)?;
    (u32::try_from(id2label.len()) == Ok(num_labels) && id2label.keys().all(|&i| i < num_labels))
        .then_some(id2label)
}

/// `operator_card` completed from the labels, or a card from the labels alone.
fn card_from_labels(
    operator_card: Option<&ModelCard>,
    model_id: &str,
    labels: &HashMap<String, String>,
    mut warn: Option<&mut (&str, u8)>,
    cards: usize,
) -> ModelCard {
    let user_provided = operator_card.is_some();
    let mut card = operator_card
        .cloned()
        .unwrap_or_else(|| ModelCard::new(model_id));

    if card.hf_model_type.is_none() {
        card.hf_model_type = labels.get("model_type").cloned();
    }
    if let Some(archs_json) = labels.get("architectures") {
        if card.architectures.is_empty() {
            if let Ok(archs) = serde_json::from_str::<Vec<String>>(archs_json) {
                card = card.with_architectures(archs);
            }
        }
    }

    if !card.id2label.is_empty() {
        if card.num_labels == 0 {
            card.num_labels = u32::try_from(card.id2label.len()).unwrap_or(u32::MAX);
        }
    } else if card.num_labels > 0 {
        if let Some(id2label) = compatible_id2label(labels, card.num_labels) {
            card.id2label = id2label;
        } else if let Some((worker, _)) = warn
            .as_deref()
            .filter(|_| labels.get("id2label_json").is_some_and(|s| !s.is_empty()))
        {
            warn!(
                %worker,
                num_labels = card.num_labels,
                model = %card.id,
                "skipped an id2label_json label that does not name classes 0..num_labels"
            );
        }
    } else if let Some(id2label) = class_labels(labels, warn.as_deref_mut(), cards) {
        card = card.with_id2label(id2label);
    }

    if card.context_length.is_none() {
        card.context_length =
            first_count(labels, &CONTEXT_WINDOW_LABELS, warn_once(warn, WARN_WINDOW));
    }

    if card.tokenizer_path.is_none() {
        card.tokenizer_path = labels
            .get("tokenizer_path")
            .filter(|s| !s.is_empty())
            .cloned();
    }

    if card.tool_parser.is_none() {
        card.tool_parser = labels.get("tool_parser").filter(|s| !s.is_empty()).cloned();
    }
    if card.reasoning_parser.is_none() {
        card.reasoning_parser = labels
            .get("reasoning_parser")
            .filter(|s| !s.is_empty())
            .cloned();
    }

    let has_vision = has_vision_label(labels);

    let non_generation = !user_provided
        && (labels.get("is_embedding").is_some_and(|s| s == "true")
            || labels.get("is_generation").is_some_and(|s| s == "false"));
    if non_generation {
        card.model_type = infer_non_generation_type(labels);
    } else if has_vision {
        card.model_type |= ModelType::VISION;
    }

    card
}

fn class_labels(
    labels: &HashMap<String, String>,
    mut warn: Option<&mut (&str, u8)>,
    cards: usize,
) -> Option<HashMap<u32, String>> {
    if let Some(json) = labels.get("id2label_json").filter(|s| !s.is_empty()) {
        if let Some(id2label) = parse_id2label_json(json) {
            return Some(id2label);
        }
        let worker = warn_once(warn.as_deref_mut(), WARN_ID2LABEL);
        warn_skipped_class_label(worker, "id2label_json", json);
    }
    let raw = labels.get("num_labels").filter(|s| !s.is_empty())?;
    if let Some(n) = raw
        .parse::<u32>()
        .ok()
        .filter(|&n| n > 0 && n <= MAX_SYNTHETIC_CLASS_LABELS)
    {
        if u64::from(n).saturating_mul(cards.max(1) as u64) <= u64::from(MAX_SYNTHETIC_CLASS_LABELS)
        {
            return Some((0..n).map(|i| (i, format!("LABEL_{i}"))).collect());
        }
        if let Some(worker) = warn_once(warn, WARN_NUM_LABELS) {
            warn!(%worker, num_labels = n, cards, "num_labels exceeds worker synthetic class-label budget; leaving classes unnamed");
        }
        return None;
    }
    warn_skipped_class_label(warn_once(warn, WARN_NUM_LABELS), "num_labels", raw);
    None
}

fn warn_skipped_class_label(worker: Option<&str>, label: &str, value: &str) {
    if let Some(worker) = worker {
        warn!(
            %worker,
            %label,
            value = %value.chars().take(32).collect::<String>(),
            bytes = value.len(),
            "skipped an unusable class label"
        );
    }
}

fn infer_non_generation_type(labels: &HashMap<String, String>) -> ModelType {
    if let Some(archs_json) = labels.get("architectures") {
        if let Ok(archs) = serde_json::from_str::<Vec<String>>(archs_json) {
            let joined = archs.join(" ").to_lowercase();
            if joined.contains("rerank") || joined.contains("crossencoder") {
                return ModelType::RERANK;
            }
        }
    }
    if let Some(mt) = labels.get("model_type") {
        if mt.to_lowercase().contains("rerank") {
            return ModelType::RERANK;
        }
    }
    ModelType::EMBEDDINGS
}

fn validate_overload_overrides(config: &WorkerSpec) -> Result<(), String> {
    if config.overload.waiting_requests == Some(0) {
        return Err(format!(
            "worker {} sets overload.waiting_requests to 0: Must be >= 1 \
             (0 would mark every worker overloaded)",
            Endpoint::redacted_str(&config.url)
        ));
    }
    if let Some(threshold) = config.overload.token_usage {
        if !threshold.is_finite() || threshold <= 0.0 || threshold > 1.0 {
            return Err(format!(
                "worker {} sets overload.token_usage to {threshold}: Must be a \
                 fraction in (0.0, 1.0]",
                Endpoint::redacted_str(&config.url)
            ));
        }
    }
    Ok(())
}

fn zmq_request_timeout(spec: &WorkerSpec, request_timeout_secs: u64) -> Duration {
    Duration::from_secs(spec.http_pool.timeout_secs.unwrap_or(request_timeout_secs))
}

fn validate_zmq_handshake_override(
    config: &WorkerSpec,
    connection_mode: ConnectionMode,
) -> Result<(), String> {
    if config.zmq_handshake_address.is_some() && connection_mode != ConnectionMode::Zmq {
        return Err(format!(
            "worker {} sets zmq_handshake_address but its connection mode is \
             {connection_mode:?}: the field is only meaningful for ZMQ workers",
            Endpoint::redacted_str(&config.url)
        ));
    }
    Ok(())
}

fn resolve_zmq_health_config(
    health_config: HealthCheckConfig,
    connection_mode: ConnectionMode,
    url: &str,
) -> HealthCheckConfig {
    if connection_mode != ConnectionMode::Zmq || !health_config.disable_health_check {
        return health_config;
    }
    warn!(
        "Ignoring disabled health checks for ZMQ worker {}: the ZMQ probe is a local liveness \
         check and the only path that reconnects a restarted engine, so it stays enabled",
        Endpoint::redacted_str(url)
    );
    HealthCheckConfig {
        disable_health_check: false,
        ..health_config
    }
}

fn normalize_url(url: &str, connection_mode: ConnectionMode) -> String {
    if url.starts_with("http://")
        || url.starts_with("https://")
        || url.starts_with("grpc://")
        || url.starts_with("grpcs://")
        || url.starts_with("ipc://")
        || url.starts_with("tcp://")
    {
        url.to_string()
    } else {
        match connection_mode {
            ConnectionMode::Http => format!("http://{url}"),
            ConnectionMode::Grpc => format!("grpc://{url}"),
            ConnectionMode::Zmq => format!("ipc://{url}"),
        }
    }
}

fn validate_zmq_worker_type(
    connection_mode: ConnectionMode,
    runtime_type: RuntimeType,
    worker_type: WorkerType,
    url: &str,
) -> Result<(), WorkflowError> {
    if connection_mode != ConnectionMode::Zmq {
        return Ok(());
    }
    let reason = match worker_type {
        WorkerType::Regular => return Ok(()),
        _ if zmq_runtime(runtime_type).is_some_and(|row| row.supports_disaggregation) => {
            return Ok(())
        }
        WorkerType::Prefill | WorkerType::Decode => format!(
            "the {runtime_type} direct-ZMQ backend carries no KV-transfer metadata, so \
             prefill/decode disaggregation requires a gRPC worker or a TokenSpeed engine"
        ),
        WorkerType::Encode => format!(
            "the {runtime_type} direct-ZMQ backend has no encode path, so encode \
             disaggregation requires a gRPC worker or a TokenSpeed encode server"
        ),
    };
    Err(WorkflowError::StepFailed {
        step_id: StepId::new("create_worker"),
        message: format!(
            "ZMQ worker {} cannot serve worker type {worker_type}: {reason}",
            Endpoint::redacted_str(url)
        ),
    })
}

/// The labels of DP rank `dp`, each discovered window divided by the attention-DP width when the
/// engine splits its window across ranks.
pub fn labels_for_rank(
    labels: &HashMap<String, String>,
    dp: Option<(usize, usize)>,
    set_by_hand: &HashMap<String, String>,
) -> HashMap<String, String> {
    let mut labels = labels.clone();
    let Some((_, size)) = dp.filter(|(_, size)| *size > 1) else {
        return labels;
    };
    let Some(width) = attention_dp_width(&labels, size) else {
        return labels;
    };
    // A hand-set window is the worker's only window (the merge dropped the
    // discovered one): nothing to share.
    if WINDOW_LABELS
        .iter()
        .any(|key| set_by_hand.contains_key(*key))
    {
        return labels;
    }
    for key in WINDOW_LABELS {
        let Some(window) = labels
            .get(key)
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|window| *window > 0)
        else {
            continue;
        };
        let share = (window / width).max(1);
        labels.insert(key.to_string(), share.to_string());
    }
    labels
}

/// The DP rank's share of the discovered `report`, its windows divided by the attention-DP width
/// that `width_source` gives.
pub fn report_for_rank(
    report: &HashMap<String, String>,
    dp: Option<(usize, usize)>,
    width_source: &HashMap<String, String>,
) -> HashMap<String, String> {
    let mut sized = report.clone();
    for key in DP_WIDTH_LABELS {
        match width_source.get(key) {
            Some(value) => sized.insert(key.to_string(), value.clone()),
            None => sized.remove(key),
        };
    }
    let mut mapped = labels_for_rank(&sized, dp, &HashMap::new());
    for key in DP_WIDTH_LABELS {
        match report.get(key) {
            Some(value) => mapped.insert(key.to_string(), value.clone()),
            None => mapped.remove(key),
        };
    }
    mapped
}

/// The labels that size a rank's share of the engine's window (`attention_dp_width`).
pub const DP_WIDTH_LABELS: [&str; 2] = ["attn_dp_size", "enable_dp_attention"];

fn attention_dp_width(labels: &HashMap<String, String>, size: usize) -> Option<u64> {
    let resolved = labels
        .get("attn_dp_size")
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|width| *width > 1);
    if resolved.is_some() {
        return resolved;
    }
    labels
        .get("enable_dp_attention")
        .is_some_and(|value| value == "true")
        .then_some(size as u64)
}

fn already_exists(url: &str) -> WorkflowError {
    WorkflowError::StepFailed {
        step_id: StepId::new("create_worker"),
        message: format!("Worker {} already exists", Endpoint::redacted_str(url)),
    }
}

/// A width-1 advertisement registers a plain worker: pinning rank 0 anyway alters engine-side
/// scheduling.
fn dp_rank_expansion(size: Option<usize>) -> Vec<Option<(usize, usize)>> {
    match size {
        Some(size) if size > 1 => (0..size).map(|rank| Some((rank, size))).collect(),
        _ => vec![None],
    }
}

#[cfg(test)]
mod tests;
