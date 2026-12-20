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
            merge_labels, BasicWorker, ConnectionMode, RuntimeType, Worker, ZmqRankDiscovery,
            CONTEXT_WINDOW_LABELS, MODEL_MAX_MODEL_LENS_LABEL, WINDOW_LABELS,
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
        validate_reserved_model_limits_label(&config.labels, &config.url, "create_worker")?;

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

        let model_cards = build_model_cards(model_id, *connection_mode, config, &labels, settings);
        let filtered_model_limits = labels
            .remove(MODEL_MAX_MODEL_LENS_LABEL)
            .and_then(|raw| filter_model_limits_label(&raw, model_cards.all()));
        let operator_cards: Option<Arc<[ModelCard]>> =
            (!config.models.is_wildcard()).then(|| Arc::from(config.models.all()));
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
                    .models(model_cards.clone())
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
                    .discovered_labels({
                        let mut discovered: HashMap<String, String> =
                            report_for_rank(&context.data.discovered_labels, dp, &labels)
                                .into_iter()
                                .filter(|(key, _)| {
                                    !config.labels.contains_key(key)
                                        && key != MODEL_MAX_MODEL_LENS_LABEL
                                })
                                .collect();
                        if let Some(ref limits) = filtered_model_limits {
                            discovered
                                .insert(MODEL_MAX_MODEL_LENS_LABEL.to_string(), limits.clone());
                        }
                        discovered
                    });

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
                builder.operator_cards.clone_from(&operator_cards);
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

/// Fails the `step` when operator labels contain the discovery-only model-limits label.
pub fn validate_reserved_model_limits_label(
    labels: &HashMap<String, String>,
    url: &str,
    step: &str,
) -> WorkflowResult<()> {
    if labels.contains_key(MODEL_MAX_MODEL_LENS_LABEL) {
        return Err(WorkflowError::StepFailed {
            step_id: StepId::new(step),
            message: format!(
                "Worker {}: {MODEL_MAX_MODEL_LENS_LABEL} is reserved for worker discovery",
                Endpoint::redacted_str(url)
            ),
        });
    }
    Ok(())
}

/// Retains only entries of `raw` for `installed` model IDs, keeping a sentinel when the full
/// discovery response was incomplete or reported differing limits.
pub fn filter_model_limits_label(raw: &str, installed: &[ModelCard]) -> Option<String> {
    let parsed: HashMap<String, u64> = serde_json::from_str(raw).ok()?;
    let mut all_vals = parsed.values().copied().filter(|&n| n > 0);
    let first = all_vals.next()?;
    let all_equal = !parsed.contains_key("") && all_vals.all(|n| n == first);
    let mut kept = std::collections::BTreeMap::new();
    for card in installed {
        if let Some(&len) = parsed.get(&card.id).filter(|&&n| n > 0) {
            kept.insert(card.id.as_str(), len);
        }
    }
    if !all_equal {
        let mut vals = kept.values().copied();
        let kept_equal = vals
            .next()
            .is_none_or(|first_kept| vals.all(|n| n == first_kept));
        if kept_equal {
            kept.insert("", 0);
        }
    }
    if kept.is_empty() {
        return None;
    }
    serde_json::to_string(&kept).ok()
}

/// One model card for a worker: the spec's card for `model_id` completed from the labels, or one
/// from the labels alone, plus the aliases `model_aliases` gives it.
pub fn build_model_card(
    model_id: &str,
    config: &WorkerSpec,
    labels: &HashMap<String, String>,
    model_aliases: &HashMap<String, String>,
) -> ModelCard {
    build_model_card_with_fallback(
        model_id,
        config,
        labels,
        model_aliases,
        config.models.all().len() <= 1,
    )
}

fn build_model_card_with_fallback(
    model_id: &str,
    config: &WorkerSpec,
    labels: &HashMap<String, String>,
    model_aliases: &HashMap<String, String>,
    allow_first_model_fallback: bool,
) -> ModelCard {
    let name = config.redacted_url();
    let mut card = card_from_labels(
        config.models.find(model_id),
        model_id,
        labels,
        Some(&name),
        allow_first_model_fallback,
    );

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

fn build_model_cards(
    model_id: &str,
    connection_mode: ConnectionMode,
    config: &WorkerSpec,
    labels: &HashMap<String, String>,
    settings: &crate::settings::RegistrationSettings,
) -> crate::worker::WorkerModels {
    let configured = config.models.all();
    let primary_id = config
        .models
        .find(model_id)
        .map_or(model_id, |card| card.id.as_str());
    let mut seen = std::collections::HashSet::with_capacity(configured.len().saturating_sub(1));
    let secondary_ids: Vec<&str> = if configured.len() > 1 {
        configured[1..]
            .iter()
            .filter(|c| c.id != primary_id && seen.insert(c.id.as_str()))
            .map(|c| c.id.as_str())
            .collect()
    } else {
        Vec::new()
    };
    let aliases = &settings.model_aliases;
    if connection_mode.uses_grpc_pipeline() {
        if !secondary_ids.is_empty() {
            warn!(
                worker = %Endpoint::redacted_str(&config.url),
                ?connection_mode,
                dropped = ?secondary_ids,
                "Dropping secondary model cards on gRPC/ZMQ local worker until multi-model tokenizer autoload is supported"
            );
        }
        let primary = build_model_card_with_fallback(model_id, config, labels, aliases, true);
        return crate::worker::WorkerModels::Single(Box::new(primary));
    }

    let allow_first_model_fallback = secondary_ids.is_empty();
    let primary = build_model_card_with_fallback(
        model_id,
        config,
        labels,
        aliases,
        allow_first_model_fallback,
    );
    if secondary_ids.is_empty() {
        return crate::worker::WorkerModels::Single(Box::new(primary));
    }
    let mut cards = Vec::with_capacity(1 + secondary_ids.len());
    cards.push(primary);
    cards.extend(
        secondary_ids
            .into_iter()
            .map(|id| build_model_card_with_fallback(id, config, labels, aliases, false)),
    );
    cards.into()
}

/// Re-derives label-backed fields of a model card by value alone: any field
/// matching `labels_before` follows `labels_now`, even if set by hand. Call
/// [`card_for_worker_labels`] on a live worker to keep operator-card overrides.
/// Keeps `card.id` and returns the names of the fields that changed.
pub fn model_card_for_labels(
    card: &ModelCard,
    labels_before: &HashMap<String, String>,
    labels_now: &HashMap<String, String>,
) -> (ModelCard, Vec<&'static str>) {
    diff_card_for_labels(card, None, true, labels_before, labels_now)
}

fn diff_card_for_labels(
    card: &ModelCard,
    operator_card: Option<&ModelCard>,
    allow_first_model_fallback: bool,
    labels_before: &HashMap<String, String>,
    labels_now: &HashMap<String, String>,
) -> (ModelCard, Vec<&'static str>) {
    let before = card_from_labels(
        operator_card,
        &card.id,
        labels_before,
        None,
        allow_first_model_fallback,
    );
    let now = card_from_labels(
        operator_card,
        &card.id,
        labels_now,
        None,
        allow_first_model_fallback,
    );
    let mut next = card.clone();
    let mut changed = Vec::new();
    macro_rules! follow {
        ($($field:ident),+ $(,)?) => {$(
            if next.$field == before.$field && next.$field != now.$field {
                next.$field = now.$field;
                changed.push(stringify!($field));
            }
        )+};
    }
    follow!(
        model_type,
        hf_model_type,
        architectures,
        id2label,
        num_labels,
        context_length,
        tokenizer_path,
        tool_parser,
        reasoning_parser,
    );
    (next, changed)
}

/// As [`model_card_for_labels`], keeping fields registration took from the operator's card.
pub fn card_for_worker_labels(
    worker: &dyn Worker,
    card: &ModelCard,
    before: &HashMap<String, String>,
    now: &HashMap<String, String>,
) -> (ModelCard, Vec<&'static str>) {
    let own = worker
        .as_any()
        .downcast_ref::<BasicWorker>()
        .and_then(|w| w.operator_cards.as_deref())
        .and_then(|cards| cards.iter().find(|own| own.id == card.id));
    let allow_first_model_fallback = worker.metadata().spec.models.all().len() <= 1;
    diff_card_for_labels(card, own, allow_first_model_fallback, before, now)
}

/// `operator_card` completed from the labels, or a card from the labels alone.
fn card_from_labels(
    operator_card: Option<&ModelCard>,
    model_id: &str,
    labels: &HashMap<String, String>,
    worker: Option<&str>,
    allow_first_model_fallback: bool,
) -> ModelCard {
    let user_provided = operator_card.is_some();
    let mut card = operator_card
        .cloned()
        .unwrap_or_else(|| ModelCard::new(model_id));

    if let Some(mt) = labels.get("model_type") {
        card = card.with_hf_model_type(mt.clone());
    }
    if let Some(archs_json) = labels.get("architectures") {
        if let Ok(archs) = serde_json::from_str::<Vec<String>>(archs_json) {
            card = card.with_architectures(archs);
        }
    }

    if let Some(json) = labels.get("id2label_json").filter(|s| !s.is_empty()) {
        if let Ok(map) = serde_json::from_str::<HashMap<String, String>>(json) {
            let id2label: HashMap<u32, String> = map
                .into_iter()
                .filter_map(|(k, v)| k.parse::<u32>().ok().map(|i| (i, v)))
                .collect();
            if !id2label.is_empty() {
                card = card.with_id2label(id2label);
            }
        }
    } else if let Some(n) = labels
        .get("num_labels")
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&n| n > 0)
    {
        if card.id2label.is_empty() {
            let id2label: HashMap<u32, String> =
                (0..n).map(|i| (i, format!("LABEL_{i}"))).collect();
            card = card.with_id2label(id2label);
        } else if card.num_labels == 0 {
            card.num_labels = n;
        }
    }

    if card.context_length.is_none() {
        card.context_length =
            context_length_for_card(labels, &card.id, allow_first_model_fallback, worker);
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

    let has_vision = labels
        .get(SUPPORTS_VISION_LABEL)
        .or_else(|| labels.get("has_image_understanding"))
        .map(|s| s == "true")
        .unwrap_or(false);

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

fn context_length_for_card(
    labels: &HashMap<String, String>,
    model_id: &str,
    allow_first_model_fallback: bool,
    worker: Option<&str>,
) -> Option<u32> {
    let per_model = labels
        .get(MODEL_MAX_MODEL_LENS_LABEL)
        .and_then(|raw| serde_json::from_str::<HashMap<String, u64>>(raw).ok());
    let Some(per_model) = per_model else {
        return first_count(labels, &CONTEXT_WINDOW_LABELS, worker);
    };
    let one_limit = !per_model.contains_key("") && {
        let mut vals = per_model.values();
        vals.next().is_some_and(|first| vals.all(|n| n == first))
    };
    let pos = CONTEXT_WINDOW_LABELS
        .iter()
        .position(|&k| k == "max_model_len")
        .unwrap_or(CONTEXT_WINDOW_LABELS.len());
    if let Some(limit) = first_count(labels, &CONTEXT_WINDOW_LABELS[..pos], worker) {
        return Some(limit);
    }
    if let Some(len) = per_model
        .get(model_id)
        .and_then(|&n| u32::try_from(n).ok())
        .filter(|&n| n > 0)
    {
        return Some(len);
    }
    if allow_first_model_fallback || one_limit {
        return first_count(labels, &CONTEXT_WINDOW_LABELS[pos..], worker);
    }
    first_count(
        labels,
        &CONTEXT_WINDOW_LABELS[(pos + 1).min(CONTEXT_WINDOW_LABELS.len())..],
        worker,
    )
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
