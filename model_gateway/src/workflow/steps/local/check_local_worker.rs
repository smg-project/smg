use std::{collections::HashSet, sync::Arc};

use async_trait::async_trait;
use openai_protocol::{model_card::ModelCard, worker::MmProcessingMode};
use smg_worker::{
    identity::{
        basic::{ConnectionMode, Worker},
        endpoint::Endpoint,
        metadata::join_base,
    },
    workflow::{require_host, WorkerKind},
};
use symphony::formats::{is_deepseek_v4_1_card, Table};
use tracing::{info, warn};
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use crate::{
    admin::worker_service::{control_character_refusal, logged_strings},
    app_context::AppContext,
    config::RouterConfig,
    routers::{
        common::snapshot::WorkerRegistry,
        grpc::{
            multimodal::{
                mm_settings, pool_processes_media_refs, registration_lacks_media_processing,
            },
            regular::symphony::{
                check_names, labels_select_nothing, read_over_by_the_mark,
                set_aside_by_the_registry, table_label_read, tables_by_alias, ByAlias,
            },
            utils::{ModelNames, Names, ParserResolver},
            zmq_client::zmq_handshake_address,
        },
    },
    workflow::data::WorkerWorkflowData,
};

pub(crate) const CHECK_LOCAL_WORKER_STEP: &str = "check_local_worker";

/// Checks precede registry insertion, so concurrent registrations may each log the
/// parser or alias diagnostic for a model's first worker.
pub struct CheckLocalWorkerStep;

#[async_trait]
impl StepExecutor<WorkerWorkflowData> for CheckLocalWorkerStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        if context.data.worker_kind != Some(WorkerKind::Local) {
            return Ok(StepResult::Skip);
        }

        let app_context = require_host(context.data.host.as_ref())?;
        let workers = context.data.actual_workers.as_deref().unwrap_or_default();
        let first = workers
            .first()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("workers".to_string()))?;
        // Creation gives every rank the same card.
        let model_card = first
            .models()
            .into_iter()
            .next()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("model_card".to_string()))?;
        let config = &context.data.config;
        let connection_mode = first.connection_mode();

        validate_parser_overrides(&model_card, &config.url).map_err(|message| {
            WorkflowError::StepFailed {
                step_id: StepId::new("create_worker"),
                message,
            }
        })?;

        warn_on_conflicting_parser_overrides(
            &model_card,
            &config.url,
            &app_context.worker_registry,
        );

        let flags = parser_flags(&app_context.router_config);
        if let Some(message) = registry_reads_over_the_flags(
            &model_card,
            &config.url,
            &flags,
            &app_context.worker_registry,
        ) {
            warn!(model = %model_card.id, worker = %Endpoint::redacted_str(&config.url), "{message}");
        }
        if let Some(message) = mark_reads_over_the_names(
            &model_card,
            &config.url,
            *connection_mode,
            &flags,
            &app_context.worker_registry,
        ) {
            warn!(model = %model_card.id, worker = %Endpoint::redacted_str(&config.url), "{message}");
        }
        if let Some((read, set_aside)) = read_by_an_alias(
            &model_card,
            *connection_mode,
            &flags,
            &app_context.by_alias,
            &app_context.worker_registry,
        ) {
            info!(model = %model_card.id, "{read}");
            if let Some(set_aside) = set_aside {
                warn!(model = %model_card.id, "{set_aside}");
            }
        }

        validate_zmq_handshake_address(
            &app_context.worker_registry,
            first.metadata().base_url(),
            first.metadata().spec.zmq_handshake_address.as_deref(),
            *connection_mode,
        )
        .map_err(|message| WorkflowError::StepFailed {
            step_id: StepId::new("create_worker"),
            message,
        })?;

        warn_if_read_as_plain_text(app_context, None, first.as_ref(), &mut HashSet::new());
        // Publish the table's counters only after the worker is registered.
        context.data.host_notes.symphony_table =
            symphony_table_of(&model_card, *connection_mode, &flags, &app_context.by_alias);

        if mm_settings().processing.value == MmProcessingMode::Worker {
            warn_about_media_processing(workers, &app_context.worker_registry);
        }

        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

/// Under `--mm-processing worker`, warn without refusing registration. Skip models with a
/// registered or incoming encode worker because that pipeline rejects media references.
/// Forwarded references go to a capable peer. Until one registers, `/readiness` names the model
/// and forwarding fails with `no_media_ref_capable_worker`. The warned worker may serve requests
/// with per-item hints via the router unless all the model's media processors apply those hints.
fn warn_about_media_processing(workers: &[Arc<dyn Worker>], registry: &WorkerRegistry) {
    for worker in workers {
        let registered = registry.get_by_model(worker.model_id());
        let pool = || {
            workers
                .iter()
                .chain(registered.iter())
                .filter(|other| other.model_id() == worker.model_id())
        };
        if !registration_lacks_media_processing(worker.as_ref(), pool()) {
            continue;
        }
        let consequence = if pool_processes_media_refs(pool()) {
            "other workers of the model process them"
        } else {
            "the model's requests that forward media references are refused until a \
             worker of it processes them"
        };
        warn!(
            url = %worker.redacted_url(),
            model = %worker.model_id(),
            "worker reports a vision encoder but no worker-side media processor (no \
             mm_processor label): under --mm-processing worker it receives no media \
             references; {consequence}"
        );
    }
}

/// Warn at registration because only one of the conflicting formats parses correctly.
pub(super) fn warn_on_conflicting_parser_overrides(
    card: &ModelCard,
    worker_url: &str,
    registry: &WorkerRegistry,
) {
    for existing in registry.get_by_model(&card.id).iter() {
        // A replacement can still see its old card at every rank. Use the same trailing
        // slash rules as the registered base URL to avoid reporting a conflict with itself.
        if existing.base_url() == join_base(worker_url) {
            continue;
        }
        let Some(existing_card) = existing.metadata().spec.models.find(&card.id) else {
            continue;
        };
        for (kind, new_name, existing_name) in [
            ("tool_parser", &card.tool_parser, &existing_card.tool_parser),
            (
                "reasoning_parser",
                &card.reasoning_parser,
                &existing_card.reasoning_parser,
            ),
        ] {
            if let (Some(new_name), Some(existing_name)) = (new_name, existing_name) {
                if new_name != existing_name {
                    warn!(
                        model = %card.id,
                        new_worker = %Endpoint::redacted_str(worker_url),
                        existing_worker = existing.redacted_url(),
                        %kind,
                        new = %new_name,
                        existing = %existing_name,
                        "Workers for one model declare conflicting parser \
                         overrides; the lexicographically smallest name wins \
                         at request time"
                    );
                }
            }
        }
    }
}

/// The worker may supply an ID or parser names absent from the registration request.
/// Apply the same control character check before validating Symphony parsers and templates.
/// An unknown override would leave the model's output unparsed.
pub(super) fn validate_parser_overrides(card: &ModelCard, worker_url: &str) -> Result<(), String> {
    if let Some(refusal) = control_character_refusal(logged_strings(card)) {
        return Err(refusal);
    }
    check_names(
        card.tool_parser.as_deref(),
        card.reasoning_parser.as_deref(),
    )
    .map_err(|why| {
        format!(
            "worker {} declares a parser override for model '{}' the gateway cannot \
             read with: {why}",
            Endpoint::redacted_str(worker_url),
            card.id
        )
    })
}

fn card_names(card: &ModelCard) -> Names {
    Names {
        table: symphony::formats::table_for_card(
            &card.architectures,
            card.hf_model_type.as_deref(),
            &card.id,
        ),
        tool: card.tool_parser.clone(),
        reasoning: card.reasoning_parser.clone(),
    }
}

/// HTTP forwards engine responses unparsed, so registration publishes no table failure counters.
fn symphony_table_of(
    card: &ModelCard,
    connection_mode: ConnectionMode,
    flags: &Names,
    by_alias: &[ByAlias],
) -> Option<&'static str> {
    if connection_mode == ConnectionMode::Http {
        return None;
    }
    let names = ModelNames {
        labels: card_names(card),
        flags,
        by_alias,
    };
    Some(table_label_read(&names, &card.id))
}

/// The gateway's parser flags, which name a reader for every model.
fn parser_flags(router_config: &RouterConfig) -> Names {
    Names {
        table: None,
        tool: router_config.tool_call_parser.clone(),
        reasoning: router_config.reasoning_parser.clone(),
    }
}

/// Logs the warnings owed where `worker`'s card is built: at its registration, at an update, and
/// at an import from a mesh peer or a controller's list. `warned` holds the models this job has
/// warned of, so that one job warns of each model once.
pub(crate) fn warn_if_read_as_plain_text(
    app_context: &AppContext,
    replaced: Option<&dyn Worker>,
    worker: &dyn Worker,
    warned: &mut HashSet<String>,
) {
    let flags = parser_flags(&app_context.router_config);
    for message in plain_text_warnings(replaced, worker, &flags, &app_context.by_alias, warned) {
        warn!(worker = %worker.redacted_url(), "{message}");
    }
}

/// One warning for each model of `worker` that `models_read_as_plain_text` holds, unless
/// `warned` holds it or `replaced`, the worker it takes the place of, read it so too: that one
/// was said when the replaced card was built. Each model warned of joins `warned`.
fn plain_text_warnings(
    replaced: Option<&dyn Worker>,
    worker: &dyn Worker,
    flags: &Names,
    by_alias: &[ByAlias],
    warned: &mut HashSet<String>,
) -> Vec<String> {
    let said_before: HashSet<String> = replaced
        .map(|replaced| models_read_as_plain_text(replaced, flags, by_alias))
        .unwrap_or_default()
        .into_iter()
        .collect();
    models_read_as_plain_text(worker, flags, by_alias)
        .into_iter()
        .filter(|model| !said_before.contains(model) && warned.insert(model.clone()))
        .map(|model| {
            // The gateway's parser flags are not offered: behind a worker label naming a parser
            // the gateway does not know, they read after the registry, which may list the name
            // with the plain table.
            format!(
                "model '{model}' is a DeepSeek-V4.1 checkpoint on a worker whose labels name no \
                 parser the gateway knows, under a name the gateway reads with the plain table: \
                 unless another worker of the model carries tool_parser or reasoning_parser \
                 labels, its thinking and the tool calls no tool_choice forces arrive as plain \
                 text, unparsed. Serve it under a name listed for DeepSeek-V4.1, or set this \
                 worker's tool_parser and reasoning_parser labels to '{name}'.",
                name = Table::DeepSeekV4_1.name(),
            )
        })
        .collect()
}

/// The models of a gRPC or ZMQ `worker` whose card `reads_as_plain_text`, each card read once;
/// none of an HTTP worker, whose output the gateway does not read.
fn models_read_as_plain_text(
    worker: &dyn Worker,
    flags: &Names,
    by_alias: &[ByAlias],
) -> Vec<String> {
    let mut models = Vec::new();
    if *worker.connection_mode() != ConnectionMode::Http {
        worker.any_model(&mut |card| {
            if reads_as_plain_text(card, flags, by_alias) {
                models.push(card.id.clone());
            }
            false
        });
    }
    models
}

/// Whether `card` names a DeepSeek-V4.1 checkpoint read with the plain table that no parser name
/// set for it asks for: a name no table answers to, which an import may carry unchecked, asks for
/// none. Labels on the model's other workers are left out, since they may leave or change with
/// nothing checked then.
fn reads_as_plain_text(card: &ModelCard, flags: &Names, by_alias: &[ByAlias]) -> bool {
    if !is_deepseek_v4_1_card(&card.architectures, card.hf_model_type.as_deref()) {
        return false;
    }
    let names = ModelNames {
        labels: card_names(card),
        flags,
        by_alias,
    };
    let asks_for_plain = |names: &Names| {
        [&names.tool, &names.reasoning]
            .into_iter()
            .flatten()
            .any(|name| Table::named(name) == Some(Table::Plain))
    };
    table_label_read(&names, &card.id) == Table::Plain.name()
        && !asks_for_plain(&names.labels)
        && !asks_for_plain(flags)
}

/// Without a card mark or worker selector, gateway flags precede the registry unless
/// `--reasoning-parser` alone names a table. Report the conflict only if the registry knows
/// the model, selects a different table and no worker of the model is registered.
/// See [`mark_reads_over_the_names`] for marked cards.
fn registry_reads_over_the_flags(
    card: &ModelCard,
    worker_url: &str,
    flags: &Names,
    registry: &WorkerRegistry,
) -> Option<String> {
    if !labels_select_nothing(&card_names(card)) || !registry.get_by_model(&card.id).is_empty() {
        return None;
    }
    let (table, named) = set_aside_by_the_registry(flags, &card.id)?;
    Some(format!(
        "the registry's table '{}' reads model '{}' for worker {}, whose labels select \
         no reader; the gateway's --reasoning-parser '{}', set alone, names the table '{}', which \
         reads only the models the registry does not know (a --tool-call-parser beside it puts \
         the flags before the registry)",
        table.name(),
        card.id,
        Endpoint::redacted_str(worker_url),
        flags.reasoning.as_deref().unwrap_or_default(),
        named.name(),
    ))
}

/// For gRPC and ZMQ, a mark on the incoming card or a registered card for this model takes
/// precedence over parser names. Report names only when their source doesn't select the marked
/// table. Check the incoming worker each time, but registered workers' names and gateway flags
/// only on the model's first mark.
fn mark_reads_over_the_names(
    card: &ModelCard,
    worker_url: &str,
    connection_mode: ConnectionMode,
    flags: &Names,
    registry: &WorkerRegistry,
) -> Option<String> {
    if connection_mode == ConnectionMode::Http {
        return None;
    }
    let labels = card_names(card);
    let registered = registry.get_by_model(&card.id);
    let kept = ParserResolver::card_names_among(&registered, &card.id);
    let table = labels.table.or(kept.table)?;
    let set = |names: &Names, tool: &str, reasoning: &str| {
        [
            (tool, names.tool.as_deref()),
            (reasoning, names.reasoning.as_deref()),
        ]
        .into_iter()
        .filter_map(|(what, name)| name.map(|name| format!("{what} '{name}'")))
        .collect::<Vec<_>>()
    };
    let mut not_asked = Vec::new();
    if read_over_by_the_mark(&labels, table) {
        not_asked.extend(set(
            &labels,
            "the worker's tool_parser",
            "the worker's reasoning_parser",
        ));
    }
    if kept.table.is_none() && read_over_by_the_mark(&kept, table) {
        not_asked.extend(set(
            &kept,
            "a registered worker's tool_parser",
            "a registered worker's reasoning_parser",
        ));
    }
    if kept.table.is_none() && read_over_by_the_mark(flags, table) {
        not_asked.extend(set(
            flags,
            "the gateway's --tool-call-parser",
            "the gateway's --reasoning-parser",
        ));
    }
    if not_asked.is_empty() {
        return None;
    }
    Some(format!(
        "the table '{}', which the card of model '{}' marks, reads the model for worker {} ahead \
         of every parser name; not asked for it: {}",
        table.name(),
        card.id,
        Endpoint::redacted_str(worker_url),
        not_asked.join(", "),
    ))
}

/// For gRPC and ZMQ, the first known alias in sorted order wins when the registry doesn't
/// know the served name, no card marks a table and no parser name is set. Report it while
/// no worker of the model is registered, warning about each alias naming a different table.
fn read_by_an_alias(
    card: &ModelCard,
    connection_mode: ConnectionMode,
    flags: &Names,
    by_alias: &[ByAlias],
    registry: &WorkerRegistry,
) -> Option<(String, Option<String>)> {
    if connection_mode == ConnectionMode::Http || !registry.get_by_model(&card.id).is_empty() {
        return None;
    }
    let labels = card_names(card);
    let tables = tables_by_alias(
        &ModelNames {
            labels,
            flags,
            by_alias,
        },
        &card.id,
    );
    let ((alias, table), rest) = tables.split_first()?;
    let read = format!(
        "the registry's table '{}' reads model '{}' by its --model-alias '{alias}': the registry \
         does not know the served name and no parser name is set for the model",
        table.name(),
        card.id,
    );
    let others: Vec<String> = rest
        .iter()
        .filter(|(_, other)| other != table)
        .map(|(alias, other)| format!("'{alias}' names '{}'", other.name()))
        .collect();
    let set_aside = (!others.is_empty()).then(|| {
        format!(
            "model '{}' has --model-alias names of more than one table: '{alias}', the first in \
             sorted order, gives it '{}'; set aside: {} (a parser label on the model's workers \
             names the table for this model; --tool-call-parser names it for every model)",
            card.id,
            table.name(),
            others.join(", "),
        )
    });
    Some((read, set_aside))
}

/// Reject unusable or claimed addresses here. Repeated binds may show only a transport error.
/// An `ipc://` path hashes to a fixed handshake port unless overridden by a `tcp://` address.
/// A `tcp://` base is itself the handshake address and takes no override.
fn validate_zmq_handshake_address(
    registry: &WorkerRegistry,
    url: &str,
    handshake_override: Option<&str>,
    connection_mode: ConnectionMode,
) -> Result<(), String> {
    if connection_mode != ConnectionMode::Zmq {
        return Ok(());
    }
    let handshake = zmq_handshake_address(url, handshake_override)?;
    for existing in registry.get_all() {
        let metadata = existing.metadata();
        // Ranks bind the base URL even when `spec.url` ends in `@rank`.
        let existing_url = metadata.base_url();
        if *existing.connection_mode() != ConnectionMode::Zmq || existing_url == url {
            continue;
        }
        // A peer with an invalid handshake address has no address to collide with.
        let Ok(existing_handshake) =
            zmq_handshake_address(existing_url, metadata.spec.zmq_handshake_address.as_deref())
        else {
            continue;
        };
        if existing_handshake == handshake {
            return Err(format!(
                "ZMQ worker {} would bind handshake address {handshake}, already claimed by \
                 worker {}: the derived port is a hash of the ipc path, so rename \
                 this worker's ipc path or set zmq_handshake_address to a free tcp:// address",
                Endpoint::redacted_str(url),
                Endpoint::redacted_str(existing_url)
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../../../tests/unit/workflow/steps/local/check_local_worker/tests.rs"]
mod tests;
