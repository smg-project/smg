use std::{collections::HashMap, sync::Arc};

use async_trait::async_trait;
use openai_protocol::worker::{GrammarStart, WorkerModels, WorkerStatus};
use smg_service_discovery::DISCOVERY_PROVIDER_LABEL;
use smg_worker::{
    connection::http_client::STALE_POOL_TLS_POLICY,
    identity::{
        basic::{
            merge_labels, BasicWorker, ConnectionMode, RuntimeType, Worker, WorkerMetadata,
            NIXL_PUSH_CONNECTOR,
        },
        metadata::NixlPushEndpoint,
    },
    workflow::{
        card_for_worker_labels, kv_transfer_value, report_for_rank, unnamed_grammar_start_warning,
        validate_bootstrap_port_label, validate_constrained_decoding_label, DP_WIDTH_LABELS,
    },
};
use tracing::{debug, info, warn};
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use super::check_local_worker::{validate_parser_overrides, warn_on_conflicting_parser_overrides};
use crate::{
    admin::worker_service::{client_label_count, MAX_WORKER_LABELS},
    routers::grpc::backend_client::BasicWorkerBuilder,
    workflow::{
        data::{require_app_context, WorkerUpdateWorkflowData},
        steps::shared::{between_batches, retire_unstarted_stalls},
    },
};

pub struct UpdateWorkerPropertiesStep;

#[async_trait]
impl StepExecutor<WorkerUpdateWorkflowData> for UpdateWorkerPropertiesStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerUpdateWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let request = &context.data.config;
        let refresh = context.data.refresh_discovered_labels;
        // The engine's KV transfer metadata travels in its report under label names: take it out
        // before merging labels.
        let (fresh_engine_labels, fresh_kv) = match context.data.fresh_engine_labels.clone() {
            Some(mut fresh) => {
                let kv = EngineKvMetadata::take(&mut fresh);
                (Some(fresh), kv)
            }
            None => (None, EngineKvMetadata::default()),
        };
        let snapshot = context.data.snapshot.clone();
        if refresh && fresh_engine_labels.is_none() {
            debug!("No engine labels were re-read; nothing to update");
            context.data.updated_workers = Some(Vec::new());
            return Ok(StepResult::Skip);
        }
        let app_context = require_app_context(context.data.app_context.as_ref())?.clone();
        let workers_to_update = context
            .data
            .workers_to_update
            .as_ref()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("workers_to_update".to_string()))?
            .clone();

        debug!(
            "Updating properties for {} worker(s)",
            workers_to_update.len()
        );

        let mut updated_workers: Vec<Arc<dyn Worker>> = Vec::with_capacity(workers_to_update.len());

        // An API update's label cap is held again over the merged labels, only when the merge
        // adds keys; every rank is checked before any is replaced, so a refusal leaves no partial
        // update.
        let merged = workers_to_update
            .iter()
            .map(|worker| {
                let existing = &worker.metadata().spec.labels;
                let updated_labels = if let (true, Some(fresh)) =
                    (refresh, fresh_engine_labels.as_ref())
                {
                    let labels = refreshed_labels(
                        existing,
                        &worker.metadata().discovered_labels,
                        &fresh_in_rank_space(worker, fresh),
                    );
                    validate_constrained_decoding_label(
                        &labels,
                        worker.url(),
                        "update_worker_properties",
                    )?;
                    labels
                } else {
                    let updated_labels = match request.labels {
                        Some(ref new_labels) => {
                            // A provider can register the URL between the admin check and this job
                            // (its upsert queued first), so the discovered-worker refusal is held
                            // again here.
                            if let Some(provider) = existing.get(DISCOVERY_PROVIDER_LABEL) {
                                return Err(WorkflowError::StepFailed {
                                    step_id: StepId::new("update_worker_properties"),
                                    message: format!(
                                        "worker {} is owned by the '{provider}' discovery provider \
                                         since this update was accepted; its labels come from its \
                                         discovery source",
                                        worker.redacted_url()
                                    ),
                                });
                            }
                            validate_bootstrap_port_label(
                                new_labels,
                                worker.url(),
                                "update_worker_properties",
                            )?;
                            let spec = &worker.metadata().spec;
                            if spec.connection_mode == ConnectionMode::Grpc
                                && spec.kv_connector.as_deref() == Some(NIXL_PUSH_CONNECTOR)
                            {
                                // Admin edits do not re-read the engine. Only discovery
                                // or registration may change the verified transfer width.
                                NixlPushEndpoint::check_widths(existing, new_labels)
                                    .map_err(|reason| WorkflowError::StepFailed {
                                        step_id: StepId::new("update_worker_properties"),
                                        message: format!("{reason}. Re-register the worker to change its topology"),
                                    })?;
                            }
                            merge_labels(existing, new_labels)
                        }
                        None => existing.clone(),
                    };
                    validate_constrained_decoding_label(
                        &updated_labels,
                        worker.url(),
                        "update_worker_properties",
                    )?;
                    let before = client_label_count(existing);
                    let after = client_label_count(&updated_labels);
                    if after > before && after > MAX_WORKER_LABELS {
                        return Err(WorkflowError::StepFailed {
                            step_id: StepId::new("update_worker_properties"),
                            message: format!(
                                "{after} labels on worker {} after this update ({before} now, {} new); at most {MAX_WORKER_LABELS} are accepted",
                                worker.redacted_url(),
                                after - before
                            ),
                        });
                    }
                    updated_labels
                };
                let (models, card_fields) =
                    models_for_labels(worker.as_ref(), existing, &updated_labels);
                if card_fields
                    .iter()
                    .any(|field| matches!(*field, "tool_parser" | "reasoning_parser"))
                {
                    for card in models.iter() {
                        validate_parser_overrides(
                            card,
                            worker.url(),
                        )
                        .map_err(|message| WorkflowError::StepFailed {
                            step_id: StepId::new("update_worker_properties"),
                            message,
                        })?;
                        warn_on_conflicting_parser_overrides(
                            card,
                            worker.base_url(),
                            &app_context.worker_registry,
                        );
                    }
                }
                Ok((updated_labels, models, card_fields))
            })
            .collect::<Result<Vec<_>, _>>()?;

        for (index, (worker, (updated_labels, models, card_fields))) in
            workers_to_update.iter().zip(merged).enumerate()
        {
            let mut kv = fresh_kv.reconcile(worker.metadata());
            let connector = kv
                .connector
                .or(worker.metadata().spec.kv_connector.as_deref());
            if connector == Some(NIXL_PUSH_CONNECTOR) && kv.error.is_none() {
                if let Some(report) = &fresh_engine_labels {
                    kv.error = NixlPushEndpoint::check_widths(&updated_labels, report).err();
                }
            }
            // Mesh peers import the published spec, even if a recovery probe has
            // already updated the live engine ID.
            let publish_id = kv.push
                && kv.error.is_none()
                && fresh_kv.engine_id.is_some()
                && fresh_kv.engine_id != worker.metadata().spec.kv_engine_id;
            if refresh
                && !publish_id
                && updated_labels == worker.metadata().spec.labels
                && kv.connector.is_none()
                && kv.role.is_none()
                && kv.error == worker.metadata().kv_report_error
            {
                if kv.error.is_none() {
                    app_context
                        .worker_registry
                        .with_current_worker(worker, || fresh_kv.apply_engine_id(worker));
                }
                debug!(
                    worker_url = %worker.redacted_url(),
                    "Engine labels unchanged; the worker is kept as it is"
                );
                continue;
            }
            let lost_start = fresh_engine_labels
                .as_ref()
                .filter(|_| refresh)
                .and_then(|fresh| refresh_left_no_grammar_start(worker, &updated_labels, fresh));
            if !card_fields.is_empty() {
                info!(
                    worker_url = %worker.redacted_url(),
                    fields = ?card_fields,
                    "The worker's model card follows its labels"
                );
            }
            // A key an update sets is the operator's from then on: it leaves the discovered set, so
            // a later refresh keeps it even when the engine reports another value.
            let mut discovered_labels = match (refresh, fresh_engine_labels.as_ref()) {
                (true, Some(fresh)) => {
                    let before = &worker.metadata().discovered_labels;
                    let current = &worker.metadata().spec.labels;
                    fresh_in_rank_space(worker, fresh)
                        .into_iter()
                        .filter(|(key, _)| {
                            !current.contains_key(key) || before.get(key) == current.get(key)
                        })
                        .collect()
                }
                (false, _) => {
                    let mut discovered_labels = (*worker.metadata().discovered_labels).clone();
                    if let Some(labels) = &request.labels {
                        for key in labels.keys() {
                            discovered_labels.remove(key);
                        }
                    }
                    discovered_labels
                }
                _ => (*worker.metadata().discovered_labels).clone(),
            };
            if refresh && worker.metadata().spec.runtime_type == RuntimeType::Vllm {
                for (key, change) in [("kv_connector", kv.connector), ("kv_role", kv.role)] {
                    if let Some(value) = change.or_else(|| {
                        worker
                            .metadata()
                            .discovered_labels
                            .get(key)
                            .map(String::as_str)
                    }) {
                        discovered_labels.insert(key.to_owned(), value.to_owned());
                    }
                }
            }
            let updated_priority = request.priority.unwrap_or_else(|| worker.priority());
            let updated_cost = request.cost.unwrap_or_else(|| worker.cost());

            let existing_health = &worker.metadata().health_config;
            let updated_health_config = match &request.health {
                Some(update) => update.apply_to(existing_health),
                None => existing_health.clone(),
            };

            let updated_api_key = request
                .api_key
                .clone()
                .or_else(|| worker.metadata().spec.api_key.clone());

            // A metadata-only update keeps the old status; when `disable_health_check` is true the
            // health checker skips the worker, so a stale status would never recover: force Ready.
            let next_status = if updated_health_config.disable_health_check {
                WorkerStatus::Ready
            } else {
                worker.status()
            };
            let (overrides, defaults) = app_context
                .registration_settings
                .overload_for(&worker.metadata().spec);
            let mut builder = BasicWorkerBuilder::carrying(worker)
                .labels(updated_labels)
                .models(models)
                .discovered_labels(discovered_labels)
                .health_config(updated_health_config.clone())
                .priority(updated_priority)
                .cost(updated_cost)
                .overload(overrides)
                .overload_defaults(defaults)
                .status(next_status);
            if refresh {
                builder = builder.kv_report_error(kv.error);
                if let Some(name) = kv.connector {
                    builder = builder.kv_connector(name);
                }
                if let Some(role) = kv.role {
                    builder = builder.kv_role(role);
                }
                if let (true, Some(id)) = (kv.push, fresh_kv.engine_id.as_deref()) {
                    builder = builder.kv_engine_id(id);
                }
            }

            // `BasicWorkerBuilder::carrying` preserves the HTTP client slot and policy guard; fail
            // closed if the pool's BackendTLSPolicy rotated or disappeared before this rebuild.
            if let Some(previous) = worker.as_any().downcast_ref::<BasicWorker>() {
                if let Some(guard) = previous.http_client_policy_guard() {
                    if !guard.is_current() {
                        if refresh {
                            debug!(
                                worker_url = %worker.redacted_url(),
                                "InferencePool BackendTLSPolicy changed during label refresh; \
                                 skipping stale rebuild"
                            );
                            continue;
                        }
                        retire_unstarted_stalls(&app_context, &updated_workers);
                        return Err(WorkflowError::StepFailed {
                            step_id: StepId::new("update_worker_properties"),
                            message: format!(
                                "worker {} {STALE_POOL_TLS_POLICY}",
                                worker.redacted_url(),
                            ),
                        });
                    }
                }
            }
            if let Some(ref api_key) = updated_api_key {
                builder = builder.api_key(api_key.clone());
            }

            builder =
                builder.connect_signal_tx(app_context.worker_registry.connect_signal_sender());

            let mut new_worker = builder.build();
            if refresh && kv.push && fresh_kv.engine_id.is_some() {
                // A late probe of the old endpoint must not overwrite the new report's ID.
                new_worker.set_kv_engine_id_confirmed(new_worker.metadata().nixl_push.is_ok());
            } else if let Some(previous) = worker.as_any().downcast_ref::<BasicWorker>() {
                // A health probe may finish after this update. Share its state
                // so the result reaches the replacement too.
                new_worker.share_kv_engine_state(previous);
            }
            let new_worker: Arc<dyn Worker> = Arc::new(new_worker);

            // Replace against the id and revision the find step captured: a worker updated,
            // replaced or removed meanwhile fails the guard; a refresh is dropped, an update fails.
            match snapshot.as_ref().and_then(|entries| entries.get(index)) {
                Some((id, expected))
                    if between_batches(|| {
                        app_context.worker_registry.replace_claiming_local(
                            id,
                            new_worker.clone(),
                            *expected,
                        )
                    }) => {}
                _ if refresh => {
                    debug!(
                        worker_url = %worker.redacted_url(),
                        "Worker changed or left during the label refresh; not rebuilt"
                    );
                    continue;
                }
                _ => {
                    retire_unstarted_stalls(&app_context, &updated_workers);
                    return Err(WorkflowError::StepFailed {
                        step_id: StepId::new("update_worker_properties"),
                        message: format!(
                            "worker {} was replaced or removed{} and the update was dropped",
                            worker.redacted_url(),
                            if updated_health_config.disable_health_check
                                && !existing_health.disable_health_check
                            {
                                ", or a pending KV refresh prevented disabling health checks"
                            } else {
                                ""
                            }
                        ),
                    });
                }
            }

            if refresh {
                if let Err(reason) = new_worker.metadata().nixl_push.as_ref() {
                    warn!(worker_url = %new_worker.redacted_url(), reason,
                        "Worker excluded from placement. Correct the engine settings or re-register the worker");
                } else if !kv.push {
                    fresh_kv.apply_engine_id(&new_worker);
                }
            }
            if let Some(warning) = lost_start {
                warn!("{warning}");
            }

            updated_workers.push(new_worker);
        }

        // A connected endpoint's fresh labels may equal its provisional labels; its rank
        // registration still has to run, with the worker's effective labels.
        if refresh && workers_to_update.len() == 1 {
            if let Some((id, found_revision)) =
                snapshot.as_ref().and_then(|entries| entries.first())
            {
                let (source, revision) = match updated_workers.first() {
                    Some(updated) => (updated, updated.revision()),
                    None => (&workers_to_update[0], *found_revision),
                };
                let published = app_context
                    .worker_registry
                    .expand_connected_zmq_ranks(id, revision, source)
                    .inspect_err(|_| retire_unstarted_stalls(&app_context, &updated_workers))
                    .map_err(|message| WorkflowError::StepFailed {
                        step_id: StepId::new("update_worker_properties"),
                        message,
                    })?;
                if !published.is_empty() {
                    context.data.expanded_zmq_source = Some(Arc::clone(source));
                    updated_workers = published.into_iter().map(|(_, rank)| rank).collect();
                }
            }
        }

        if updated_workers.len() == 1 {
            info!("Updated worker {}", updated_workers[0].redacted_url());
        } else {
            info!("Updated {} workers", updated_workers.len());
        }

        context.data.updated_workers = Some(updated_workers);

        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

fn models_for_labels(
    worker: &dyn Worker,
    labels_before: &HashMap<String, String>,
    labels_now: &HashMap<String, String>,
) -> (WorkerModels, Vec<&'static str>) {
    let spec = &worker.metadata().spec;
    match &spec.models {
        WorkerModels::Single(card) if spec.runtime_type != RuntimeType::External => {
            let (card, changed) = card_for_worker_labels(worker, card, labels_before, labels_now);
            (WorkerModels::Single(Box::new(card)), changed)
        }
        models => (models.clone(), Vec::new()),
    }
}

#[derive(Debug, Default)]
struct EngineKvMetadata {
    connector: Option<String>,
    role: Option<String>,
    engine_id: Option<String>,
}

struct KvRefresh<'a> {
    connector: Option<&'a str>,
    role: Option<&'a str>,
    push: bool,
    error: Option<&'static str>,
}

impl EngineKvMetadata {
    fn take(report: &mut HashMap<String, String>) -> Self {
        let mut take = |key: &str| kv_transfer_value(report.remove(key));
        Self {
            connector: take("kv_connector"),
            role: take("kv_role"),
            engine_id: take("kv_engine_id"),
        }
    }

    fn reconcile(&self, metadata: &WorkerMetadata) -> KvRefresh<'_> {
        let spec = &metadata.spec;
        let current = spec.kv_connector.as_deref();
        let reported = self.connector.as_deref();
        let push = current == Some(NIXL_PUSH_CONNECTOR) || reported == Some(NIXL_PUSH_CONNECTOR);
        let replace = |key: &str, field: Option<&str>| {
            field.is_none()
                || (push && metadata.discovered_labels.get(key).map(String::as_str) == field)
        };
        let connector =
            reported.filter(|&name| Some(name) != current && replace("kv_connector", current));
        let role = self.role.as_deref().filter(|&name| {
            Some(name) != spec.kv_role.as_deref() && replace("kv_role", spec.kv_role.as_deref())
        });
        let error = NixlPushEndpoint::check_report(
            spec.worker_type,
            spec.connection_mode,
            connector.or(current),
            reported,
            self.role.as_deref(),
            self.engine_id.as_deref(),
        )
        .err();
        KvRefresh {
            connector,
            role,
            push,
            error,
        }
    }

    fn apply_engine_id(&self, worker: &Arc<dyn Worker>) {
        let Some(engine_id) = &self.engine_id else {
            return;
        };
        let previous = worker.kv_engine_id();
        if worker.refresh_kv_engine_id(Some(engine_id.clone())) {
            info!(
                worker_url = %worker.redacted_url(),
                ?previous,
                engine_id,
                "The worker's KV engine id follows its engine's report"
            );
        }
        worker.set_kv_engine_id_confirmed(true);
    }
}

fn fresh_in_rank_space(
    worker: &Arc<dyn Worker>,
    fresh: &HashMap<String, String>,
) -> HashMap<String, String> {
    let current = &worker.metadata().spec.labels;
    let before = &worker.metadata().discovered_labels;
    let mut width_source = fresh.clone();
    for key in DP_WIDTH_LABELS {
        if let Some(value) = current.get(key) {
            if before.get(key) != Some(value) {
                width_source.insert(key.to_string(), value.clone());
            }
        }
    }
    report_for_rank(fresh, worker.dp_rank().zip(worker.dp_size()), &width_source)
}

fn refresh_left_no_grammar_start(
    worker: &Arc<dyn Worker>,
    labels: &HashMap<String, String>,
    fresh: &HashMap<String, String>,
) -> Option<String> {
    let before = worker.metadata();
    let start_before = before
        .spec
        .labels
        .get(GrammarStart::LABEL)
        .map(String::as_str);
    let named_before = GrammarStart::from_label(start_before) != GrammarStart::Unknown;
    if !named_before && !before.discovered_labels.is_empty() {
        return None;
    }
    unnamed_grammar_start_warning(
        worker.url(),
        before.spec.connection_mode,
        before.spec.runtime_type,
        before.spec.worker_type,
        fresh,
        labels,
    )
}

pub(crate) fn refreshed_labels(
    current: &HashMap<String, String>,
    discovered_before: &HashMap<String, String>,
    fresh: &HashMap<String, String>,
) -> HashMap<String, String> {
    let mut labels = current.clone();
    for (key, before) in discovered_before {
        if current.get(key) != Some(before) {
            continue;
        }
        match fresh.get(key) {
            Some(now) => {
                labels.insert(key.clone(), now.clone());
            }
            None => {
                labels.remove(key);
            }
        }
    }
    for (key, now) in fresh {
        if !discovered_before.contains_key(key) && !current.contains_key(key) {
            labels.insert(key.clone(), now.clone());
        }
    }
    let by_hand: HashMap<String, String> = current
        .iter()
        .filter(|(key, value)| discovered_before.get(*key) != Some(*value))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    merge_labels(&labels, &by_hand)
}

#[cfg(test)]
#[path = "../../../../tests/unit/workflow/steps/local/update_worker_properties/tests/mod.rs"]
mod tests;
