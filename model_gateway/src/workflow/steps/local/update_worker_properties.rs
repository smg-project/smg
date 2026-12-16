//! Step to update worker properties.

use std::{collections::HashMap, sync::Arc};

use async_trait::async_trait;
use openai_protocol::worker::{GrammarStart, WorkerModels, WorkerSpec, WorkerStatus};
use smg_service_discovery::DISCOVERY_PROVIDER_LABEL;
use smg_worker::{
    connection::http_client::STALE_POOL_TLS_POLICY,
    identity::basic::{merge_labels, BasicWorker, RuntimeType, Worker, WINDOW_LABELS},
    workflow::{
        kv_transfer_value, model_card_for_labels, report_for_rank, unnamed_grammar_start_warning,
        validate_constrained_decoding_label, DP_WIDTH_LABELS,
    },
};
use tracing::{debug, info, warn};
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use super::check_local_worker::{validate_parser_overrides, warn_on_conflicting_parser_overrides};
use crate::{
    admin::worker_service::MAX_WORKER_LABELS,
    routers::grpc::backend_client::BasicWorkerBuilder,
    workflow::data::{require_app_context, WorkerUpdateWorkflowData},
};

/// Step to update worker properties.
///
/// This step creates new worker instances with updated properties and
/// re-registers them to replace the old workers in the registry. The model
/// card registration built from a worker's labels follows the labels it has
/// after the update (`models_for_labels`).
pub struct UpdateWorkerPropertiesStep;

#[async_trait]
impl StepExecutor<WorkerUpdateWorkflowData> for UpdateWorkerPropertiesStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerUpdateWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let request = &context.data.config;
        // A label refresh replaces what discovery read before with what the
        // engine reports now (an operator's own labels keep their values) and
        // rebuilds a worker only when that changes something; an API update
        // merges the request's labels into the existing ones.
        let refresh = context.data.refresh_discovered_labels;
        // The engine's KV transfer metadata travels in its report under label
        // names. Take it out before merging labels and apply it to the same
        // dedicated fields as registration.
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

        // The labels each worker ends up with: the request's merged into its
        // own. The admin check held the cap against the labels the worker had
        // when the request arrived; updates queued together each passed it,
        // so it is held again here, over the labels actually merged, and only
        // when the merge adds keys: a worker over the cap through the labels
        // discovered at registration still takes a rewrite of its keys and an
        // update of its other properties. Every rank is checked before any is
        // replaced, so a refusal leaves no partial update behind. The model
        // card follows the labels, and a parser override the labels now name
        // must be one the gateway can read with, as at registration.
        let merged = workers_to_update
            .iter()
            .map(|worker| {
                let existing = &worker.metadata().spec.labels;
                let before = &worker.metadata().discovered_labels;
                let mut discovered = None;
                let updated_labels = if let (true, Some(fresh)) =
                    (refresh, fresh_engine_labels.as_ref())
                {
                    let mut ranked = fresh_in_rank_space(worker, fresh);
                    let labels = refreshed_labels(existing, before, &ranked);
                    // Keep the operator's keys out of discovery, even when
                    // the engine later reports exactly their values.
                    ranked.retain(|key, _| !existing.contains_key(key) || before.get(key) == existing.get(key));
                    discovered = Some(ranked);
                    // An engine that reports a `constrained_decoding` naming no
                    // policy is refused as at registration: the job fails with
                    // the reason and the worker keeps the labels it had.
                    validate_constrained_decoding_label(
                        &labels,
                        worker.url(),
                        "update_worker_properties",
                    )?;
                    labels
                } else {
                    // A window set here is the worker's only window, as at
                    // registration (see `merge_labels`).
                    let updated_labels = match request.labels {
                        Some(ref new_labels) => {
                            // The admin check refused labels for a discovered
                            // worker when the request arrived, but a provider
                            // can register the URL between then and this job
                            // (its upsert queued first): held again against
                            // the worker the update would change.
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
                            let (labels, report) = Self::patched_labels(worker, new_labels);
                            discovered = report;
                            labels
                        }
                        None => existing.clone(),
                    };
                    // A `constrained_decoding` label sent in the update must name a
                    // policy, as at registration (`create_worker`): a typo would
                    // otherwise read as `requested` from here on.
                    validate_constrained_decoding_label(
                        &updated_labels,
                        worker.url(),
                        "update_worker_properties",
                    )?;
                    if updated_labels.len() > existing.len()
                        && updated_labels.len() > MAX_WORKER_LABELS
                    {
                        return Err(WorkflowError::StepFailed {
                            step_id: StepId::new("update_worker_properties"),
                            message: format!(
                                "{} labels on worker {} after this update ({} now, {} new); at most {MAX_WORKER_LABELS} are accepted",
                                updated_labels.len(),
                                worker.redacted_url(),
                                existing.len(),
                                updated_labels.len() - existing.len()
                            ),
                        });
                    }
                    updated_labels
                };
                let (models, card_fields) =
                    models_for_labels(worker.as_ref(), existing, &updated_labels);
                // A parser override the labels now name is checked as at
                // registration: it must be one the gateway reads with, and a
                // peer of the model with another one is warned about.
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
                Ok((updated_labels, discovered, models, card_fields))
            })
            .collect::<Result<Vec<_>, _>>()?;

        for (index, (worker, (updated_labels, discovered, models, card_fields))) in
            workers_to_update.iter().zip(merged).enumerate()
        {
            if refresh {
                // The engine's id is the worker's live id from here, rebuilt
                // or not (a rebuilt worker shares the cell): the id a handoff
                // must target is the one the engine reports, as the recovery
                // re-read holds.
                fresh_kv.apply_engine_id(worker);
            }
            if refresh
                && updated_labels == worker.metadata().spec.labels
                && !fresh_kv.fills_a_field_of(&worker.metadata().spec)
                && !fresh_engine_labels
                    .as_ref()
                    .is_some_and(|fresh| rank_inputs_changed(worker, fresh))
            {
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
            // A key an update sets is the operator's from then on, whatever
            // value it carries: it leaves the discovered set, so a later
            // refresh keeps it even when the engine reports another value.
            let mut discovered_labels =
                discovered.unwrap_or_else(|| (*worker.metadata().discovered_labels).clone());
            if !refresh {
                if let Some(labels) = &request.labels {
                    for key in labels.keys() {
                        discovered_labels.remove(key);
                    }
                }
            }
            // Resolve priority and cost: use update value if specified, otherwise keep existing
            let updated_priority = request.priority.unwrap_or_else(|| worker.priority());
            let updated_cost = request.cost.unwrap_or_else(|| worker.cost());

            // Build updated health config from resolved runtime config
            let existing_health = &worker.metadata().health_config;
            let updated_health_config = match &request.health {
                Some(update) => update.apply_to(existing_health),
                None => existing_health.clone(),
            };

            // Determine API key: use new one if provided, otherwise keep existing
            let updated_api_key = request
                .api_key
                .clone()
                .or_else(|| worker.metadata().spec.api_key.clone());

            // Keep the full spec so a metadata update preserves PD transport
            // and DP configuration.
            //
            // Status: a metadata-only update is not a re-registration — the
            // worker is the same endpoint. Preserve the old status so a
            // healthy worker stays routable through the update. The one
            // exception is when the update flips `disable_health_check` to
            // `true`: the health checker skips disabled workers, so a stale
            // Pending/NotReady status would never recover. Force Ready in
            // that case.
            let next_status = if updated_health_config.disable_health_check {
                WorkerStatus::Ready
            } else {
                worker.status()
            };
            let mut builder = BasicWorkerBuilder::carrying(worker)
                .labels(updated_labels)
                .models(models)
                .discovered_labels(discovered_labels)
                .health_config(updated_health_config.clone())
                .priority(updated_priority)
                .cost(updated_cost)
                // The effective overload thresholds re-resolve against the
                // same gateway defaults registration used.
                .overload_defaults(app_context.router_config.worker_overload_thresholds())
                .status(next_status);
            if refresh {
                // A connector or role the operator configured none of follows
                // the engine's report; a configured one stands, as at
                // registration.
                if let Some(fresh) = &fresh_engine_labels {
                    builder = builder.engine_windows(fresh);
                }
                builder = fresh_kv.fill_fields(builder, &worker.metadata().spec);
            }

            // `BasicWorkerBuilder::carrying` already preserves the live HTTP
            // client slot (including hot-reloadable cache slots), request base
            // URL, and policy guard; fail closed if the pool's BackendTLSPolicy
            // rotated or disappeared before committing this rebuild.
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

            // The spec retains the ZMQ address and engine count. The connect
            // signal still has to come from the registry.
            builder =
                builder.connect_signal_tx(app_context.worker_registry.connect_signal_sender());

            let mut new_worker = builder.build();
            if let Some(previous) = worker.as_any().downcast_ref::<BasicWorker>() {
                // A health probe may finish after this update. Share its state
                // so the result reaches the replacement too.
                new_worker.share_kv_engine_state(previous);
            }
            let new_worker: Arc<dyn Worker> = Arc::new(new_worker);

            // Replace the worker in the registry (overwrite-then-diff),
            // against the id and revision the find step captured: a worker
            // updated or replaced meanwhile (a provider registering its
            // address included) fails the guard and is left as it is, and one
            // removed (or removed and registered again at the same address,
            // under a new id) is neither brought back nor touched. A refresh
            // is dropped, and the next transition into service refreshes
            // again; an update fails, rather than overwrite the newer
            // registration with a rebuild of the one it found.
            let worker_id = match snapshot.as_ref().and_then(|entries| entries.get(index)) {
                Some((id, expected))
                    if app_context.worker_registry.replace_claiming_local(
                        id,
                        new_worker.clone(),
                        *expected,
                    ) =>
                {
                    id.clone()
                }
                _ if refresh => {
                    debug!(
                        worker_url = %worker.redacted_url(),
                        "Worker changed or left during the label refresh; not rebuilt"
                    );
                    continue;
                }
                _ => {
                    return Err(WorkflowError::StepFailed {
                        step_id: StepId::new("update_worker_properties"),
                        message: format!(
                            "worker {} was replaced or removed since this update found it, so \
                             the update was dropped",
                            worker.redacted_url()
                        ),
                    });
                }
            };

            // Said only of a refresh the registry took: one dropped above
            // leaves the worker as a newer registration holds it.
            if let Some(warning) = lost_start {
                warn!("{warning}");
            }

            // Same-URL replace preserves the existing shared runtime. If the
            // update disables health checks, force the lifecycle to Ready so
            // the worker does not stay stuck in a non-routable pre-update
            // status while the manager correctly skips future probes. A
            // worker its removal is draining stays so, decided under the
            // worker's lock. The revision is only the call's precondition
            // and a mesh publication can raise it in place behind the read:
            // it is read once more.
            if updated_health_config.disable_health_check {
                let registry = &app_context.worker_registry;
                let ready_unless_draining = || {
                    let held = registry.get(&worker_id)?;
                    registry.apply_if_revision(&worker_id, held.revision(), |held| {
                        let leaving = held.status() == WorkerStatus::Draining;
                        ((), (!leaving).then_some(WorkerStatus::Ready))
                    })
                };
                let _ = ready_unless_draining().or_else(ready_unless_draining);
            }

            updated_workers.push(new_worker);
        }

        // A connected endpoint may have fresh labels identical to its provisional
        // labels. Its rank registration still has to run, once the label
        // validation above succeeds, using the effective labels of the worker.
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

        // Log result
        if updated_workers.len() == 1 {
            info!("Updated worker {}", updated_workers[0].redacted_url());
        } else {
            info!("Updated {} workers", updated_workers.len());
        }

        // Store updated workers for subsequent steps
        context.data.updated_workers = Some(updated_workers);

        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

/// The worker's model cards for the labels it has now. Registration builds a
/// local worker's one card from its labels (`build_model_card`), and that card
/// follows them (`model_card_for_labels`); what the operator set by hand
/// stands. The cards of an external worker come from the provider's model
/// list, and a list of cards from elsewhere too, so those are left as they
/// are. Also the names of the fields that changed.
fn models_for_labels(
    worker: &dyn Worker,
    labels_before: &HashMap<String, String>,
    labels_now: &HashMap<String, String>,
) -> (WorkerModels, Vec<&'static str>) {
    let spec = &worker.metadata().spec;
    match &spec.models {
        WorkerModels::Single(card) if spec.runtime_type != RuntimeType::External => {
            let (card, changed) = model_card_for_labels(card, labels_before, labels_now);
            (WorkerModels::Single(Box::new(card)), changed)
        }
        models => (models.clone(), Vec::new()),
    }
}

/// The engine's KV transfer metadata, which its report carries under label
/// names (`kv_connector`, `kv_role`, `kv_engine_id`) and the worker holds in
/// dedicated fields, as at registration.
#[derive(Debug, Default)]
struct EngineKvMetadata {
    connector: Option<String>,
    role: Option<String>,
    engine_id: Option<String>,
}

impl EngineKvMetadata {
    /// Takes the three keys out of the report, an empty value being none
    /// (`kv_transfer_value`, the registration's reading of the same keys).
    fn take(report: &mut HashMap<String, String>) -> Self {
        let mut take = |key: &str| kv_transfer_value(report.remove(key));
        Self {
            connector: take("kv_connector"),
            role: take("kv_role"),
            engine_id: take("kv_engine_id"),
        }
    }

    /// Whether a rebuild would set a field the operator left unset.
    fn fills_a_field_of(&self, spec: &WorkerSpec) -> bool {
        (self.connector.is_some() && spec.kv_connector.is_none())
            || (self.role.is_some() && spec.kv_role.is_none())
    }

    /// The fields the operator left unset, from the engine's report.
    fn fill_fields(
        &self,
        mut builder: BasicWorkerBuilder,
        spec: &WorkerSpec,
    ) -> BasicWorkerBuilder {
        if let (Some(connector), None) = (&self.connector, &spec.kv_connector) {
            builder = builder.kv_connector(connector);
        }
        if let (Some(role), None) = (&self.role, &spec.kv_role) {
            builder = builder.kv_role(role);
        }
        builder
    }

    /// A reported engine id is the worker's live id, confirmed by this read.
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

type Labels = HashMap<String, String>;

impl UpdateWorkerPropertiesStep {
    /// Project the same labels for the admin cap check and the queued update.
    /// A width change also resizes the discovered window and may restore a
    /// subgroup hidden by an earlier opt-out.
    pub(crate) fn patched_labels(
        worker: &Arc<dyn Worker>,
        patch: &Labels,
    ) -> (Labels, Option<Labels>) {
        let metadata = worker.metadata();
        let existing = &metadata.spec.labels;
        if !DP_WIDTH_LABELS.iter().any(|key| patch.contains_key(*key)) {
            return (merge_labels(existing, patch), None);
        }
        let current = operator_labels(existing, &metadata.discovered_labels);
        let overrides = merge_labels(&current, patch);
        let mut report = engine_report(worker);
        // The registration record can still contain the dedicated KV fields.
        EngineKvMetadata::take(&mut report);
        let width_source = merge_labels(&report, &overrides);
        let ranked = report_for_rank(
            &report,
            worker.dp_rank().zip(worker.dp_size()),
            &width_source,
        );
        let mut labels = merge_labels(&ranked, &overrides);
        // Only a hidden width can reappear from discovery on PATCH.
        labels.retain(|key, _| {
            existing.contains_key(key)
                || patch.contains_key(key)
                || DP_WIDTH_LABELS.contains(&key.as_str())
        });
        (labels, Some(ranked))
    }
}

/// Recover the unsplit engine limits before applying new width overrides.
fn engine_report(worker: &Arc<dyn Worker>) -> HashMap<String, String> {
    worker.as_any().downcast_ref::<BasicWorker>().map_or_else(
        || (*worker.metadata().discovered_labels).clone(),
        BasicWorker::discovered_engine_labels,
    )
}

/// A changed subgroup can be hidden by an opt-out. An updated engine
/// limit can round to the same share. Keep both for the next PATCH.
fn rank_inputs_changed(worker: &Arc<dyn Worker>, fresh: &HashMap<String, String>) -> bool {
    let before = engine_report(worker);
    let metadata = worker.metadata();
    let pinned = |key: &str| {
        metadata
            .spec
            .labels
            .get(key)
            .is_some_and(|value| metadata.discovered_labels.get(key) != Some(value))
    };
    let changed = |key: &str| before.get(key) != fresh.get(key);
    // Either spelling pins the whole window. Replacing a worker for a
    // masked change would clear its overload state.
    DP_WIDTH_LABELS
        .into_iter()
        .any(|key| !pinned(key) && changed(key))
        || (!WINDOW_LABELS.into_iter().any(pinned) && WINDOW_LABELS.into_iter().any(changed))
}

/// Operator-owned values survive a rediscovery or a rank projection.
fn operator_labels(
    current: &HashMap<String, String>,
    discovered: &HashMap<String, String>,
) -> HashMap<String, String> {
    current
        .iter()
        .filter(|(key, value)| discovered.get(*key) != Some(*value))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

/// The engine's fresh report in the worker's rank space. The width comes
/// from the labels the worker's own share was sized with: a DP label the
/// operator set (its value differs from what discovery recorded, or
/// discovery never read it) over the engine's report, so the record and the
/// worker's labels agree on the share whichever side names the width.
fn fresh_in_rank_space(
    worker: &Arc<dyn Worker>,
    fresh: &HashMap<String, String>,
) -> HashMap<String, String> {
    let current = &worker.metadata().spec.labels;
    let before = &worker.metadata().discovered_labels;
    // Resolve the two width labels exactly as the rebuilt worker will.
    let width_source = refreshed_labels(current, before, fresh);
    report_for_rank(fresh, worker.dp_rank().zip(worker.dp_size()), &width_source)
}

/// What a label refresh says, once, of a worker it leaves without a grammar
/// start: the sentence a registration writes of a worker that names none
/// (`unnamed_grammar_start_warning`, which also says which workers a
/// gateway-shaped grammar reaches). It is owed at the refresh that takes the
/// start away (the worker named one before and `labels` name none), and at
/// the first refresh of a worker registered on a read that found nothing (no
/// report is on record), of which a registration says nothing. `None` at a
/// later refresh of the same state: the worker named no start before and its
/// report is on record, so its operator was told.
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

/// The labels a worker carries once its engine reports `fresh`: every label
/// whose value came from discovery (`discovered_before`, still unchanged
/// since) follows the engine, disappearing when the engine no longer reports
/// it; a label the operator set or overrode (its value differs from what
/// discovery read, or discovery never read it) keeps its value; a key the
/// engine reports for the first time is added unless the operator already
/// set it. The result then passes through the merge registration and a
/// label update make (`merge_labels`, the operator's labels on top): a
/// running window the operator set by hand stays the worker's only window,
/// so the engine's figure under the other window name, which the reader
/// would prefer, is not added beside it.
pub(crate) fn refreshed_labels(
    current: &HashMap<String, String>,
    discovered_before: &HashMap<String, String>,
    fresh: &HashMap<String, String>,
) -> HashMap<String, String> {
    let mut labels = current.clone();
    for (key, before) in discovered_before {
        if current.get(key) != Some(before) {
            // The operator overrode (or removed) it: theirs stands.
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
        if !current.contains_key(key)
            && (!discovered_before.contains_key(key) || DP_WIDTH_LABELS.contains(&key.as_str()))
        {
            labels.insert(key.clone(), now.clone());
        }
    }
    merge_labels(&labels, &operator_labels(current, discovered_before))
}

#[cfg(test)]
#[path = "../../../../tests/unit/workflow/steps/local/update_worker_properties/tests/mod.rs"]
mod tests;
