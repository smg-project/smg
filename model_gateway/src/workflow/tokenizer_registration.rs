//! Startup, worker registration and API requests should use this workflow so validation,
//! deduplication and caching agree.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet, VecDeque},
    sync::{Arc, Weak},
    time::Duration,
};

use async_trait::async_trait;
use dashmap::{mapref::entry::Entry, DashMap};
use llm_tokenizer::{
    cache::{CacheConfig, CachedTokenizer},
    chat_template::ChatTemplateLoadError,
    factory,
    registry::{LoadOutcome, TokenizerEntry, TokenizerRegistry},
    traits::Tokenizer,
};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use smg_grpc_client::{tokenizer_bundle, tokenizer_bundle::StreamBundle};
use smg_worker::{
    identity::basic::{is_tls_policy_current, ConnectionMode, RuntimeType, Worker},
    registry::WorkerId,
    worker::{EngineDial, WorkerStatus},
};
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};
use wfaas::{
    BackoffStrategy, FailureAction, RetryPolicy, StepDefinition, StepExecutor, StepId, StepResult,
    WorkflowContext, WorkflowDefinition, WorkflowError, WorkflowResult,
};

use super::{
    data::{require_app_context, TokenizerWorkflowData},
    steps::local::submit_tokenizer_job::tokenizer_source,
    tokenizer_shares::{self, FilesRead},
    worker_events::registered_by_no_workflow,
};
use crate::{
    app_context::AppContext,
    config::{TokenizerCacheConfig, TEMPLATE_PARSER},
    routers::{
        common::snapshot::WorkerRegistry,
        grpc::{
            backend_client::get_backend_client,
            multimodal::{
                load_image_preprocessor_config, load_video_preprocessor_config,
                multimodal_config_from_tekken, MultimodalModelConfig,
            },
        },
    },
    workflow::steps::local::ReleaseTokenizerStep,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerConfigRequest {
    /// Pre-generated UUID for this tokenizer
    pub id: String,
    /// Nonempty, user-provided registry name.
    pub name: String,
    /// Nonempty local path or Hugging Face model ID.
    pub source: String,
    pub chat_template_path: Option<String>,
    /// Enabling L0 or L1 wraps the tokenizer in `CachedTokenizer`.
    #[serde(default)]
    pub cache_config: Option<TokenizerCacheConfig>,
    /// API callers should set this to `true` to fail on duplicate names. By default (`false`),
    /// the step succeeds on a duplicate and uses the existing ID.
    #[serde(default)]
    pub fail_on_duplicate: bool,
    /// Worker registration sets this: a new entry is released with the model's last worker, and a
    /// source that does not load falls back to a gRPC worker's bundle. Startup and operator
    /// requests leave it false.
    #[serde(skip)]
    pub for_worker: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerRemovalRequest {
    /// UUID of the tokenizer to remove
    pub id: String,
}

/// For a served model missing its tokenizer, a recorded failure yields HTTP 503
/// `tokenizer_load_failed` without `Retry-After`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerLoadFailure {
    /// Neither the model card's `tokenizer_path`, the worker labels (`tokenizer_path`, `model_path`, `model_id`) nor the router
    /// flags (`--tokenizer-path`, `--model-path`) supply a nonempty source.
    NoSource,
    /// The registration workflow failed; its error, for the log.
    Failed(String),
    /// The model's tokenizer was removed (`DELETE /v1/tokenizers/{id}`)
    /// while the model is still served; nothing reloads it on its own.
    Removed,
}

impl TokenizerLoadFailure {
    /// Expose only the failure class in responses. Paths and error text belong in the gateway log.
    pub fn reason(&self) -> &'static str {
        match self {
            Self::NoSource => {
                "no tokenizer source in the model card's tokenizer_path, the worker's labels (tokenizer_path, model_path, model_id) or the router configuration"
            }
            Self::Failed(_) => "the load failed; see the gateway log",
            Self::Removed => "the tokenizer was removed; register one again",
        }
    }
}

pub(crate) type TokenizerCandidate = (String, Option<String>);

#[derive(Debug, Clone)]
pub(crate) struct PendingReadyRecovery {
    pub(crate) worker_id: WorkerId,
    pub(crate) worker: Weak<dyn Worker>,
    pub(crate) candidate: TokenizerCandidate,
}

#[derive(Debug)]
pub(crate) struct DeferredReadyRecovery {
    pub(crate) model: String,
    pub(crate) handoff_id: String,
}

enum FailedLoadMode<'a> {
    PickReady {
        error: &'a str,
        is_ready: &'a dyn Fn(&PendingReadyRecovery) -> bool,
    },
    ResolveDeferred {
        is_ready: &'a dyn Fn(&PendingReadyRecovery) -> bool,
    },
    DeferToEvents {
        error: &'a str,
    },
}

impl<'a> FailedLoadMode<'a> {
    fn error(&self) -> Option<&'a str> {
        match self {
            Self::PickReady { error, .. } | Self::DeferToEvents { error } => Some(error),
            Self::ResolveDeferred { .. } => None,
        }
    }
}

#[derive(Clone, Copy)]
enum CompletionKind {
    LoadSuccess,
    RestoreSuccess,
    RestoreCancel,
}

enum TerminalWarning {
    Removed,
    NoSource,
    Failed(String),
}

#[derive(Debug, Default)]
struct ModelLoadState {
    in_flight: u32,
    pending_restores: u32,
    failure: Option<TokenizerLoadFailure>,
    removed_during_flight: bool,
    pending_failure: Option<TokenizerLoadFailure>,
    handoff_job_id: Option<String>,
    deferred_error: Option<String>,
    active_candidates: HashMap<String, TokenizerCandidate>,
    pending_recoveries: VecDeque<PendingReadyRecovery>,
    reconcile_armed_workers: HashMap<WorkerId, Weak<dyn Worker>>,
}

impl ModelLoadState {
    fn has_active(&self) -> bool {
        self.in_flight > 0 || self.pending_restores > 0
    }

    fn is_removed(&self) -> bool {
        self.removed_during_flight || matches!(self.failure, Some(TokenizerLoadFailure::Removed))
    }

    fn note_pending_failure(&mut self, failure: TokenizerLoadFailure) {
        if let TokenizerLoadFailure::Failed(ref err) = failure {
            if self.deferred_error.is_some() {
                self.deferred_error = Some(err.clone());
            }
        }
        self.pending_failure = Some(failure);
    }

    fn clear_flight(&mut self) {
        self.removed_during_flight = false;
        self.pending_failure = None;
        self.handoff_job_id = None;
        self.deferred_error = None;
        self.active_candidates.clear();
        self.pending_recoveries.clear();
        self.reconcile_armed_workers.clear();
    }

    fn retire_job(&mut self, job_id: Option<&str>) {
        if let Some(id) = job_id {
            self.active_candidates.remove(id);
            if self.handoff_job_id.as_deref() == Some(id) {
                self.handoff_job_id = None;
                self.deferred_error = None;
            }
        }
    }

    fn set_terminal(&mut self, failure: TokenizerLoadFailure) -> bool {
        let newly = self.failure.as_ref() != Some(&failure);
        self.failure = Some(failure);
        newly
    }

    fn remember_ready_recovery(&mut self, recovery: PendingReadyRecovery) {
        self.pending_recoveries
            .retain(|r| r.worker.strong_count() > 0);
        if let Some(slot) = self
            .pending_recoveries
            .iter_mut()
            .find(|r| r.worker_id == recovery.worker_id)
        {
            *slot = recovery;
        } else {
            self.pending_recoveries.push_back(recovery);
        }
    }

    fn take_ready_handoff(
        &mut self,
        is_ready: &dyn Fn(&PendingReadyRecovery) -> bool,
    ) -> Option<(String, TokenizerCandidate)> {
        while let Some(r) = self.pending_recoveries.pop_front() {
            if is_ready(&r) {
                self.reconcile_armed_workers.insert(r.worker_id, r.worker);
                self.pending_recoveries
                    .retain(|x| x.candidate != r.candidate);
                let handoff_id = TokenizerRegistry::generate_id();
                self.in_flight = 1;
                self.handoff_job_id = Some(handoff_id.clone());
                self.deferred_error = None;
                self.pending_failure = None;
                self.active_candidates.clear();
                self.active_candidates
                    .insert(handoff_id.clone(), r.candidate.clone());
                return Some((handoff_id, r.candidate));
            }
        }
        None
    }
}

/// Tracks a tokenizer put-back from removal through completion so concurrent completions do not
/// declare a terminal failure while the entry is only transiently absent.
pub(crate) struct PendingRestoreGuard {
    app_context: Arc<AppContext>,
    model: String,
    active: bool,
}

impl PendingRestoreGuard {
    #[cfg(test)]
    pub(crate) fn begin(app_context: Arc<AppContext>, model: &str) -> Self {
        app_context.tokenizer_load_failures.restore_started(model);
        Self {
            app_context,
            model: model.to_owned(),
            active: true,
        }
    }

    /// Run `take` under the model's failure-state lock and reserve a restore only when an entry
    /// is taken and `needs_restore` still holds.
    pub(crate) fn take_for_release<T>(
        app_context: Arc<AppContext>,
        model: &str,
        take: impl FnOnce() -> Option<T>,
        needs_restore: impl FnOnce() -> bool,
    ) -> Option<(T, Option<Self>)> {
        let (taken, reserved) =
            app_context
                .tokenizer_load_failures
                .take_for_restore(model, take, needs_restore)?;
        let guard = reserved.then(|| Self {
            app_context,
            model: model.to_owned(),
            active: true,
        });
        Some((taken, guard))
    }

    pub(crate) fn finish_success(mut self) {
        self.active = false;
        self.app_context.tokenizer_load_failures.finish_completion(
            &self.app_context.tokenizer_registry,
            &self.app_context.worker_registry,
            &self.model,
            None,
            CompletionKind::RestoreSuccess,
        );
    }

    pub(crate) fn finish_failed(mut self, error: &str) {
        self.active = false;
        self.app_context
            .tokenizer_load_failures
            .finish_restore_failed(
                &self.app_context.tokenizer_registry,
                &self.app_context.worker_registry,
                &self.model,
                error,
            );
    }
}

impl Drop for PendingRestoreGuard {
    fn drop(&mut self) {
        if self.active {
            self.app_context.tokenizer_load_failures.finish_completion(
                &self.app_context.tokenizer_registry,
                &self.app_context.worker_registry,
                &self.model,
                None,
                CompletionKind::RestoreCancel,
            );
        }
    }
}

/// A model is pending while any accepted load is in flight, regardless of earlier failures.
/// With autoload enabled, requests for a served model missing its tokenizer get a retry hint
/// unless a [`TokenizerLoadFailure`] is recorded.
#[derive(Debug, Default)]
pub struct TokenizerLoadFailures {
    by_model: DashMap<String, ModelLoadState>,
    deferred_recoveries: Mutex<Option<mpsc::UnboundedSender<DeferredReadyRecovery>>>,
}

impl TokenizerLoadFailures {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn attach_deferred_recoveries(
        &self,
    ) -> mpsc::UnboundedReceiver<DeferredReadyRecovery> {
        let (tx, rx) = mpsc::unbounded_channel();
        *self.deferred_recoveries.lock() = Some(tx);
        rx
    }

    fn send_deferred_recovery(&self, deferred: DeferredReadyRecovery) -> bool {
        let mut guard = self.deferred_recoveries.lock();
        let Some(tx) = guard.as_ref() else {
            return false;
        };
        if tx.send(deferred).is_ok() {
            return true;
        }
        *guard = None;
        false
    }

    #[cfg(test)]
    fn restore_started(&self, model: &str) {
        let mut state = self.by_model.entry(model.to_string()).or_default();
        state.pending_restores += 1;
    }

    fn take_for_restore<T>(
        &self,
        model: &str,
        take: impl FnOnce() -> Option<T>,
        needs_restore: impl FnOnce() -> bool,
    ) -> Option<(T, bool)> {
        let entry = self.by_model.entry(model.to_owned());
        let taken = take()?;
        let reserve = needs_restore();
        if reserve {
            entry.or_default().pending_restores += 1;
        }
        Some((taken, reserve))
    }

    /// Count an untracked load and clear any prior failure; pair with
    /// [`note_tokenizer_load_outcome`]. Internal queue jobs call `load_started_job`.
    pub fn load_started(&self, model: &str) {
        let mut state = self.by_model.entry(model.to_string()).or_default();
        state.in_flight += 1;
        state.failure = None;
        state.removed_during_flight = false;
    }

    pub(crate) fn load_started_job(&self, model: &str, job_id: &str, cand: TokenizerCandidate) {
        let mut state = self.by_model.entry(model.to_string()).or_default();
        if state.handoff_job_id.as_deref() == Some(job_id) {
            state.handoff_job_id = None;
            state.deferred_error = None;
        } else {
            state.in_flight += 1;
            state.failure = None;
            state.removed_during_flight = false;
        }
        state.active_candidates.insert(job_id.to_owned(), cand);
    }

    /// Returns `true` when no loads remain for this model, including when [`Self::load_started`]
    /// was never called. In that case this creates no state.
    #[deprecated(
        since = "1.18.0",
        note = "use `note_tokenizer_load_outcome`, which finalizes loads and deletion markers atomically"
    )]
    pub fn load_ended(&self, model: &str) -> bool {
        let mut warn_removed = false;
        let Some(mut state) = self.by_model.get_mut(model) else {
            return true;
        };
        state.in_flight = state.in_flight.saturating_sub(1);
        let last = !state.has_active();
        if last {
            let removed = state.is_removed();
            state.clear_flight();
            if removed {
                warn_removed = state.set_terminal(TokenizerLoadFailure::Removed);
            }
        }
        drop(state);
        self.forget_if_blank(model);
        if warn_removed {
            warn_tokenizer_removed(model);
        }
        last
    }

    /// Defer [`TokenizerLoadFailure::NoSource`] and [`TokenizerLoadFailure::Failed`] while a load
    /// or restore is active. Otherwise return `true` only when the failure changes or first appears.
    pub fn record(&self, model: &str, failure: TokenizerLoadFailure) -> bool {
        let mut state = self.by_model.entry(model.to_string()).or_default();
        if state.has_active() {
            if matches!(
                failure,
                TokenizerLoadFailure::NoSource | TokenizerLoadFailure::Failed(_)
            ) {
                state.note_pending_failure(failure);
            }
            return false;
        }
        let newly = state.failure.as_ref() != Some(&failure);
        state.failure = Some(failure);
        newly
    }

    pub(crate) fn record_removed(&self, model: &str) -> bool {
        let mut state = self.by_model.entry(model.to_string()).or_default();
        state.pending_recoveries.clear();
        state.reconcile_armed_workers.clear();
        if state.has_active() {
            state.removed_during_flight = true;
            state.pending_failure = None;
            return false;
        }
        let newly = state.failure.as_ref() != Some(&TokenizerLoadFailure::Removed);
        state.failure = Some(TokenizerLoadFailure::Removed);
        newly
    }

    /// Clear a recorded failure without disturbing in-flight load or deletion state.
    #[deprecated(
        since = "1.18.0",
        note = "use `note_tokenizer_load_outcome`, which preserves deletion markers under the entry lock"
    )]
    pub fn clear(&self, model: &str) -> bool {
        let Some(mut state) = self.by_model.get_mut(model) else {
            return false;
        };
        let had = state.failure.take().is_some();
        if !state.has_active() {
            state.clear_flight();
        }
        drop(state);
        self.forget_if_blank(model);
        had
    }

    /// Remove idle state for `model`, or clear stale in-flight failure markers and deferred
    /// recoveries while preserving active load and restore counts, only when `should_clear` still
    /// holds under the entry lock.
    pub(crate) fn clear_if_idle(&self, model: &str, should_clear: impl FnOnce() -> bool) -> bool {
        let Entry::Occupied(mut entry) = self.by_model.entry(model.to_owned()) else {
            return false;
        };
        if !should_clear() {
            return false;
        }
        let state = entry.get_mut();
        if state.deferred_error.take().is_some() {
            state.handoff_job_id = None;
            state.in_flight = state.in_flight.saturating_sub(1);
        }
        if !state.has_active() {
            entry.remove();
            return true;
        }
        state.removed_during_flight = false;
        state.pending_failure = None;
        state.failure = None;
        state.pending_recoveries.clear();
        state.reconcile_armed_workers.clear();
        false
    }

    /// The model's recorded failure, unless a load or restore is active.
    pub fn get(&self, model: &str) -> Option<TokenizerLoadFailure> {
        self.by_model
            .get(model)
            .filter(|state| !state.has_active())
            .and_then(|state| state.failure.clone())
    }

    /// Whether an automatic reload must skip `model`: a load or restore is active, or it was removed.
    #[cfg(test)]
    pub(crate) fn blocks_auto_reload(&self, model: &str) -> bool {
        self.by_model
            .get(model)
            .is_some_and(|state| state.has_active() || state.is_removed())
    }

    pub(crate) fn blocks_no_source_reconcile(&self, model: &str) -> bool {
        self.by_model.get(model).is_some_and(|state| {
            state.has_active() || state.is_removed() || state.failure.is_some()
        })
    }

    /// Skip reconciliation for `model` only if removed or the same `(source, tpl)` is in flight.
    #[cfg(test)]
    pub(crate) fn blocks_reconcile(&self, model: &str, source: &str, tpl: Option<&str>) -> bool {
        !self.should_submit_reconcile(model, source, tpl, None)
    }

    /// Return `true` to submit immediately; while the same `(source, tpl)` is in flight, arm at
    /// most one `ready_recovery` per worker instance per failure chain and return `false`.
    pub(crate) fn should_submit_reconcile(
        &self,
        model: &str,
        source: &str,
        tpl: Option<&str>,
        ready_recovery: Option<PendingReadyRecovery>,
    ) -> bool {
        let Some(mut s) = self.by_model.get_mut(model) else {
            return true;
        };
        if s.is_removed() {
            return false;
        }
        let same_in_flight = s.in_flight > 0
            && s.active_candidates
                .values()
                .any(|(src, t)| src == source && t.as_deref() == tpl);
        if same_in_flight {
            if let Some(recovery) = ready_recovery {
                let already_armed = s
                    .reconcile_armed_workers
                    .get(&recovery.worker_id)
                    .is_some_and(|armed| Weak::ptr_eq(armed, &recovery.worker));
                if !already_armed {
                    s.reconcile_armed_workers
                        .insert(recovery.worker_id.clone(), Weak::clone(&recovery.worker));
                    s.remember_ready_recovery(recovery);
                }
            }
            return false;
        }
        true
    }

    /// Return `true` to submit immediately; if a load or restore is active, remember `recovery`
    /// under lock.
    pub(crate) fn should_submit_ready_recovery(
        &self,
        model: &str,
        recovery: PendingReadyRecovery,
    ) -> bool {
        let Some(mut s) = self.by_model.get_mut(model) else {
            return true;
        };
        if s.is_removed() {
            return false;
        }
        if !s.has_active() {
            return true;
        }
        s.remember_ready_recovery(recovery);
        false
    }

    /// Finalize a successful load under the entry lock, retiring `job_id`'s candidate and
    /// preserving [`TokenizerLoadFailure::Removed`], [`TokenizerLoadFailure::NoSource`], or an
    /// overlapping [`TokenizerLoadFailure::Failed`] while `model` is absent from `registry`.
    pub(crate) fn finish_successful_load(
        &self,
        registry: &TokenizerRegistry,
        workers: &WorkerRegistry,
        model: &str,
        job_id: Option<&str>,
    ) {
        self.finish_completion(
            registry,
            workers,
            model,
            job_id,
            CompletionKind::LoadSuccess,
        );
    }

    fn finish_completion(
        &self,
        registry: &TokenizerRegistry,
        workers: &WorkerRegistry,
        model: &str,
        job_id: Option<&str>,
        kind: CompletionKind,
    ) {
        let mut warning = None;
        let Some(mut s) = self.by_model.get_mut(model) else {
            return;
        };
        match kind {
            CompletionKind::LoadSuccess => {
                s.retire_job(job_id);
                s.in_flight = s.in_flight.saturating_sub(1);
            }
            CompletionKind::RestoreSuccess | CompletionKind::RestoreCancel => {
                s.pending_restores = s.pending_restores.saturating_sub(1);
            }
        }
        if matches!(kind, CompletionKind::RestoreCancel) && s.has_active() {
            return;
        }
        let published = registry.contains(model);
        let removed = s.is_removed();
        if published {
            s.failure = None;
            s.removed_during_flight = false;
            s.pending_failure = None;
            s.pending_recoveries.clear();
            s.reconcile_armed_workers.clear();
            if !s.has_active() {
                s.clear_flight();
            }
        } else if removed {
            s.pending_recoveries.clear();
            s.reconcile_armed_workers.clear();
            if s.has_active() {
                s.removed_during_flight = true;
            } else {
                s.clear_flight();
                if workers.contains_canonical_model(model) {
                    if s.set_terminal(TokenizerLoadFailure::Removed) {
                        warning = Some(TerminalWarning::Removed);
                    }
                } else {
                    s.failure = None;
                }
            }
        } else if let Some(pending) = s.pending_failure.clone() {
            if !s.has_active() {
                if let TokenizerLoadFailure::Failed(ref err) = pending {
                    if self.try_defer_failed_load(&mut s, model, err) {
                        s.pending_failure = None;
                        return;
                    }
                }
                s.clear_flight();
                if workers.contains_canonical_model(model) {
                    if s.set_terminal(pending.clone()) {
                        warning = Some(warning_for_failure(pending));
                    }
                } else {
                    s.failure = None;
                }
            }
        } else if matches!(kind, CompletionKind::RestoreCancel) {
            if let Some(TokenizerLoadFailure::Failed(err)) = s.failure.clone() {
                if workers.contains_canonical_model(model)
                    && self.try_defer_failed_load(&mut s, model, &err)
                {
                    return;
                }
            }
            s.clear_flight();
            if !workers.contains_canonical_model(model) {
                s.failure = None;
            }
        } else {
            s.failure = None;
            if !s.has_active() {
                s.clear_flight();
            }
        }
        drop(s);
        self.forget_if_blank(model);
        emit_terminal_warning(model, warning);
    }

    fn finish_restore_failed(
        &self,
        registry: &TokenizerRegistry,
        workers: &WorkerRegistry,
        model: &str,
        error: &str,
    ) {
        let mut warning = None;
        if let Some(mut s) = self.by_model.get_mut(model) {
            s.pending_restores = s.pending_restores.saturating_sub(1);
            if s.has_active() {
                s.note_pending_failure(TokenizerLoadFailure::Failed(error.to_owned()));
                return;
            }
            let published = registry.contains(model);
            let removed = s.is_removed();
            if !published && !removed && self.try_defer_failed_load(&mut s, model, error) {
                s.pending_failure = None;
                return;
            }
            s.clear_flight();
            if published {
                s.failure = None;
            } else if workers.contains_canonical_model(model) {
                let failure = if removed {
                    TokenizerLoadFailure::Removed
                } else {
                    TokenizerLoadFailure::Failed(error.to_owned())
                };
                if s.set_terminal(failure.clone()) {
                    warning = Some(warning_for_failure(failure));
                }
            } else {
                s.failure = None;
            }
        }
        self.forget_if_blank(model);
        emit_terminal_warning(model, warning);
    }

    /// Resolve a failed load under the entry lock: retire `job_id`'s candidate, hand off to the
    /// oldest standing `Ready` recovery if last, or finish and record terminal failure.
    pub(crate) fn finish_failed_load(
        &self,
        registry: &TokenizerRegistry,
        workers: &WorkerRegistry,
        model: &str,
        job_id: Option<&str>,
        error: &str,
        is_ready: impl Fn(&PendingReadyRecovery) -> bool,
    ) -> Option<(String, TokenizerCandidate)> {
        self.resolve_failed_load(
            registry,
            workers,
            model,
            job_id,
            FailedLoadMode::PickReady {
                error,
                is_ready: &is_ready,
            },
        )
    }

    /// Revalidate and finish a deferred failure handed off from `note_tokenizer_load_outcome`.
    pub(crate) fn finish_deferred_failed_load(
        &self,
        registry: &TokenizerRegistry,
        workers: &WorkerRegistry,
        deferred: &DeferredReadyRecovery,
        is_ready: impl Fn(&PendingReadyRecovery) -> bool,
    ) -> Option<(String, TokenizerCandidate)> {
        self.resolve_failed_load(
            registry,
            workers,
            &deferred.model,
            Some(&deferred.handoff_id),
            FailedLoadMode::ResolveDeferred {
                is_ready: &is_ready,
            },
        )
    }

    fn finish_untracked_failed_load(
        &self,
        registry: &TokenizerRegistry,
        workers: &WorkerRegistry,
        model: &str,
        error: &str,
    ) {
        let _ = self.resolve_failed_load(
            registry,
            workers,
            model,
            None,
            FailedLoadMode::DeferToEvents { error },
        );
    }

    fn try_defer_failed_load(&self, state: &mut ModelLoadState, model: &str, error: &str) -> bool {
        state
            .pending_recoveries
            .retain(|r| r.worker.strong_count() > 0);
        if state.pending_recoveries.is_empty() {
            return false;
        }
        let handoff_id = TokenizerRegistry::generate_id();
        if !self.send_deferred_recovery(DeferredReadyRecovery {
            model: model.to_owned(),
            handoff_id: handoff_id.clone(),
        }) {
            return false;
        }
        state.in_flight = 1;
        state.handoff_job_id = Some(handoff_id);
        state.deferred_error = Some(error.to_owned());
        true
    }

    fn resolve_failed_load(
        &self,
        registry: &TokenizerRegistry,
        workers: &WorkerRegistry,
        model: &str,
        job_id: Option<&str>,
        mode: FailedLoadMode<'_>,
    ) -> Option<(String, TokenizerCandidate)> {
        let mut warn_removed = false;
        let mut warn_failed = None;
        let mut debug_unserved = None;
        if let Some(mut s) = self.by_model.get_mut(model) {
            let error = match mode.error() {
                Some(error) => Cow::Borrowed(error),
                None => {
                    if s.handoff_job_id.as_deref() != job_id {
                        return None;
                    }
                    Cow::Owned(s.deferred_error.take()?)
                }
            };
            s.retire_job(job_id);
            let remaining_active = s.in_flight.saturating_sub(1) + s.pending_restores;
            if remaining_active > 0 {
                s.note_pending_failure(TokenizerLoadFailure::Failed(error.into_owned()));
                s.in_flight = s.in_flight.saturating_sub(1);
                return None;
            }
            if matches!(mode, FailedLoadMode::DeferToEvents { .. }) && s.handoff_job_id.is_some() {
                return None;
            }
            let published = registry.contains(model);
            let removed = s.is_removed();
            if !published && !removed {
                match mode {
                    FailedLoadMode::PickReady { is_ready, .. }
                    | FailedLoadMode::ResolveDeferred { is_ready } => {
                        if let Some(handoff) = s.take_ready_handoff(is_ready) {
                            return Some(handoff);
                        }
                    }
                    FailedLoadMode::DeferToEvents { .. } => {
                        if s.in_flight == 1 && self.try_defer_failed_load(&mut s, model, &error) {
                            s.pending_failure = None;
                            return None;
                        }
                    }
                }
            }
            s.in_flight = 0;
            s.clear_flight();
            if published {
                s.failure = None;
            } else if workers.contains_canonical_model(model) {
                let failure = if removed {
                    TokenizerLoadFailure::Removed
                } else {
                    TokenizerLoadFailure::Failed(error.as_ref().to_owned())
                };
                let newly = s.set_terminal(failure);
                warn_removed = removed && newly;
                if !removed && newly {
                    warn_failed = Some(error.into_owned());
                }
            } else {
                s.failure = None;
                debug_unserved = Some(error.into_owned());
            }
            drop(s);
            self.forget_if_blank(model);
        } else if let Some(error) = mode.error().filter(|_| !registry.contains(model)) {
            if workers.contains_canonical_model(model) {
                if self.record(model, TokenizerLoadFailure::Failed(error.to_owned())) {
                    warn_failed = Some(error.to_owned());
                }
            } else {
                debug_unserved = Some(error.to_owned());
            }
        }
        if warn_removed {
            warn_tokenizer_removed(model);
        } else if let Some(err) = warn_failed {
            warn_tokenizer_failed(model, &err);
        } else if let Some(err) = debug_unserved {
            debug!(
                name = %model,
                error = %err,
                "Tokenizer load failed for a name no served model carries; nothing to record"
            );
        }
        None
    }

    pub(crate) fn abort_handoff(
        &self,
        registry: &TokenizerRegistry,
        workers: &WorkerRegistry,
        model: &str,
        job_id: &str,
        error: &str,
    ) {
        let mut warn_removed = false;
        let mut warn_failed = false;
        if let Some(mut s) = self.by_model.get_mut(model) {
            if s.handoff_job_id.as_deref() != Some(job_id) {
                return;
            }
            s.retire_job(Some(job_id));
            s.in_flight = s.in_flight.saturating_sub(1);
            if s.has_active() {
                s.note_pending_failure(TokenizerLoadFailure::Failed(error.to_owned()));
                return;
            }
            let removed = s.is_removed();
            s.clear_flight();
            if !registry.contains(model) && workers.contains_canonical_model(model) {
                let failure = if removed {
                    TokenizerLoadFailure::Removed
                } else {
                    TokenizerLoadFailure::Failed(error.to_owned())
                };
                let newly = s.set_terminal(failure);
                warn_removed = removed && newly;
                warn_failed = !removed && newly;
            } else {
                s.failure = None;
            }
        }
        self.forget_if_blank(model);
        if warn_removed {
            warn_tokenizer_removed(model);
        } else if warn_failed {
            warn_tokenizer_failed(model, error);
        }
    }

    /// Models holding a terminal failure or an in-flight failure marker to reconcile.
    pub(crate) fn failed_models(&self) -> Vec<String> {
        self.by_model
            .iter()
            .filter(|entry| {
                let state = entry.value();
                (!state.has_active() && state.failure.is_some())
                    || state.removed_during_flight
                    || state.pending_failure.is_some()
                    || state.deferred_error.is_some()
            })
            .map(|entry| entry.key().clone())
            .collect()
    }

    fn forget_if_blank(&self, model: &str) {
        self.by_model.remove_if(model, |_, state| {
            !state.has_active() && state.failure.is_none()
        });
    }
}

fn warning_for_failure(failure: TokenizerLoadFailure) -> TerminalWarning {
    match failure {
        TokenizerLoadFailure::Removed => TerminalWarning::Removed,
        TokenizerLoadFailure::NoSource => TerminalWarning::NoSource,
        TokenizerLoadFailure::Failed(err) => TerminalWarning::Failed(err),
    }
}

fn emit_terminal_warning(model: &str, warning: Option<TerminalWarning>) {
    match warning {
        Some(TerminalWarning::Removed) => warn_tokenizer_removed(model),
        Some(TerminalWarning::NoSource) => warn_tokenizer_no_source(model),
        Some(TerminalWarning::Failed(err)) => warn_tokenizer_failed(model, &err),
        None => {}
    }
}

fn warn_tokenizer_failed(model: &str, error: &str) {
    warn!(
        model = %model,
        error = %error,
        "Tokenizer load failed for a served model; its requests answer 503 tokenizer_load_failed until a tokenizer is registered"
    );
}

fn warn_tokenizer_removed(model: &str) {
    warn!(
        model = %model,
        "Tokenizer removed for a served model; its requests answer 503 tokenizer_load_failed until a tokenizer is registered"
    );
}

fn warn_tokenizer_no_source(model: &str) {
    warn!(
        model = %model,
        "No tokenizer source for a served model; its requests answer 503 tokenizer_load_failed until a tokenizer is registered"
    );
}

/// Call when an untracked registration job ends. Success clears any recorded failure once `model`
/// is published; if absent on the last completion for a canonically served model, it promotes any
/// pending [`TokenizerLoadFailure::Removed`], [`TokenizerLoadFailure::NoSource`], or overlapping
/// [`TokenizerLoadFailure::Failed`]. Failure hands off queued `Ready` recoveries to the
/// worker-event task when running, or records on the last load in flight for a served model.
pub fn note_tokenizer_load_outcome(
    failures: &TokenizerLoadFailures,
    registry: &TokenizerRegistry,
    workers: &WorkerRegistry,
    model: &str,
    result: &Result<String, String>,
) {
    match result {
        Ok(_) => failures.finish_successful_load(registry, workers, model, None),
        Err(error) => failures.finish_untracked_failed_load(registry, workers, model, error),
    }
}

/// Record [`TokenizerLoadFailure::Removed`] for a canonically served model when no load or
/// restore is active.
pub fn note_tokenizer_removed(
    failures: &TokenizerLoadFailures,
    workers: &WorkerRegistry,
    name: &str,
) {
    if workers.contains_canonical_model(name) && failures.record_removed(name) {
        warn_tokenizer_removed(name);
    }
}

pub struct LoadTokenizerStep;

#[async_trait]
impl StepExecutor<TokenizerWorkflowData> for LoadTokenizerStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<TokenizerWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let config = &context.data.config;
        let app_context = require_app_context(context.data.app_context.as_ref())?.clone();

        info!(
            "Loading tokenizer '{}' (id: {}) from source: {}{}",
            config.name,
            config.id,
            config.source,
            if config.cache_config.is_some() {
                " with caching"
            } else {
                ""
            }
        );

        let id = config.id.clone();
        let name = config.name.clone();
        let source = config.source.clone();
        let chat_template = config.chat_template_path.clone();
        let cache_config = config.cache_config.clone();
        let for_worker = config.for_worker;
        let attempt = for_worker.then(|| context.attempt());

        let _unpublished_guard = UnpublishedGuard(&app_context, &id);
        let template = chat_template.as_deref();
        let replace = |existing: &TokenizerEntry| {
            for_worker && should_replace(&app_context, existing, Some((&source, template)))
        };
        let result = app_context
            .tokenizer_registry
            .load_or_replace(&id, &name, &source, template, replace, || {
                let source = source.clone();
                let chat_template = chat_template.clone();
                let cache_cfg = cache_config.clone();
                let app_context = app_context.clone();
                let name = name.clone();
                let id = id.clone();
                async move {
                    let tokenizer = load_tokenizer(
                        &app_context,
                        &id,
                        &name,
                        &source,
                        chat_template.as_deref(),
                        cache_cfg,
                        attempt,
                    )
                    .await?;
                    // Record ownership under the per-name lock before publication so readers
                    // can identify worker-loaded entries as soon as they appear.
                    if for_worker {
                        app_context.worker_loaded_tokenizers.insert(id);
                    }
                    Ok(tokenizer)
                }
            })
            .await;

        match result {
            Ok((outcome, replaced_id)) => {
                if let Some(old_id) = replaced_id {
                    drop(UnpublishedGuard(&app_context, &old_id));
                }
                let vocab_size = note_load_outcome(&app_context, config, &outcome)?;
                // Recheck after publication. If the last worker left mid-load, its removal
                // could not release the unpublished entry.
                if for_worker && matches!(outcome, LoadOutcome::Loaded { .. }) {
                    ReleaseTokenizerStep::release_if_unserved(&app_context, &name);
                }

                if let Some(size) = vocab_size {
                    context.data.vocab_size = Some(size);
                }

                Ok(StepResult::Success)
            }
            Err(e) => {
                error!("Failed to load tokenizer '{}': {}", name, e);
                Err(WorkflowError::StepFailed {
                    step_id: StepId::new("load_tokenizer"),
                    message: e.to_string(),
                })
            }
        }
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        true
    }
}

/// Try a local path or Hugging Face first. On failure only a worker's load, which gives its
/// `worker_attempt`, tries a gRPC worker bundle: a startup or operator source loads or fails.
/// With remote code enabled, a `ChatTemplateLoadError` skips the fallback even for
/// an untrusted registration source.
async fn load_tokenizer(
    app_context: &AppContext,
    tokenizer_id: &str,
    model_id: &str,
    source: &str,
    chat_template: Option<&str>,
    cache_cfg: Option<TokenizerCacheConfig>,
    worker_attempt: Option<u32>,
) -> Result<Arc<dyn Tokenizer>, String> {
    let config = &app_context.router_config;
    // Only the source selected at startup may execute checkpoint code.
    let trust_remote_code = config.trust_remote_code.then(|| {
        config
            .tokenizer_path
            .as_deref()
            .or(config.model_path.as_deref())
            == Some(source)
    });
    let base_tokenizer = match load_from_source_with_multimodal(
        source,
        chat_template,
        trust_remote_code,
    )
    .await
    {
        Ok((tokenizer, preloaded)) => {
            match preloaded {
                PreloadedMultimodal::Config(cfg) => {
                    app_context
                        .multimodal_config_registry
                        .insert(tokenizer_id.to_string(), cfg);
                    info!(
                        tokenizer_id = %tokenizer_id,
                        tokenizer_name = %model_id,
                        "Preloaded multimodal config from tekken.json snapshot"
                    );
                }
                PreloadedMultimodal::PinnedHubConfig { revision, subdir } => {
                    app_context
                        .multimodal_config_registry
                        .register_pinned_hub_config(tokenizer_id.to_string(), revision, subdir);
                }
                PreloadedMultimodal::ConfigJsonOnly => {
                    app_context
                        .multimodal_config_registry
                        .register_config_json_only(tokenizer_id.to_string());
                }
            }
            tokenizer
        }
        Err(error) if trust_remote_code.is_some() && error.is::<ChatTemplateLoadError>() => {
            return Err(error.to_string())
        }
        Err(local_err) => {
            debug!("Local tokenizer load failed for source '{source}': {local_err:?}");
            let Some(attempt) = worker_attempt else {
                return Err(local_err.to_string());
            };

            fetch_tokenizer_from_worker(
                app_context,
                tokenizer_id,
                model_id,
                chat_template,
                attempt,
            )
            .await
            .map_err(|worker_err| {
                format!(
                    "Failed to load tokenizer locally ({local_err}) and remotely from worker ({worker_err})"
                )
            })?
        }
    };

    Ok(with_optional_cache(base_tokenizer, cache_cfg))
}

struct UnpublishedGuard<'a>(&'a AppContext, &'a str);
impl Drop for UnpublishedGuard<'_> {
    fn drop(&mut self) {
        if !self.0.tokenizer_registry.contains_id(self.1) {
            self.0.multimodal_config_registry.remove(self.1);
            self.0.worker_loaded_tokenizers.remove(self.1);
        }
    }
}

/// Whether a worker-owned entry is no longer named by any live worker and `incoming` is.
pub(super) fn should_replace(
    app_context: &AppContext,
    existing: &TokenizerEntry,
    incoming: Option<(&str, Option<&str>)>,
) -> bool {
    let existing_template = app_context.tokenizer_registry.chat_template(&existing.id);
    if !app_context.worker_loaded_tokenizers.contains(&existing.id)
        || incoming == Some((existing.source.as_str(), existing_template.as_deref()))
    {
        return false;
    }
    let workers = &app_context.worker_registry;
    let router = &app_context.router_config;
    let router_tok = router.tokenizer_path.as_deref();
    let router_model = router.model_path.as_deref();
    let router_template = router.chat_template.as_deref();
    let mut replacement_named = false;
    for worker in workers.get_canonical_by_model(&existing.name).iter() {
        let worker_id = workers.get_id_by_url(worker.url());
        let Some(worker_id) = worker_id.filter(|_| worker.connection_mode().uses_grpc_pipeline())
        else {
            continue;
        };
        let imported = registered_by_no_workflow(app_context, &worker_id);
        let cards = worker.models();
        let card = cards.iter().find(|card| card.id == existing.name);
        let card_path = card.and_then(|card| card.tokenizer_path.as_deref());
        let fallback = (imported && card.is_some()).then_some(existing.name.as_str());
        let labels = &worker.metadata().spec.labels;
        let Some(source) = tokenizer_source(card_path, labels, router_tok, router_model, fallback)
        else {
            continue;
        };
        let card_template = card.and_then(|card| card.chat_template.as_deref());
        let alt_tpl = card_template.filter(|_| imported).and(router_template);
        let expected = card_template.or(router_template);
        let has_tpl = |tpl| tpl == expected || alt_tpl.is_some_and(|r| tpl == Some(r));
        if source == existing.source && has_tpl(existing_template.as_deref()) {
            return false;
        }
        replacement_named |= incoming.is_none_or(|(src, tpl)| source == src && has_tpl(tpl));
    }
    replacement_named
}

enum PreloadedMultimodal {
    Config(Arc<MultimodalModelConfig>),
    PinnedHubConfig { revision: String, subdir: String },
    ConfigJsonOnly,
}

/// Load a tokenizer from a local or Hub source and map its `ModelConfigSource` to registration
/// state: preload from `TekkenFile` (propagating errors to worker fallback), pin Hub configs
/// (refusing a nested subdir on a non-commit revision), or record `ConfigJsonOnly`.
async fn load_from_source_with_multimodal(
    source: &str,
    chat_template: Option<&str>,
    trust_remote_code: Option<bool>,
) -> anyhow::Result<(Arc<dyn Tokenizer>, PreloadedMultimodal)> {
    let loaded =
        load_from_source_with_config_source(source, chat_template, trust_remote_code).await?;
    let preloaded = match loaded.config_source {
        factory::ModelConfigSource::TekkenFile(tekken_path) => {
            PreloadedMultimodal::Config(Arc::new(
                on_the_pool(move || multimodal_config_from_tekken(&tekken_path))
                    .await
                    .map_err(|e| {
                        anyhow::anyhow!(
                            "failed to derive multimodal config from tekken.json snapshot: {e}"
                        )
                    })?,
            ))
        }
        factory::ModelConfigSource::PinnedHubConfig { revision, subdir } => {
            // Lazy loading reads `snapshots/<revision>/<subdir>`, which requires a commit SHA.
            if !subdir.is_empty()
                && (revision.is_empty() || !revision.bytes().all(|b| b.is_ascii_hexdigit()))
            {
                anyhow::bail!(
                    "Hub model '{source}' keeps its config in '{subdir}' at revision \
                     '{revision}', which is not a commit"
                );
            }
            PreloadedMultimodal::PinnedHubConfig { revision, subdir }
        }
        factory::ModelConfigSource::ConfigJson | factory::ModelConfigSource::None => {
            PreloadedMultimodal::ConfigJsonOnly
        }
    };
    Ok((loaded.tokenizer, preloaded))
}

/// [`tokenizer_shares`] rereads files to check for reuse, avoiding a second parse on a hit.
/// With remote code disabled (`None`), the factory skips Python renderer discovery.
#[cfg(test)]
async fn load_from_source(
    source: &str,
    chat_template: Option<&str>,
    trust_remote_code: Option<bool>,
) -> anyhow::Result<Arc<dyn Tokenizer>> {
    load_from_source_with_config_source(source, chat_template, trust_remote_code)
        .await
        .map(|loaded| loaded.tokenizer)
}

async fn load_from_source_with_config_source(
    source: &str,
    chat_template: Option<&str>,
    trust_remote_code: Option<bool>,
) -> anyhow::Result<factory::LoadedTokenizer> {
    let read = {
        let (source, chat_template) = (source.to_owned(), chat_template.map(str::to_owned));
        move || FilesRead::of(&source, chat_template.as_deref())
    };
    let resolved: Arc<std::sync::Mutex<Option<factory::ModelConfigSource>>> =
        Arc::new(std::sync::Mutex::new(None));
    let resolved_in_closure = Arc::clone(&resolved);
    let tokenizer = tokenizer_shares::shares(trust_remote_code)
        .load(read, || async move {
            let loaded = match trust_remote_code {
                Some(trust) => {
                    factory::create_registered_tokenizer_with_config_source(
                        source,
                        chat_template,
                        trust,
                    )
                    .await?
                }
                None => {
                    factory::create_tokenizer_async_with_chat_template_and_config_source(
                        source,
                        chat_template,
                    )
                    .await?
                }
            };
            *resolved_in_closure
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(loaded.config_source);
            Ok::<_, anyhow::Error>(loaded.tokenizer)
        })
        .await?;
    let config_source = match resolved.lock().unwrap_or_else(|e| e.into_inner()).take() {
        Some(source) => source,
        None => factory::local_model_config_source(source),
    };
    Ok(factory::LoadedTokenizer {
        tokenizer,
        config_source,
    })
}

/// Look up vocabulary size by the outcome ID, which can differ from the requested ID
/// on a duplicate.
fn note_load_outcome(
    app_context: &AppContext,
    config: &TokenizerConfigRequest,
    outcome: &LoadOutcome,
) -> WorkflowResult<Option<usize>> {
    let name = &config.name;

    let vocab_size = app_context
        .tokenizer_registry
        .get_by_id(outcome.id())
        .map(|e| e.tokenizer.vocab_size());

    match outcome {
        LoadOutcome::Loaded { id } => {
            info!(
                "Successfully loaded tokenizer '{}' (id: {}) with vocab_size: {:?}",
                name, id, vocab_size
            );
            hint_response_template(app_context, name, id);
        }
        LoadOutcome::AlreadyExists { id } => {
            if config.fail_on_duplicate {
                return Err(WorkflowError::StepFailed {
                    step_id: StepId::new("load_tokenizer"),
                    message: format!("Tokenizer '{name}' already exists (id: {id})"),
                });
            }
            info!(
                "Tokenizer '{}' already exists (id: {}), skipping load",
                name, id
            );
        }
    }

    Ok(vocab_size)
}

fn with_optional_cache(
    tokenizer: Arc<dyn Tokenizer>,
    cache_cfg: Option<TokenizerCacheConfig>,
) -> Arc<dyn Tokenizer> {
    match cache_cfg {
        Some(cfg) if cfg.enable_l0 || cfg.enable_l1 => {
            let cache_config = CacheConfig {
                enable_l0: cfg.enable_l0,
                l0_max_entries: cfg.l0_max_entries,
                l0_max_memory: cfg.l0_max_memory,
                enable_l1: cfg.enable_l1,
                l1_max_memory: cfg.l1_max_memory,
            };
            Arc::new(CachedTokenizer::new(tokenizer, cache_config))
        }
        _ => tokenizer,
    }
}

/// With remote code disabled, use the blocking factory's `Readings::Released` rules
/// and skip marking the bundle as lacking Python modules.
fn load_tokenizer_from_bundle(
    bundle: &StreamBundle,
    chat_template_path: Option<&str>,
    trust_remote_code: bool,
) -> Result<(Arc<dyn Tokenizer>, Option<MultimodalModelConfig>), String> {
    tokenizer_bundle::with_extracted_bundle(bundle, |tokenizer_dir| {
        let tokenizer_path = tokenizer_dir.to_string_lossy().into_owned();
        info!(
            "Tokenizer extracted from temporary path: {}",
            tokenizer_path
        );

        let tokenizer = if trust_remote_code {
            factory::create_tokenizer_with_chat_template(&tokenizer_path, chat_template_path)
        } else {
            factory::create_tokenizer_with_chat_template_blocking(
                &tokenizer_path,
                chat_template_path,
            )
        }
        .map_err(|e| format!("tokenizer load failed: {e}"))?;
        if trust_remote_code {
            factory::note_worker_bundle(&*tokenizer, tokenizer_dir);
        }

        let mm_config = try_load_multimodal_config(tokenizer_dir)?;

        Ok((tokenizer, mm_config))
    })
    .map_err(|e| format!("bundle extraction/load failed: {e}"))
}

/// Preload multimodal config from an extracted bundle (`config.json`, or `tekken.json` when
/// `config.json` is absent). Returns `Ok(None)` when neither applies or `config.json` cannot be
/// parsed; returns `Err` on a malformed `tekken.json` so failover tries another worker.
fn try_load_multimodal_config(
    tokenizer_dir: &std::path::Path,
) -> Result<Option<MultimodalModelConfig>, String> {
    let config_path = tokenizer_dir.join("config.json");
    if !config_path.exists() {
        let tekken_path = tokenizer_dir.join("tekken.json");
        if tekken_path.exists() {
            return multimodal_config_from_tekken(&tekken_path)
                .map(Some)
                .map_err(|e| {
                    format!("failed to derive multimodal config from tekken.json in bundle: {e}")
                });
        }
        debug!("Bundle has no config.json; skipping multimodal config preload");
        return Ok(None);
    }

    let config_str = match std::fs::read_to_string(&config_path) {
        Ok(s) => s,
        Err(e) => {
            warn!("Failed to read config.json from bundle: {e}");
            return Ok(None);
        }
    };
    let config: serde_json::Value = match serde_json::from_str(&config_str) {
        Ok(v) => v,
        Err(e) => {
            warn!("Failed to parse config.json from bundle: {e}");
            return Ok(None);
        }
    };

    let preprocessor_config = load_image_preprocessor_config(tokenizer_dir).unwrap_or_else(|| {
        debug!("No image preprocessor config in bundle; using defaults");
        llm_multimodal::PreProcessorConfig::default()
    });
    let video_preprocessor_config = load_video_preprocessor_config(tokenizer_dir);

    Ok(Some(MultimodalModelConfig::new(
        config,
        preprocessor_config,
        video_preprocessor_config,
    )))
}

#[derive(PartialEq, Eq, Hash)]
struct TokenizerWorkerKey {
    base_url: String,
    runtime: RuntimeType,
    dial_auth: Result<Option<Arc<str>>, ()>,
}

fn tokenizer_worker_key(worker: &dyn Worker) -> TokenizerWorkerKey {
    let dial_auth = if is_tls_policy_current(worker) {
        EngineDial::for_worker(worker)
            .map(|dial| dial.shared_api_key().cloned())
            .map_err(|_| ())
    } else {
        Err(())
    };
    TokenizerWorkerKey {
        base_url: worker.base_url().to_owned(),
        runtime: worker.metadata().spec.runtime_type,
        dial_auth,
    }
}

const TOKENIZER_REGISTRATION_MAX_ATTEMPTS: u32 = 3;

fn worker_rotation_offset(len: usize, attempt: u32, max_attempts: u32) -> usize {
    if len <= 1 || max_attempts <= 1 {
        return 0;
    }
    let retry = u128::from(attempt.saturating_sub(1) % max_attempts);
    let len_u128 = len as u128;
    let max_u128 = u128::from(max_attempts);
    ((retry * len_u128).div_ceil(max_u128) % len_u128) as usize
}

/// Lists the model's ready gRPC workers, then its pending ones, deduplicated by engine `base_url`,
/// runtime, and effective dial authentication (all identically configured DP ranks of one engine
/// dial the same address with a rankless `GetTokenizer` request). Retry attempts rotate ready and
/// pending slices independently while keeping ready workers ahead of pending ones.
fn tokenizer_workers(
    registry: &WorkerRegistry,
    model_id: &str,
    attempt: u32,
) -> Vec<Arc<dyn Worker>> {
    let mut ready = Vec::new();
    let mut pending = Vec::new();
    for worker in registry.get_by_model(model_id).iter() {
        if *worker.connection_mode() != ConnectionMode::Grpc {
            continue;
        }
        match worker.status() {
            WorkerStatus::Ready => ready.push(Arc::clone(worker)),
            WorkerStatus::Pending => pending.push(Arc::clone(worker)),
            WorkerStatus::NotReady | WorkerStatus::Failed | WorkerStatus::Draining => {}
        }
    }
    let mut seen = HashSet::new();
    ready.retain(|worker| seen.insert(tokenizer_worker_key(worker.as_ref())));
    pending.retain(|worker| seen.insert(tokenizer_worker_key(worker.as_ref())));
    let ready_offset =
        worker_rotation_offset(ready.len(), attempt, TOKENIZER_REGISTRATION_MAX_ATTEMPTS);
    ready.rotate_left(ready_offset);
    let pending_offset =
        worker_rotation_offset(pending.len(), attempt, TOKENIZER_REGISTRATION_MAX_ATTEMPTS);
    pending.rotate_left(pending_offset);
    ready.extend(pending);
    ready
}

async fn fetch_tokenizer_from_worker(
    app_context: &AppContext,
    tokenizer_id: &str,
    model_id: &str,
    chat_template_path: Option<&str>,
    attempt: u32,
) -> Result<Arc<dyn Tokenizer>, String> {
    let workers = tokenizer_workers(&app_context.worker_registry, model_id, attempt);

    if workers.is_empty() {
        return Err(format!(
            "No ready or pending gRPC worker available to fetch tokenizer for model '{model_id}'"
        ));
    }

    // A failed job retains its error. Keep just the first failure to bound its size.
    // For bundle installation errors, warn only on the first per fetch for the same reason.
    let mut first_failure: Option<String> = None;
    let mut load_warned = false;
    let mut keep_first = |failure: String| {
        if first_failure.is_none() {
            first_failure = Some(failure);
        } else {
            debug!("Tokenizer fetch for model '{model_id}' failed on a further worker: {failure}");
        }
    };
    let worker_count = workers.len();

    for worker in workers {
        let runtime = worker.metadata().spec.runtime_type;
        info!(
            "Fetching tokenizer from worker: {} (runtime: {})",
            worker.redacted_url(),
            runtime
        );

        let bundle = match fetch_bundle(worker.as_ref()).await {
            Ok(bundle) => bundle,
            Err(failure) => {
                keep_first(failure);
                continue;
            }
        };

        match install_bundle(
            app_context,
            tokenizer_id,
            model_id,
            bundle,
            chat_template_path,
        )
        .await
        {
            Ok(tokenizer) => return Ok(tokenizer),
            Err(e) => {
                let failure = format!("worker {} (runtime: {runtime}) {e}", worker.redacted_url());
                if !load_warned {
                    load_warned = true;
                    warn!("Tokenizer fetch for model '{model_id}': {failure}");
                }
                keep_first(failure);
            }
        };
    }

    let first_failure = first_failure.unwrap_or_default();
    Err(format!(
        "Failed to fetch tokenizer for model '{model_id}' from {worker_count} ready or pending gRPC worker(s), first failure: {first_failure}"
    ))
}

async fn fetch_bundle(worker: &dyn Worker) -> Result<StreamBundle, String> {
    let runtime = worker.metadata().spec.runtime_type;

    let backend_client = match get_backend_client(worker).await {
        Ok(Some(client)) => client,
        Ok(None) => {
            return Err(format!(
                "worker {} (runtime: {runtime}) does not provide a gRPC client",
                worker.redacted_url(),
            ));
        }
        Err(e) => {
            return Err(format!(
                "failed to create gRPC client for worker {} (runtime: {runtime}): {e}",
                worker.redacted_url(),
            ));
        }
    };

    let bundle = backend_client.get_tokenizer().await.map_err(|e| {
        let is_unimplemented = e
            .downcast_ref::<tonic::Status>()
            .is_some_and(|s| s.code() == tonic::Code::Unimplemented);
        if is_unimplemented {
            debug!(
                "Worker {} (runtime: {}) does not support GetTokenizer",
                worker.redacted_url(),
                runtime
            );
        } else {
            warn!(
                "Worker {} (runtime: {}) get_tokenizer failed: {}",
                worker.redacted_url(),
                runtime,
                e
            );
        }
        format!(
            "worker {} (runtime: {runtime}) get_tokenizer failed: {e}",
            worker.redacted_url(),
        )
    })?;
    debug!(
        "Tokenizer bundle validation passed for worker {}",
        worker.redacted_url()
    );

    Ok(bundle)
}

/// Unpack and parse on the blocking pool, as for local sources. Register any multimodal
/// configuration under the tokenizer ID.
async fn install_bundle(
    app_context: &AppContext,
    tokenizer_id: &str,
    model_id: &str,
    bundle: StreamBundle,
    chat_template_path: Option<&str>,
) -> Result<Arc<dyn Tokenizer>, String> {
    let chat_template_path = chat_template_path.map(str::to_owned);
    let trust_remote_code = app_context.router_config.trust_remote_code;
    let bundle = Arc::new(bundle);
    let (packed, held) = (Arc::clone(&bundle), Arc::clone(&bundle));
    // A bundle with no digest is not shared: its parse below reports what is wrong with it.
    let content = on_the_pool(move || packed.content_sha256().ok()).await;
    let template = chat_template_path.clone();
    let read = move || FilesRead::of_bundle(content.as_deref()?, template.as_deref());
    let read_config =
        move || tokenizer_bundle::with_extracted_bundle(&held, try_load_multimodal_config);
    let parse = move || {
        load_tokenizer_from_bundle(&bundle, chat_template_path.as_deref(), trust_remote_code)
    };
    let mut parsed = None;
    let parsed_here = &mut parsed;
    let tokenizer = tokenizer_shares::shares(trust_remote_code.then_some(true))
        .load(read, || async move {
            let (tokenizer, mm_config) = on_the_pool(parse).await?;
            *parsed_here = Some(mm_config);
            Ok::<_, String>(tokenizer)
        })
        .await?;
    let mm_config = match parsed {
        Some(mm_config) => mm_config,
        // The tokenizer was parsed for another name: only the config is still to be read.
        None => on_the_pool(read_config).await?,
    };
    match mm_config {
        Some(cfg) => {
            app_context
                .multimodal_config_registry
                .insert(tokenizer_id.to_string(), Arc::new(cfg));
            info!(
                tokenizer_id = %tokenizer_id,
                tokenizer_name = %model_id,
                "Preloaded multimodal config from GetTokenizer bundle"
            );
        }
        None => {
            app_context
                .multimodal_config_registry
                .register_config_json_only(tokenizer_id.to_string());
        }
    }
    Ok(tokenizer)
}

/// Propagate a panic to the caller so the engine ends the attempt without retrying.
async fn on_the_pool<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    tokio::task::spawn_blocking(work)
        .await
        .unwrap_or_else(|ended| std::panic::resume_unwind(ended.into_panic()))
}

/// `routers::grpc::regular::symphony` reads with the `response_template` table only for `hf`.
/// Hint once per new registration if it ships the template and neither parser flag names `hf`.
fn hint_response_template(app_context: &AppContext, model: &str, tokenizer_id: &str) {
    let ships_template = app_context
        .tokenizer_registry
        .get_by_id(tokenizer_id)
        .is_some_and(|entry| entry.tokenizer.response_template().is_some());
    let names_template = [
        &app_context.configured_tool_parser,
        &app_context.configured_reasoning_parser,
    ]
    .into_iter()
    .flatten()
    .any(|name| name.trim().eq_ignore_ascii_case(TEMPLATE_PARSER));
    if ships_template && !names_template {
        info!(
            model,
            "the tokenizer ships a response_template; --tool-call-parser {TEMPLATE_PARSER} and \
             --reasoning-parser {TEMPLATE_PARSER} read with it"
        );
    }
}

/// Retry for network and I/O failures.
pub fn create_tokenizer_registration_workflow() -> WorkflowDefinition<TokenizerWorkflowData> {
    WorkflowDefinition::new("tokenizer_registration", "Tokenizer Registration").add_step(
        StepDefinition::new(
            "load_tokenizer",
            "Load Tokenizer",
            Arc::new(LoadTokenizerStep),
        )
        .with_retry(RetryPolicy {
            max_attempts: TOKENIZER_REGISTRATION_MAX_ATTEMPTS,
            backoff: BackoffStrategy::Fixed(Duration::from_secs(2)),
        })
        .with_timeout(Duration::from_secs(300)) // 5 min for HuggingFace downloads
        .with_failure_action(FailureAction::FailWorkflow),
    )
}

pub fn create_tokenizer_workflow_data(
    config: TokenizerConfigRequest,
    app_context: Arc<AppContext>,
) -> TokenizerWorkflowData {
    TokenizerWorkflowData {
        config,
        vocab_size: None,
        app_context: Some(app_context),
    }
}

#[cfg(test)]
#[path = "../../tests/unit/workflow/tokenizer_registration/test_support.rs"]
pub(crate) mod test_support;

#[cfg(test)]
#[path = "../../tests/unit/workflow/tokenizer_registration/tests.rs"]
mod tests;
