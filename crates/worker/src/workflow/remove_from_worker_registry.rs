//! Step to remove workers from worker registry.

use std::sync::Arc;

use async_trait::async_trait;
use rustc_hash::FxHashSet;
use tracing::{debug, warn};
use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use super::{
    data::WorkerRemovalWorkflowData,
    host::{require_host, WorkflowHost},
};
use crate::{
    identity::{
        basic::{BasicWorker, Worker},
        endpoint::Endpoint,
    },
    worker::WorkerStatus,
};

/// Step to remove workers from the worker registry.
///
/// A pinned removal (`WorkerRemovalRequest::expected_revisions`) removes the
/// incarnation it selected: an id pinned at a revision while the worker is
/// at that revision or still reads `Draining` under a mark entered at or
/// below the pinned revision (this job's, or an earlier removal's that never
/// completed; a rebuild under the id inherits it and a registration of the
/// URL alone starts without it),
/// an id pinned at no revision (a `DELETE`'s) as it stands. A replacement
/// that stands on its own (a registration's, one never drained, or one a
/// later removal drains again) and a registration under the URL since the
/// selection are left standing and leave the job, so the policy step touches
/// nothing of them. An unguarded removal removes whatever stands under each
/// URL.
pub struct RemoveFromWorkerRegistryStep;

#[async_trait]
impl<H: WorkflowHost> StepExecutor<WorkerRemovalWorkflowData<H>> for RemoveFromWorkerRegistryStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerRemovalWorkflowData<H>>,
    ) -> WorkflowResult<StepResult> {
        let host = Arc::clone(require_host(context.data.host.as_ref())?);
        let registry = host.worker_registry();
        let worker_urls = context.data.worker_urls.clone();
        let pins = context.data.config.expected_revisions.clone();

        debug!(
            "Removing {} worker(s) from worker registry",
            worker_urls.len()
        );

        // The worker removed can differ from the worker found (a rebuild
        // under its id during the drain); the policy step asks after the
        // models of both. A URL whose worker is left standing leaves the job
        // below, so that step touches nothing of it.
        let mut removed: Vec<Arc<dyn Worker>> = Vec::with_capacity(worker_urls.len());
        let mut standing: Vec<&str> = Vec::new();
        registry.batch_membership(worker_urls.len(), || {
            for worker_url in &worker_urls {
                let outcome = match &pins {
                    // An unguarded removal takes whatever stands under the URL.
                    None => registry.remove_by_url(worker_url),
                    Some(pins) => {
                        let Some(worker_id) = registry.get_id_by_url(worker_url) else {
                            continue;
                        };
                        match pins.get(worker_id.as_str()) {
                            // A registration under the URL since the selection.
                            None => {
                                debug!(
                                    "Worker {} was registered under the URL after the removal's selection, left alone",
                                    Endpoint::redacted_str(worker_url)
                                );
                                standing.push(worker_url);
                                None
                            }
                            // The `DELETE`'s pin: the id as it stands.
                            Some(None) => registry.remove(&worker_id),
                            // The incarnation selected: at its pinned revision, or
                            // a rebuild of it that still reads `Draining`. That
                            // state is a removal's own mark, this job's drain's or
                            // an earlier removal's that never completed; a rebuild
                            // inherits it and only a registration of the URL starts
                            // without it, so a
                            // worker still reading it is the drained worker
                            // continued, and this removal's to take. A worker the
                            // drain never marked (it was not `Ready`) that was
                            // replaced since, and a registration's replacement,
                            // read neither the revision nor the mark: they stand
                            // on their own and keep their place. So does one a
                            // later removal drains: a mark entered above the pin
                            // is that removal's, and its window still runs.
                            Some(Some(pinned)) => {
                                let pinned = *pinned;
                                let removed = registry.remove_if(&worker_id, |worker| {
                                    worker.revision() == pinned
                                        || (worker.status() == WorkerStatus::Draining
                                            && worker
                                                .as_any()
                                                .downcast_ref::<BasicWorker>()
                                                .is_none_or(|basic| basic.drained_at() <= pinned))
                                });
                                if removed.is_none() && registry.get(&worker_id).is_some() {
                                    debug!(
                                        worker_url = %Endpoint::redacted_str(worker_url),
                                        pinned_revision = pinned,
                                        "Worker was replaced after the removal's selection and stands on its own, left alone"
                                    );
                                    standing.push(worker_url);
                                }
                                removed
                            }
                        }
                    }
                };
                // A pinned removal that took nothing: a worker standing under the
                // URL now (the pinned id gone and a registration under the URL
                // since, inside the window between the lookup above and the
                // removal) is not this job's, and the URL leaves the job with it.
                if outcome.is_none()
                    && pins.is_some()
                    && standing.last().copied() != Some(worker_url.as_str())
                    && registry.get_by_url(worker_url).is_some()
                {
                    standing.push(worker_url);
                }
                removed.extend(outcome);
            }
        });
        let removed_count = removed.len();
        let expected = worker_urls.len() - standing.len();

        // Log if some workers were already removed (e.g., by another process)
        if removed_count == expected {
            debug!(
                "Removed {} worker(s) from registry, {} left standing",
                removed_count,
                standing.len()
            );
        } else {
            warn!(
                "Removed {} of {} workers (some may have been removed by another process), {} left standing",
                removed_count,
                expected,
                standing.len()
            );
        }

        if !standing.is_empty() {
            let kept = not_standing(
                context
                    .data
                    .actual_workers_to_remove
                    .as_deref()
                    .unwrap_or_default(),
                &standing,
            );
            context.data.keep_only(kept);
        }
        context.data.removed_workers = removed;

        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

/// Up to this many URLs left standing, each worker is searched in the list
/// itself; above it, in a set of the list, so that a removal that leaves
/// many URLs standing does not compare every pair.
const STANDING_LIST_MAX: usize = 32;

/// The workers whose URL is not among the URLs left `standing`.
fn not_standing(workers: &[Arc<dyn Worker>], standing: &[&str]) -> Vec<Arc<dyn Worker>> {
    if standing.len() <= STANDING_LIST_MAX {
        return workers
            .iter()
            .filter(|worker| !standing.contains(&worker.url()))
            .map(Arc::clone)
            .collect();
    }
    let standing: FxHashSet<&str> = standing.iter().copied().collect();
    workers
        .iter()
        .filter(|worker| !standing.contains(worker.url()))
        .map(Arc::clone)
        .collect()
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, sync::Arc};

    use wfaas::WorkflowInstanceId;

    use super::*;
    use crate::{
        jobs::WorkerJobAsker,
        model_card::ModelCard,
        test_support::{BasicWorkerBuilder, WorkerRegistry},
        worker::WorkerType,
        workflow::{data::WorkerList, host::testing::RegistryHost, WorkerRemovalRequest},
    };

    type WorkerRemovalWorkflowData = super::WorkerRemovalWorkflowData<RegistryHost>;

    fn build_worker(url: &str) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new("served"))
                .build(),
        )
    }

    fn make_host(registry: Arc<WorkerRegistry>) -> Arc<RegistryHost> {
        Arc::new(RegistryHost {
            worker_registry: registry,
        })
    }

    /// The data the selection leaves for the step: the workers found under
    /// `url`, and the request's pins, if any.
    fn make_context(
        host: Arc<RegistryHost>,
        url: &str,
        workers: Vec<Arc<dyn Worker>>,
        expected_revisions: Option<HashMap<String, Option<u64>>>,
    ) -> WorkflowContext<WorkerRemovalWorkflowData> {
        let data = WorkerRemovalWorkflowData {
            asker: WorkerJobAsker::Api,
            config: WorkerRemovalRequest {
                url: url.to_string(),
                expected_revisions,
            },
            workers_to_remove: Some(WorkerList::from_workers(&workers)),
            worker_urls: workers.iter().map(|w| w.url().to_string()).collect(),
            affected_models: workers.iter().map(|w| w.model_id().to_string()).collect(),
            host: Some(host),
            actual_workers_to_remove: Some(workers),
            drained_workers: Vec::new(),
            removed_workers: Vec::new(),
        };
        WorkflowContext::new(WorkflowInstanceId::new(), data)
    }

    /// A pinned removal takes the worker it selected and nothing else: the
    /// worker found left the registry after the selection and a registration
    /// landed under the URL since, which the step leaves standing. Removed by
    /// URL, the step took the new worker for the old one's removal.
    #[tokio::test]
    async fn a_pinned_removal_leaves_a_worker_registered_under_the_url_since_its_selection() {
        let url = "http://w1:8080";
        let registry = Arc::new(WorkerRegistry::new());
        let found = build_worker(url);
        let found_id = registry
            .register(Arc::clone(&found))
            .expect("the worker registers");
        let pins = HashMap::from([(found_id.as_str().to_string(), Some(found.revision()))]);
        let mut ctx = make_context(
            make_host(Arc::clone(&registry)),
            url,
            vec![Arc::clone(&found)],
            Some(pins),
        );
        assert!(
            registry.remove(&found_id).is_some(),
            "the worker found leaves"
        );
        let fresh = build_worker(url);
        let fresh_id = registry
            .register(Arc::clone(&fresh))
            .expect("the fresh registration lands");
        assert_ne!(
            fresh_id.as_str(),
            found_id.as_str(),
            "the registration has a fresh id"
        );

        let result = RemoveFromWorkerRegistryStep
            .execute(&mut ctx)
            .await
            .unwrap();

        assert_eq!(result, StepResult::Success);
        let standing = registry
            .get_by_url(url)
            .expect("the fresh worker stays under the URL");
        assert!(
            Arc::ptr_eq(&standing, &fresh),
            "the worker under the URL is the fresh one"
        );
        assert!(
            ctx.data.removed_workers.is_empty(),
            "the step removed nothing"
        );
        // The job carries nothing of the URL any more: the policy step after
        // this one leaves the fresh worker's state alone.
        assert!(
            ctx.data.worker_urls.is_empty(),
            "the fresh worker's URL is out of the job"
        );
        assert!(
            ctx.data
                .actual_workers_to_remove
                .as_ref()
                .is_some_and(Vec::is_empty),
            "the old snapshot is out of the job"
        );
        assert!(
            ctx.data.affected_models.is_empty(),
            "the fresh worker's model is out of the job"
        );
    }

    /// A rebuild under a revision-pinned id that still reads `Draining` is the
    /// drained worker continued (the rebuild inherited the drain's mark and
    /// nothing re-activated it): it goes with the removal, by id.
    #[tokio::test]
    async fn a_rebuild_that_still_drains_goes_with_a_revision_pinned_removal() {
        let url = "http://w1:8080";
        let registry = Arc::new(WorkerRegistry::new());
        let found = build_worker(url);
        let found_id = registry
            .register(Arc::clone(&found))
            .expect("the worker registers");
        let pinned = found.revision();
        let mut ctx = make_context(
            make_host(Arc::clone(&registry)),
            url,
            vec![Arc::clone(&found)],
            Some(HashMap::from([(
                found_id.as_str().to_string(),
                Some(pinned),
            )])),
        );
        // The drain wrote `Draining`; the rebuild under the id inherits it.
        found.set_status(WorkerStatus::Draining);
        let rebuilt = build_worker(url);
        assert!(
            registry.replace(&found_id, Arc::clone(&rebuilt)),
            "the rebuild lands"
        );
        assert_ne!(rebuilt.revision(), pinned, "the rebuild moved the revision");
        assert_eq!(
            rebuilt.status(),
            WorkerStatus::Draining,
            "the rebuild inherits the drained runtime"
        );

        let result = RemoveFromWorkerRegistryStep
            .execute(&mut ctx)
            .await
            .unwrap();

        assert_eq!(result, StepResult::Success);
        assert!(
            registry.get_by_url(url).is_none(),
            "the rebuild that still drains is removed"
        );
        assert_eq!(ctx.data.removed_workers.len(), 1, "one worker removed");
        assert!(
            Arc::ptr_eq(&ctx.data.removed_workers[0], &rebuilt),
            "the worker removed is the rebuild"
        );
        assert_eq!(
            ctx.data.worker_urls,
            vec![url.to_string()],
            "the job keeps the URL it removed"
        );
    }

    /// A replacement under a revision-pinned id that stands on its own is left
    /// standing and leaves the job: one a registration installed during the
    /// drain wait (`Pending` at once: it starts without the mark, so the
    /// removal leaves it before any activation), the same once its
    /// activation put it in service, one put back in service that a later
    /// removal then drains again, and one of a worker the drain never marked
    /// (it was not `Ready`, so nothing was written). Removed by id at any
    /// revision, the step took a successful replacement for the old worker's
    /// removal.
    #[tokio::test]
    async fn a_replacement_that_stands_on_its_own_survives_a_revision_pinned_removal() {
        let as_installed: &[WorkerStatus] = &[];
        for (drained, after) in [
            (WorkerStatus::Draining, as_installed),
            (WorkerStatus::Draining, &[WorkerStatus::Ready]),
            (
                WorkerStatus::Draining,
                &[WorkerStatus::Ready, WorkerStatus::Draining],
            ),
            (WorkerStatus::NotReady, as_installed),
        ] {
            let url = "http://w1:8080";
            let registry = Arc::new(WorkerRegistry::new());
            let found = build_worker(url);
            let found_id = registry
                .register(Arc::clone(&found))
                .expect("the worker registers");
            let pinned = found.revision();
            let mut ctx = make_context(
                make_host(Arc::clone(&registry)),
                url,
                vec![Arc::clone(&found)],
                Some(HashMap::from([(
                    found_id.as_str().to_string(),
                    Some(pinned),
                )])),
            );
            found.set_status(drained);
            let replacement = build_worker(url);
            // A registration over the drained worker starts without the mark;
            // a rebuild of a worker the drain never marked keeps its status.
            let installed = if drained == WorkerStatus::Draining {
                let upserted =
                    registry.register_or_replace_clearing_drain(Arc::clone(&replacement));
                assert_eq!(upserted.as_str(), found_id.as_str(), "the id is kept");
                WorkerStatus::Pending
            } else {
                assert!(
                    registry.replace(&found_id, Arc::clone(&replacement)),
                    "the replacement lands"
                );
                drained
            };
            assert_ne!(
                replacement.revision(),
                pinned,
                "the replacement moved the revision"
            );
            assert_eq!(replacement.status(), installed, "it stands on its own");
            // Put back in service and drained again by a later removal: a
            // mark entered above the pin.
            for status in after {
                replacement.set_status(*status);
            }

            let result = RemoveFromWorkerRegistryStep
                .execute(&mut ctx)
                .await
                .unwrap();

            assert_eq!(result, StepResult::Success);
            let standing = registry.get_by_url(url).unwrap_or_else(|| {
                panic!("the replacement stays under the URL ({drained:?} -> {after:?})")
            });
            assert!(
                Arc::ptr_eq(&standing, &replacement),
                "the worker under the URL is the replacement"
            );
            assert!(
                ctx.data.removed_workers.is_empty(),
                "the step removed nothing ({drained:?} -> {after:?})"
            );
            assert!(
                ctx.data.worker_urls.is_empty()
                    && ctx
                        .data
                        .actual_workers_to_remove
                        .as_ref()
                        .is_some_and(Vec::is_empty)
                    && ctx.data.affected_models.is_empty(),
                "the replacement is out of the job ({drained:?} -> {after:?})"
            );
        }
    }

    /// An id pinned at no revision (a `DELETE`'s pin) is removed as it
    /// stands: a rebuild under the id goes whether it still drains or its
    /// own workflow activated it, since the `DELETE` named the id.
    #[tokio::test]
    async fn a_no_revision_pin_removes_the_rebuild_under_its_id_as_it_stands() {
        for after in [WorkerStatus::Draining, WorkerStatus::Ready] {
            let url = "http://w1:8080";
            let registry = Arc::new(WorkerRegistry::new());
            let found = build_worker(url);
            let found_id = registry
                .register(Arc::clone(&found))
                .expect("the worker registers");
            let pinned = found.revision();
            let mut ctx = make_context(
                make_host(Arc::clone(&registry)),
                url,
                vec![Arc::clone(&found)],
                Some(HashMap::from([(found_id.as_str().to_string(), None)])),
            );
            found.set_status(WorkerStatus::Draining);
            let rebuilt = build_worker(url);
            assert!(
                registry.replace(&found_id, Arc::clone(&rebuilt)),
                "the rebuild lands"
            );
            assert_ne!(rebuilt.revision(), pinned, "the rebuild moved the revision");
            rebuilt.set_status(after);

            let result = RemoveFromWorkerRegistryStep
                .execute(&mut ctx)
                .await
                .unwrap();

            assert_eq!(result, StepResult::Success);
            assert!(
                registry.get_by_url(url).is_none(),
                "the rebuild under the id the DELETE named is removed ({after:?})"
            );
            assert_eq!(ctx.data.removed_workers.len(), 1, "one worker removed");
            assert!(
                Arc::ptr_eq(&ctx.data.removed_workers[0], &rebuilt),
                "the worker removed is the rebuild"
            );
        }
    }

    /// An unguarded removal (no pins) takes whatever stands under the URL, as
    /// before.
    #[tokio::test]
    async fn an_unguarded_removal_takes_the_worker_under_the_url() {
        let url = "http://w1:8080";
        let registry = Arc::new(WorkerRegistry::new());
        let found = build_worker(url);
        let found_id = registry
            .register(Arc::clone(&found))
            .expect("the worker registers");
        let mut ctx = make_context(
            make_host(Arc::clone(&registry)),
            url,
            vec![Arc::clone(&found)],
            None,
        );
        assert!(
            registry.remove(&found_id).is_some(),
            "the worker found leaves"
        );
        let fresh = build_worker(url);
        registry
            .register(Arc::clone(&fresh))
            .expect("the fresh registration lands");

        let result = RemoveFromWorkerRegistryStep
            .execute(&mut ctx)
            .await
            .unwrap();

        assert_eq!(result, StepResult::Success);
        assert!(
            registry.get_by_url(url).is_none(),
            "the unguarded removal takes the worker under the URL"
        );
        assert_eq!(ctx.data.removed_workers.len(), 1, "one worker removed");
        assert!(
            Arc::ptr_eq(&ctx.data.removed_workers[0], &fresh),
            "the worker removed is the one under the URL"
        );
    }

    /// A removal that leaves more URLs standing than the list bound keeps
    /// the workers it removed, and only those, as one below the bound does.
    #[tokio::test]
    async fn a_removal_that_leaves_many_urls_standing_keeps_the_workers_it_removed() {
        let registry = Arc::new(WorkerRegistry::new());
        let found: Vec<Arc<dyn Worker>> = (0..2 * (STANDING_LIST_MAX + 8))
            .map(|n| build_worker(&format!("http://w{n}:8080")))
            .collect();
        let mut pins = HashMap::new();
        for worker in &found {
            let id = registry
                .register(Arc::clone(worker))
                .expect("the worker registers");
            pins.insert(id.as_str().to_string(), Some(worker.revision()));
        }
        let mut ctx = make_context(
            make_host(Arc::clone(&registry)),
            "http://w0:8080",
            found.clone(),
            Some(pins),
        );
        // Every other URL takes a new registration since the selection.
        for worker in found.iter().step_by(2) {
            let id = registry.get_id_by_url(worker.url()).expect("registered");
            assert!(registry.remove(&id).is_some(), "the worker found leaves");
            registry
                .register(build_worker(worker.url()))
                .expect("the fresh registration lands");
        }

        let result = RemoveFromWorkerRegistryStep
            .execute(&mut ctx)
            .await
            .unwrap();

        assert_eq!(result, StepResult::Success);
        let removed: Vec<&str> = found.iter().skip(1).step_by(2).map(|w| w.url()).collect();
        assert_eq!(ctx.data.removed_workers.len(), removed.len());
        assert_eq!(
            ctx.data.worker_urls, removed,
            "the job keeps what it removed"
        );
        let kept: Vec<&str> = ctx
            .data
            .actual_workers_to_remove
            .iter()
            .flatten()
            .map(|w| w.url())
            .collect();
        assert_eq!(kept, removed);
    }

    /// Every worker of a URL left standing leaves the job, also where the
    /// URL repeats, whether the URLs are searched as a list or as a set.
    #[test]
    fn a_repeated_url_left_standing_takes_each_worker_of_it() {
        let workers = vec![
            build_worker("http://a:8080"),
            build_worker("http://b:8080"),
            build_worker("http://a:8080"),
        ];
        let others: Vec<String> = (0..STANDING_LIST_MAX)
            .map(|n| format!("http://other{n}:8080"))
            .collect();
        for count in [0, STANDING_LIST_MAX] {
            let mut standing = vec!["http://a:8080"];
            standing.extend(others.iter().take(count).map(String::as_str));
            let kept = not_standing(&workers, &standing);
            let kept: Vec<&str> = kept.iter().map(|w| w.url()).collect();
            assert_eq!(kept, ["http://b:8080"], "{} URLs standing", standing.len());
        }
    }
}
