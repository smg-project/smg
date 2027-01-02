use std::sync::Arc;

use async_trait::async_trait;
use rustc_hash::FxHashSet;
use tracing::{debug, warn};
use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use super::{
    data::WorkerRemovalWorkflowData,
    find_workers_to_remove::{drained_gen_pin, pin_matches, WorkerRemovalRequest},
    host::{require_host, WorkflowHost},
};
use crate::{
    identity::{
        basic::{worker_runtime, Worker},
        endpoint::Endpoint,
    },
    worker::WorkerStatus,
};

/// A pinned removal takes only its pinned revision or generation, or a rebuild still
/// `Draining` under a mark at or below the pin; an id pinned at no revision goes as it stands.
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

        // The worker removed can differ from the worker found (a rebuild under its id during
        // the drain); the policy step asks after the models of both.
        let mut removed: Vec<Arc<dyn Worker>> = Vec::with_capacity(worker_urls.len());
        let mut standing: Vec<&str> = Vec::new();
        registry.batch_membership(worker_urls.len(), || {
            for worker_url in &worker_urls {
                let outcome = match &pins {
                    None => registry.remove_by_url(worker_url),
                    Some(pins) => {
                        let Some(worker_id) = registry.get_id_by_url(worker_url) else {
                            continue;
                        };
                        match pins.get(worker_id.as_str()).or_else(|| {
                            pins.get(&WorkerRemovalRequest::generation_pin(&worker_id))
                        }) {
                            // A registration under the URL since the selection.
                            None => {
                                debug!(
                                    "Worker {} was registered under the URL after the removal's selection, left alone",
                                    Endpoint::redacted_str(worker_url)
                                );
                                standing.push(worker_url);
                                None
                            }
                            Some(None) => registry.remove(&worker_id),
                            // A replacement that read neither the revision nor the mark stands on
                            // its own; so does one a later removal drains (a mark above the pin),
                            // whose window still runs.
                            Some(Some(_)) => {
                                let pinned = pins.get(worker_id.as_str()).copied().flatten();
                                let dgen = pins.get(&drained_gen_pin(&worker_id)).copied().flatten();
                                let removed = registry.remove_if(&worker_id, |worker| {
                                    pin_matches(registry, pins, &worker_id, worker.as_ref())
                                        || (worker.status() == WorkerStatus::Draining
                                            && pinned.is_some_and(|rev| {
                                                match worker_runtime(worker.as_ref()) {
                                                    Some(rt) => rt.drained_at() <= rev,
                                                    None => registry.drain_mark_matches(
                                                        &worker_id, dgen, rev,
                                                    ),
                                                }
                                            }))
                                });
                                if removed.is_none() && registry.get(&worker_id).is_some() {
                                    let gen_key = WorkerRemovalRequest::generation_pin(&worker_id);
                                    debug!(
                                        worker_url = %Endpoint::redacted_str(worker_url),
                                        pinned_revision = pinned,
                                        pinned_generation = pins.get(&gen_key).copied().flatten(),
                                        current_generation = registry.registration_generation(&worker_id),
                                        "Worker was replaced after the removal's selection and stands on its own, left alone"
                                    );
                                    standing.push(worker_url);
                                }
                                removed
                            }
                        }
                    }
                };
                // The pinned id may be gone and a registration landed between the lookup and the
                // removal: not this job's, so the URL leaves the job.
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

const STANDING_LIST_MAX: usize = 32;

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
        workflow::{data::WorkerList, host::testing::RegistryHost},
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

    #[tokio::test]
    async fn a_generation_pin_removes_a_carry_rebuild_and_keeps_a_registration_upsert() {
        for (label, is_registration) in [("carry rebuild", false), ("registration upsert", true)] {
            let url = "http://w-gen:8080";
            let registry = Arc::new(WorkerRegistry::new());
            let found = build_worker(url);
            found.set_status(WorkerStatus::NotReady);
            let (found_id, found_gen) = registry
                .register_with_generation(Arc::clone(&found))
                .expect("the worker registers");
            let mut ctx = make_context(
                make_host(Arc::clone(&registry)),
                url,
                vec![Arc::clone(&found)],
                Some(HashMap::from([(
                    WorkerRemovalRequest::generation_pin(&found_id),
                    Some(found_gen),
                )])),
            );
            let next = build_worker(url);
            if is_registration {
                assert_eq!(
                    registry.register_or_replace_clearing_drain(Arc::clone(&next)),
                    found_id
                );
            } else {
                assert!(registry.replace(&found_id, Arc::clone(&next)));
            }

            let result = RemoveFromWorkerRegistryStep
                .execute(&mut ctx)
                .await
                .unwrap();

            assert_eq!(result, StepResult::Success, "{label}");
            if is_registration {
                assert!(registry.get(&found_id).is_some(), "{label}");
                assert!(ctx.data.removed_workers.is_empty(), "{label}");
                assert!(ctx.data.worker_urls.is_empty(), "{label}");
            } else {
                assert!(registry.get(&found_id).is_none(), "{label}");
                assert_eq!(ctx.data.removed_workers.len(), 1, "{label}");
            }
        }
    }
}
