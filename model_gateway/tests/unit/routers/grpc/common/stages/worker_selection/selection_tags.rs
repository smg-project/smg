use openai_protocol::model_card::ModelCard;
use smg_worker::{identity::basic::ConnectionMode, test_support::no_health_check};

use super::{
    tests::{by_settings::cache_aware, dispatch_ctx, grpc_wire, retained_plan},
    *,
};
use crate::{
    config::PolicyConfig,
    observability::selection_tag::{self, PickClass},
    routers::{common::placement::tests::placing, grpc::backend_client::BasicWorkerBuilder},
};

const MODEL: &str = "tagged-model";

fn stage_over(
    policies: impl FnOnce(&WorkerRegistry) -> PolicyRegistry,
    urls: &[&str],
) -> (WorkerSelectionStage, Vec<Arc<dyn Worker>>) {
    let registry = Arc::new(WorkerRegistry::new());
    let workers: Vec<Arc<dyn Worker>> = urls
        .iter()
        .map(|url| {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(*url)
                    .model(ModelCard::new(MODEL))
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .health_config(no_health_check())
                    .build(),
            );
            registry.register(Arc::clone(&worker)).unwrap();
            worker
        })
        .collect();
    let policies = Arc::new(policies(&registry));
    let stage = WorkerSelectionStage::new(registry, policies, WorkerSelectionMode::Regular, None);
    (stage, workers)
}

fn selected(ctx: &DispatchContext) -> Arc<dyn Worker> {
    match ctx.workers.as_ref().expect("a selection") {
        WorkerSelection::Single { worker } => Arc::clone(worker.worker()),
        WorkerSelection::Disaggregated { .. } => panic!("expected a single selection"),
    }
}

#[tokio::test]
async fn a_reselection_forgets_the_failed_attempts_pick() {
    let (stage, workers) = stage_over(|_| placing("round_robin"), &["grpc://127.0.0.1:9410"]);
    let failed = PickClass {
        selection: "cache-aware-default",
        outcome: selection_tag::DEEPEST_HOLDER,
    };
    let (before, after) = selection_tag::scope(async {
        selection_tag::note(&workers[0], failed);
        let before = selection_tag::class_for(workers[0].as_ref());
        let mut ctx = dispatch_ctx(MODEL, grpc_wire(RuntimeType::Vllm));
        stage
            .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
            .await
            .unwrap();
        assert_eq!(selected(&ctx).url(), workers[0].url());
        (before, selection_tag::class_for(workers[0].as_ref()))
    })
    .await;
    assert_eq!(before, Some(failed));
    assert_eq!(
        after, None,
        "the retry carries no class of the failed attempt"
    );
}

async fn a_reselections_own_tag(
    policies: impl FnOnce(&WorkerRegistry) -> PolicyRegistry,
) -> Option<PickClass> {
    let (stage, workers) = stage_over(
        policies,
        &["grpc://127.0.0.1:9411", "grpc://127.0.0.1:9412"],
    );
    let stale = PickClass {
        selection: "cache-aware-default",
        outcome: selection_tag::DEEPEST_HOLDER,
    };
    selection_tag::scope(async {
        for worker in &workers {
            selection_tag::note(worker, stale);
        }
        let mut ctx = dispatch_ctx(MODEL, grpc_wire(RuntimeType::Vllm));
        stage
            .reselect(&mut ctx, &retained_plan(&[1, 2, 3]))
            .await
            .unwrap();
        selection_tag::class_for(selected(&ctx).as_ref())
    })
    .await
}

fn a_miss_of(selection: &'static str) -> PickClass {
    PickClass {
        selection,
        outcome: selection_tag::MISS,
    }
}

#[tokio::test]
async fn a_cache_aware_reselection_tags_its_own_pick() {
    let policies = |registry: &WorkerRegistry| cache_aware(WorkerSelectionMode::Regular, registry);
    let tagged = a_reselections_own_tag(policies).await;
    assert_eq!(tagged, Some(a_miss_of("engine")));
}

#[tokio::test]
async fn classic_a_cache_aware_reselection_tags_its_own_pick() {
    let policy = PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096);
    let tagged = a_reselections_own_tag(|_| PolicyRegistry::new(policy)).await;
    assert_eq!(tagged, Some(a_miss_of("cache-aware-default")));
}
