use smg_worker::{health::overload::OverloadThresholds, registry::RemoteWorkerState};

use super::*;

#[tokio::test]
async fn a_local_update_applies_the_hosts_threshold_policy_to_a_mesh_import() {
    let mut spec = WorkerSpec::new("http://worker:8000");
    spec.overload.waiting_requests = Some(1);
    let published = RemoteWorkerState {
        worker_id: "peer-worker".into(),
        model_id: "m".into(),
        url: spec.url.clone(),
        health: true,
        version: 1,
        spec: serde_json::to_vec(&spec).expect("a peer spec"),
    };
    for (grand_central, protection, waiting, usage) in [
        (false, true, Some(1), Some(0.8)),
        (false, false, Some(1), None),
        (true, true, None, None),
        (true, false, None, None),
    ] {
        let config = RouterConfig {
            grand_central,
            worker_overload_protection: protection,
            ..RouterConfig::default()
        };
        let registry = Arc::new(WorkerRegistry::new());
        registry.on_remote_worker_state(&published);
        let worker = registry.get_by_url(&spec.url).expect("a mesh import");
        let app = app_context_for_tests(config, registry);
        let mut context = make_context(app, worker, labels_of(&[("tier", "local")]));
        step_succeeds(UpdateWorkerPropertiesStep.execute(&mut context).await);
        let updated = context
            .data
            .updated_workers
            .as_ref()
            .expect("the rebuilt worker");
        let metadata = updated[0].metadata();
        assert_eq!(metadata.spec.overload.waiting_requests, waiting);
        assert_eq!(
            metadata.overload,
            OverloadThresholds {
                waiting_requests: waiting,
                token_usage: usage
            }
        );
    }
}
