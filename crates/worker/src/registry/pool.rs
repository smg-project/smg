use std::collections::HashMap;

use crate::{
    identity::basic::{
        ConnectionMode, ConnectionModeExt, RuntimeType, Worker, WorkerType, WorkerTypeExt,
    },
    labels::shadow_set,
    metrics::writers::Metrics,
};

/// A routing pool, set by a worker's transport and role, with external providers in a pool apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoutingPool {
    HttpRegular,
    GrpcPipelineRegular,
    GrpcPrefill,
    GrpcDecode,
    GrpcEncode,
    HttpPrefill,
    HttpDecode,
    External,
}

impl RoutingPool {
    pub const COUNT: usize = Self::External as usize + 1;

    pub const fn index(self) -> usize {
        self as usize
    }

    pub(super) fn of(worker: &dyn Worker, runtime: RuntimeType) -> Option<Self> {
        use ConnectionMode::{Grpc, Http, Zmq};
        use WorkerType::{Decode, Encode, Prefill, Regular};

        Some(match (*worker.worker_type(), *worker.connection_mode()) {
            (Regular, Http) => Self::HttpRegular,
            (Regular, Grpc | Zmq) => Self::GrpcPipelineRegular,
            (Prefill, Http) => Self::HttpPrefill,
            (Decode, Http) => Self::HttpDecode,
            (Encode, Http) => return None,
            // Only TokenSpeed's ZMQ wire carries the disaggregation rendezvous.
            (_, Zmq) if runtime != RuntimeType::TokenSpeed => return None,
            (Prefill, Grpc | Zmq) => Self::GrpcPrefill,
            (Decode, Grpc | Zmq) => Self::GrpcDecode,
            (Encode, Grpc | Zmq) => Self::GrpcEncode,
        })
    }

    pub fn matches(self, worker: &dyn Worker) -> bool {
        let runtime = worker.metadata().spec.runtime_type;
        match self {
            Self::External => runtime == RuntimeType::External,
            _ => Self::of(worker, runtime) == Some(self),
        }
    }
}

type PoolGroup = (WorkerType, ConnectionMode, String);

/// The gauge's key for one worker. It reads the worker's spec, which stands for the handle's
/// life: a refresh of the model cards moves no group, so a worker leaves the group it entered.
fn pool_group(worker: &dyn Worker) -> Option<PoolGroup> {
    let spec = &worker.metadata().spec;
    let group = || {
        let model = worker.model_id().to_string();
        (spec.worker_type, spec.connection_mode, model)
    };
    shadow_set(worker).is_none().then(group)
}

/// A count and its gauge move in one hold; written after the release, two workers' gauge writes
/// could land reversed and pin a stale value.
#[derive(Debug, Default)]
pub(super) struct PoolSizes {
    sizes: parking_lot::Mutex<HashMap<PoolGroup, usize>>,
}

impl PoolSizes {
    pub(super) fn entered(&self, worker: &dyn Worker) {
        self.moved(None, pool_group(worker));
    }

    pub(super) fn replaced(&self, old: &dyn Worker, new: &dyn Worker) {
        self.moved(pool_group(old), pool_group(new));
    }

    pub(super) fn left(&self, worker: &dyn Worker) {
        self.moved(pool_group(worker), None);
    }

    fn moved(&self, left: Option<PoolGroup>, entered: Option<PoolGroup>) {
        if left == entered {
            return;
        }
        let mut sizes = self.sizes.lock();
        if let Some(group) = left {
            // A group that empties leaves the map; its gauge keeps a zero sample.
            let size = match sizes.get(&group) {
                Some(size) => size.saturating_sub(1),
                None => {
                    uncounted(&group);
                    0
                }
            };
            write_gauge(&group, size);
            if size == 0 {
                sizes.remove(&group);
            } else {
                sizes.insert(group, size);
            }
        }
        if let Some(group) = entered {
            let size = sizes.get(&group).map_or(1, |size| size + 1);
            write_gauge(&group, size);
            sizes.insert(group, size);
        }
    }
}

/// Nothing counts a group again, so a missed registry write leaves its gauge wrong until restart:
/// release builds log it, debug builds panic.
fn uncounted(group: &PoolGroup) {
    let (worker_type, connection_mode, model_id) = group;
    tracing::warn!(
        worker_type = worker_type.as_metric_label(),
        connection_mode = connection_mode.as_metric_label(),
        model = %model_id,
        "a worker left a pool group that holds no count"
    );
    debug_assert!(false, "pool group {group:?} left with no count");
}

fn write_gauge(group: &PoolGroup, size: usize) {
    let (worker_type, connection_mode, model_id) = group;
    Metrics::set_worker_pool_size(
        worker_type.as_metric_label(),
        connection_mode.as_metric_label(),
        model_id,
        size,
    );
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};

    use crate::{
        identity::basic::{ConnectionMode, Worker},
        labels::SHADOW_LABEL,
        model_card::ModelCard,
        test_support::{BasicWorkerBuilder, WorkerRegistry},
    };

    const A: &str = "http://a:8000";
    const B: &str = "http://b:8000";

    fn worker(url: &str, model: &str) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new(model))
                .build(),
        )
    }

    fn size(handle: &PrometheusHandle, labels: &[&str]) -> Option<String> {
        handle
            .render()
            .lines()
            .find(|line| {
                line.starts_with("smg_worker_pool_size{")
                    && labels.iter().all(|label| line.contains(label))
            })
            .and_then(|line| line.rsplit(' ').next().map(str::to_owned))
    }

    #[test]
    fn the_gauge_counts_a_group_as_its_workers_enter_and_leave() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let of = |model: &str| size(&handle, &[&format!("model=\"{model}\"")]);
        metrics::with_local_recorder(&recorder, || {
            let registry = WorkerRegistry::new();
            assert_eq!(of("m"), None);
            let first = registry.register(worker(A, "m")).expect("a registers");
            assert_eq!(of("m").as_deref(), Some("1"));
            let second = registry.register_or_replace(worker(B, "m"));
            assert_eq!(of("m").as_deref(), Some("2"));

            assert!(registry.remove(&first).is_some());
            assert_eq!(of("m").as_deref(), Some("1"));
            assert!(registry.remove_by_url(B).is_some());
            assert_eq!(of("m").as_deref(), Some("0"));
            assert!(registry.remove(&second).is_none());
            assert_eq!(of("m").as_deref(), Some("0"));
        });
    }

    #[test]
    fn a_replacement_moves_the_gauge_of_the_group_it_leaves_and_the_one_it_joins() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let of = |model: &str| size(&handle, &[&format!("model=\"{model}\"")]);
        metrics::with_local_recorder(&recorder, || {
            let registry = WorkerRegistry::new();
            let id = registry.register(worker(A, "m")).expect("a registers");
            registry.register(worker(B, "m")).expect("b registers");

            assert!(registry.replace(&id, worker(A, "n")));
            assert_eq!(of("m").as_deref(), Some("1"));
            assert_eq!(of("n").as_deref(), Some("1"));
            assert_eq!(registry.register_or_replace(worker(B, "n")), {
                registry.get_id_by_url(B).expect("b stands")
            });
            assert_eq!(of("m").as_deref(), Some("0"));
            assert_eq!(of("n").as_deref(), Some("2"));

            assert!(registry.replace(&id, worker(A, "n")));
            assert_eq!(of("n").as_deref(), Some("2"));

            let shadow = BasicWorkerBuilder::new(A).model(ModelCard::new("n"));
            let shadow = Arc::new(shadow.label(SHADOW_LABEL, "new").build());
            assert!(registry.replace(&id, shadow));
            assert_eq!(of("n").as_deref(), Some("1"));
        });
    }

    #[test]
    fn a_group_is_kept_by_type_mode_and_primary_model() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let of = |mode: &str| size(&handle, &["model=\"m\"", mode]);
        metrics::with_local_recorder(&recorder, || {
            let registry = WorkerRegistry::new();
            registry.register(worker(A, "m")).expect("a registers");
            let grpc: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("grpc://b:9000")
                    .model(ModelCard::new("m"))
                    .connection_mode(ConnectionMode::Grpc)
                    .build(),
            );
            registry.register(grpc).expect("b registers");
            assert_eq!(of("connection_mode=\"http\"").as_deref(), Some("1"));
            assert_eq!(of("connection_mode=\"grpc\"").as_deref(), Some("1"));
        });
    }

    #[test]
    fn a_worker_of_two_cards_counts_once_under_its_primary_model() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let of = |model: &str| size(&handle, &[&format!("model=\"{model}\"")]);
        metrics::with_local_recorder(&recorder, || {
            let registry = WorkerRegistry::new();
            let both: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(A)
                    .models(vec![ModelCard::new("m"), ModelCard::new("n")])
                    .build(),
            );
            let id = registry.register(Arc::clone(&both)).expect("a registers");
            registry.register(worker(B, "n")).expect("b registers");
            assert_eq!(registry.get_by_model("n").len(), 2);
            assert_eq!(of("m").as_deref(), Some("1"));
            assert_eq!(of("n").as_deref(), Some("1"));

            let turned = vec![ModelCard::new("n"), ModelCard::new("m")];
            assert!(registry.refresh_models(&both, turned));
            assert_eq!(of("m").as_deref(), Some("1"));
            assert_eq!(of("n").as_deref(), Some("1"));

            assert!(registry.remove(&id).is_some());
            assert_eq!(of("m").as_deref(), Some("0"));
            assert_eq!(of("n").as_deref(), Some("1"));
        });
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "left with no count")]
    fn a_leaving_that_finds_no_count_stops_a_debug_build() {
        super::PoolSizes::default().left(worker(A, "m").as_ref());
    }
}
