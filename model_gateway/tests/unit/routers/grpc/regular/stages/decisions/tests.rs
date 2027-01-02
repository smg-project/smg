use smg_worker::identity::basic::{ConnectionMode, RuntimeType, WorkerType};

use super::supports_worker;
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

#[test]
fn supports_worker_accepts_only_regular_sglang_grpc_workers() {
    let connections = [
        (ConnectionMode::Http, "http://worker:8000"),
        (ConnectionMode::Grpc, "grpc://worker:50051"),
        (ConnectionMode::Zmq, "tcp://worker:5555"),
    ];
    let runtimes = [
        RuntimeType::Unspecified,
        RuntimeType::Sglang,
        RuntimeType::Vllm,
        RuntimeType::Trtllm,
        RuntimeType::Mlx,
        RuntimeType::TokenSpeed,
        RuntimeType::Generic,
        RuntimeType::External,
    ];
    let worker_types = [
        WorkerType::Regular,
        WorkerType::Prefill,
        WorkerType::Decode,
        WorkerType::Encode,
    ];

    for (connection_mode, url) in connections {
        for runtime_type in runtimes {
            for worker_type in worker_types {
                let worker = BasicWorkerBuilder::new(url)
                    .connection_mode(connection_mode)
                    .runtime_type(runtime_type)
                    .worker_type(worker_type)
                    .build();
                let expected = connection_mode == ConnectionMode::Grpc
                    && runtime_type == RuntimeType::Sglang
                    && worker_type == WorkerType::Regular;
                assert_eq!(
                    supports_worker(&worker),
                    expected,
                    "connection={connection_mode:?} runtime={runtime_type:?} worker_type={worker_type:?}"
                );
            }
        }
    }
}
