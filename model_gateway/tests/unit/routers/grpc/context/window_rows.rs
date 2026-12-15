use std::sync::Arc;

use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use smg_grand_central::engine::{DemandFacts, Demands, Role};
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType};

use crate::routers::grpc::{
    backend_client::BasicWorkerBuilder, common::stages::ContextRequirements,
};

const MODEL: &str = "window-rows-model";

fn worker(kind: WorkerType, mode: ConnectionMode, window: Option<u32>) -> Arc<dyn Worker> {
    let card = ModelCard::new(MODEL);
    let card = match window {
        Some(window) => card.with_context_length(window),
        None => card,
    };
    Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:1")
            .worker_type(kind)
            .connection_mode(mode)
            .runtime_type(RuntimeType::Sglang)
            .model(card)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    )
}

/// The controller holds a request to a found worker's window as the gateway
/// does: the row states its card's window on the gRPC wire alone, a prefill
/// is held to the input alone, and a row with no window takes any request.
#[test]
fn a_controller_holds_a_request_to_a_rows_window_as_the_gateway_does() {
    let roles = [
        (WorkerType::Regular, Role::Single),
        (WorkerType::Prefill, Role::Prefill),
        (WorkerType::Decode, Role::Decode),
    ];
    for (kind, role) in roles {
        for mode in [ConnectionMode::Grpc, ConnectionMode::Http] {
            for window in [None, Some(64), Some(256)] {
                let worker = worker(kind, mode, window);
                let mut row = DemandFacts::default();
                if mode == ConnectionMode::Grpc {
                    row.window = window.unwrap_or(0);
                }
                for input in [0, 63, 64, 65, 300] {
                    for scoring in [false, true] {
                        for budget in [None, Some(64), Some(65), Some(300)] {
                            let request = ContextRequirements::of_demand(input, scoring, budget);
                            let mut demands = Demands::default();
                            request.require_windows(&mut demands);
                            assert_eq!(
                                demands.held_by(role).met_by(true, row),
                                request.admits(worker.as_ref(), MODEL),
                                "{kind:?} on {mode:?}, window {window:?}: input {input}, \
                                 scoring {scoring}, budget {budget:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}
