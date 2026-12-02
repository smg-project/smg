use std::{sync::Arc, time::Duration};

use wfaas::{BackoffStrategy, FailureAction, RetryPolicy, StepDefinition, WorkflowDefinition};

use super::{
    create_worker::{CreateLocalWorkerStep, CREATE_LOCAL_WORKER_STEP},
    data::WorkerRegistrationWorkflowData,
    detect_connection::DetectConnectionModeStep,
    detect_runtime::DetectRuntimeStep,
    discover_dp::DiscoverDpInfoStep,
    discover_metadata::DiscoverMetadataStep,
    host::WorkflowHost,
};
use crate::settings::RegistrationSettings;

pub const WORKER_REGISTRATION_WORKFLOW: &str = "worker_registration";
/// The id of the step that settles how a worker is spoken to: HTTP (and which version) or gRPC.
pub const DETECT_CONNECTION_MODE_STEP: &str = "detect_connection_mode";
/// The id of the step that tells which runtime a worker runs.
pub const DETECT_RUNTIME_STEP: &str = "detect_backend";
pub(super) const DETECT_RUNTIME_TIMEOUT_SECS: u64 = 10;
/// The id of the step that reads what a worker's engine reports about itself.
pub const DISCOVER_METADATA_STEP: &str = "discover_metadata";
/// The id of the step that reads a worker's data-parallel (DP) shape.
pub const DISCOVER_DP_STEP: &str = "discover_dp_info";

/// The engine refuses a definition whose gate names a step nobody added.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RegistrationGates {
    /// With none, the connection detection opens the workflow.
    pub detection: Option<&'static str>,
    /// The step must itself wait on the DP read, since creation reads the DP shape and a step
    /// beside the DP read races it for the run's data.
    pub creation: Option<&'static str>,
}

/// How many times a step that polls a starting worker tries.
///
/// Startup detection polls every `startup_check_interval_secs` until `startup_timeout_secs`
/// elapses. The budget is derived from that cadence, reserving 10% of the timeout for
/// workflow overhead such as step transitions: attempts × interval ≈ the timeout. A floor
/// keeps a very short timeout retrying a few times.
pub fn startup_attempts(settings: &RegistrationSettings) -> u32 {
    const EFFECTIVE_TIMEOUT_FACTOR: f64 = 0.9;
    const MIN_ATTEMPTS: u32 = 3;

    let interval_secs = (settings.startup_check_interval_secs as f64).max(1.0);
    let effective_timeout = settings.startup_timeout_secs as f64 * EFFECTIVE_TIMEOUT_FACTOR;
    ((effective_timeout / interval_secs).ceil() as u32).max(MIN_ATTEMPTS)
}

/// The engine writes each step's whole data copy back unless the step skipped, so a host hangs each
/// data-writing step in this chain; one beside it may touch only workers these steps skip.
pub fn worker_registration_workflow<H: WorkflowHost>(
    settings: &RegistrationSettings,
    gates: RegistrationGates,
) -> WorkflowDefinition<WorkerRegistrationWorkflowData<H>> {
    let mut detect_connection_mode = StepDefinition::new(
        DETECT_CONNECTION_MODE_STEP,
        "Detect Connection Mode",
        Arc::new(DetectConnectionModeStep),
    )
    .with_retry(RetryPolicy {
        max_attempts: startup_attempts(settings),
        backoff: BackoffStrategy::Fixed(Duration::from_secs(settings.startup_check_interval_secs)),
    })
    .with_timeout(Duration::from_secs(settings.startup_timeout_secs))
    .with_failure_action(FailureAction::FailWorkflow);
    match gates.detection {
        Some(gate) => detect_connection_mode = detect_connection_mode.depends_on(&[gate]),
        None => {
            let startup_delay = Duration::from_secs(settings.startup_delay_secs);
            if !startup_delay.is_zero() {
                detect_connection_mode = detect_connection_mode.with_delay(startup_delay);
            }
        }
    }

    WorkflowDefinition::new(WORKER_REGISTRATION_WORKFLOW, "Worker Registration")
        .add_step(detect_connection_mode)
        .add_step(
            StepDefinition::new(
                DETECT_RUNTIME_STEP,
                "Detect Backend",
                Arc::new(DetectRuntimeStep),
            )
            .with_retry(RetryPolicy {
                max_attempts: startup_attempts(settings),
                backoff: BackoffStrategy::Linear {
                    increment: Duration::from_secs(1),
                    max: Duration::from_secs(5),
                },
            })
            .with_timeout(Duration::from_secs(DETECT_RUNTIME_TIMEOUT_SECS))
            .with_failure_action(FailureAction::FailWorkflow)
            .depends_on(&[DETECT_CONNECTION_MODE_STEP]),
        )
        // HTTP metadata discovery queries up to 3 endpoints sequentially
        // (/server_info, /model_info, /v1/models), each with METADATA_TIMEOUT (10s).
        // Keep the outer step timeout >= 30s so a slow first endpoint does not cancel
        // the entire step prematurely before fallback endpoints can return model_id.
        .add_step(
            StepDefinition::new(
                DISCOVER_METADATA_STEP,
                "Discover Metadata",
                Arc::new(DiscoverMetadataStep),
            )
            .with_retry(RetryPolicy {
                max_attempts: 3,
                backoff: BackoffStrategy::Fixed(Duration::from_secs(1)),
            })
            .with_timeout(Duration::from_secs(30))
            .with_failure_action(FailureAction::ContinueNextStep)
            .depends_on(&[DETECT_RUNTIME_STEP]),
        )
        .add_step(
            StepDefinition::new(
                DISCOVER_DP_STEP,
                "Discover DP Info",
                Arc::new(DiscoverDpInfoStep),
            )
            .with_retry(RetryPolicy {
                max_attempts: 3,
                backoff: BackoffStrategy::Fixed(Duration::from_secs(1)),
            })
            .with_timeout(Duration::from_secs(10))
            .with_failure_action(FailureAction::FailWorkflow)
            .depends_on(&[DISCOVER_METADATA_STEP]),
        )
        .add_step(
            StepDefinition::new(
                CREATE_LOCAL_WORKER_STEP,
                "Create Local Worker",
                Arc::new(CreateLocalWorkerStep),
            )
            .with_timeout(Duration::from_secs(5))
            .with_failure_action(FailureAction::FailWorkflow)
            .depends_on(&[gates.creation.unwrap_or(DISCOVER_DP_STEP)]),
        )
}

#[cfg(test)]
mod tests;
