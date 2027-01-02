use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

use parking_lot::Mutex;
use smg_worker::registry::WorkerId;
use wfaas::{EventSubscriber, InMemoryStore, WorkflowEngine};

use super::{
    create_mcp_registration_workflow, create_tokenizer_registration_workflow,
    create_wasm_module_registration_workflow, create_wasm_module_removal_workflow,
    create_worker_registration_workflow, create_worker_removal_workflow,
    create_worker_update_workflow, McpWorkflowData, TokenizerWorkflowData,
    WasmRegistrationWorkflowData, WasmRemovalWorkflowData, WorkerRemovalWorkflowData,
    WorkerUpdateWorkflowData,
};
use crate::{config::RouterConfig, workflow::data::WorkerWorkflowData};

/// The TTL runs from the last update and must outlast the few seconds waiters need to poll.
const TERMINAL_STATE_TTL: Duration = Duration::from_secs(300);

const STATE_SWEEP_INTERVAL: Duration = Duration::from_secs(60);

pub type WorkerRegistrationEngine =
    WorkflowEngine<WorkerWorkflowData, InMemoryStore<WorkerWorkflowData>>;

pub type WorkerRemovalEngine =
    WorkflowEngine<WorkerRemovalWorkflowData, InMemoryStore<WorkerRemovalWorkflowData>>;

pub type WorkerUpdateEngine =
    WorkflowEngine<WorkerUpdateWorkflowData, InMemoryStore<WorkerUpdateWorkflowData>>;

pub type McpEngine = WorkflowEngine<McpWorkflowData, InMemoryStore<McpWorkflowData>>;

pub type TokenizerEngine =
    WorkflowEngine<TokenizerWorkflowData, InMemoryStore<TokenizerWorkflowData>>;

pub type WasmRegistrationEngine =
    WorkflowEngine<WasmRegistrationWorkflowData, InMemoryStore<WasmRegistrationWorkflowData>>;

pub type WasmRemovalEngine =
    WorkflowEngine<WasmRemovalWorkflowData, InMemoryStore<WasmRemovalWorkflowData>>;

type AcquisitionWaiters = Mutex<HashMap<WorkerId, Vec<(Vec<u64>, Arc<AtomicBool>)>>>;

pub(crate) struct AcquisitionWatch {
    waiters: Arc<AcquisitionWaiters>,
    worker_id: WorkerId,
    acquired: Arc<AtomicBool>,
}

impl AcquisitionWatch {
    pub(crate) fn acquired(&self) -> bool {
        self.acquired.load(Ordering::Acquire)
    }
}

impl Drop for AcquisitionWatch {
    fn drop(&mut self) {
        let mut waiters = self.waiters.lock();
        if let Some(flags) = waiters.get_mut(&self.worker_id) {
            flags.retain(|(_, flag)| !Arc::ptr_eq(flag, &self.acquired));
            if flags.is_empty() {
                waiters.remove(&self.worker_id);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct WorkflowEngines {
    pub worker_registration: Arc<WorkerRegistrationEngine>,
    pub worker_removal: Arc<WorkerRemovalEngine>,
    pub worker_update: Arc<WorkerUpdateEngine>,
    pub mcp: Arc<McpEngine>,
    pub tokenizer: Arc<TokenizerEngine>,
    pub wasm_registration: Arc<WasmRegistrationEngine>,
    pub wasm_removal: Arc<WasmRemovalEngine>,
    acquisitions: Arc<AcquisitionWaiters>,
}

impl WorkflowEngines {
    /// Requires a Tokio runtime because it spawns periodic state sweepers.
    #[expect(
        clippy::expect_used,
        reason = "Workflow registration uses compile-time-known step/transition definitions that cannot fail at runtime — a failure here indicates a programming error in workflow construction"
    )]
    pub fn new(router_config: &RouterConfig) -> Self {
        let worker_registration = WorkflowEngine::new();
        worker_registration
            .register_workflow(create_worker_registration_workflow(router_config))
            .expect("worker_registration workflow should be valid");

        let worker_removal = WorkflowEngine::new();
        worker_removal
            .register_workflow(create_worker_removal_workflow())
            .expect("worker_removal workflow should be valid");

        let worker_update = WorkflowEngine::new();
        worker_update
            .register_workflow(create_worker_update_workflow())
            .expect("worker_update workflow should be valid");

        let mcp = WorkflowEngine::new();
        mcp.register_workflow(create_mcp_registration_workflow())
            .expect("mcp_registration workflow should be valid");

        let tokenizer = WorkflowEngine::new();
        tokenizer
            .register_workflow(create_tokenizer_registration_workflow())
            .expect("tokenizer_registration workflow should be valid");

        let wasm_registration = WorkflowEngine::new();
        wasm_registration
            .register_workflow(create_wasm_module_registration_workflow())
            .expect("wasm_module_registration workflow should be valid");

        let wasm_removal = WorkflowEngine::new();
        wasm_removal
            .register_workflow(create_wasm_module_removal_workflow())
            .expect("wasm_module_removal workflow should be valid");

        let engines = Self {
            worker_registration: Arc::new(worker_registration),
            worker_removal: Arc::new(worker_removal),
            worker_update: Arc::new(worker_update),
            mcp: Arc::new(mcp),
            tokenizer: Arc::new(tokenizer),
            wasm_registration: Arc::new(wasm_registration),
            wasm_removal: Arc::new(wasm_removal),
            acquisitions: Arc::default(),
        };
        engines.start_state_sweepers();
        engines
    }

    pub(crate) fn watch_acquisition(
        &self,
        worker_id: &WorkerId,
        admissions: Vec<u64>,
    ) -> AcquisitionWatch {
        let acquired = Arc::new(AtomicBool::new(false));
        self.acquisitions
            .lock()
            .entry(worker_id.clone())
            .or_default()
            .push((admissions, Arc::clone(&acquired)));
        AcquisitionWatch {
            waiters: Arc::clone(&self.acquisitions),
            worker_id: worker_id.clone(),
            acquired,
        }
    }

    /// Called only once `worker_id`'s worker is in the registry: a watch placed after this call
    /// misses the flag and relies on its own worker lookup to find that worker.
    pub(crate) fn note_acquired(&self, worker_id: &WorkerId, admission: u64) {
        if let Some(waiters) = self.acquisitions.lock().get(worker_id) {
            for (watched, flag) in waiters {
                if watched.contains(&admission) {
                    flag.store(true, Ordering::Release);
                }
            }
        }
    }

    /// Waiters clean up only when they find terminal state. Sweepers reclaim it for workflows
    /// that outlive their waiters and stop on engine shutdown.
    fn start_state_sweepers(&self) {
        self.worker_registration
            .start_cleanup_task(Some(TERMINAL_STATE_TTL), Some(STATE_SWEEP_INTERVAL));
        self.worker_removal
            .start_cleanup_task(Some(TERMINAL_STATE_TTL), Some(STATE_SWEEP_INTERVAL));
        self.worker_update
            .start_cleanup_task(Some(TERMINAL_STATE_TTL), Some(STATE_SWEEP_INTERVAL));
        self.mcp
            .start_cleanup_task(Some(TERMINAL_STATE_TTL), Some(STATE_SWEEP_INTERVAL));
        self.tokenizer
            .start_cleanup_task(Some(TERMINAL_STATE_TTL), Some(STATE_SWEEP_INTERVAL));
        self.wasm_registration
            .start_cleanup_task(Some(TERMINAL_STATE_TTL), Some(STATE_SWEEP_INTERVAL));
        self.wasm_removal
            .start_cleanup_task(Some(TERMINAL_STATE_TTL), Some(STATE_SWEEP_INTERVAL));
    }

    pub async fn subscribe_all<S: EventSubscriber + 'static>(&self, subscriber: Arc<S>) {
        self.worker_registration
            .event_bus()
            .subscribe(subscriber.clone())
            .await;
        self.worker_removal
            .event_bus()
            .subscribe(subscriber.clone())
            .await;
        self.worker_update
            .event_bus()
            .subscribe(subscriber.clone())
            .await;
        self.mcp.event_bus().subscribe(subscriber.clone()).await;
        self.tokenizer
            .event_bus()
            .subscribe(subscriber.clone())
            .await;
        self.wasm_registration
            .event_bus()
            .subscribe(subscriber.clone())
            .await;
        self.wasm_removal.event_bus().subscribe(subscriber).await;
    }
}
