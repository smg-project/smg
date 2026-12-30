//! Moves a paused clock only while no packet crosses the real socket: left alone, the runtime lets
//! it jump to the next timer when a packet is late.

use tokio::sync::mpsc;
use wfaas::{EventSubscriber, WorkflowData, WorkflowEngine, WorkflowEvent, WorkflowId};

use super::*;

/// Awaits `work` on a clock that moves only once, by `moves` when `ready`.
pub(super) async fn on_held_clock<T>(
    work: impl std::future::Future<Output = T>,
    ready: impl FnMut() -> bool,
    moves: Duration,
) -> T {
    let done = AtomicBool::new(false);
    let (result, ()) = tokio::join!(
        async {
            let result = work.await;
            done.store(true, Ordering::Release);
            result
        },
        async {
            if hold_clock_until(&done, ready).await {
                tokio::time::advance(moves).await;
                hold_clock_until(&done, || done.load(Ordering::Acquire)).await;
            }
        }
    );
    result
}

struct Pauses(mpsc::UnboundedSender<Duration>);

#[async_trait]
impl EventSubscriber for Pauses {
    async fn on_event(&self, event: &WorkflowEvent) {
        if let WorkflowEvent::StepRetrying { delay, .. } = event {
            self.0.send(*delay).unwrap();
        }
    }
}

/// Runs a workflow to its end on a clock that moves only by the pause before each retry.
pub(super) async fn run_on_held_clock<D: WorkflowData>(
    engine: &WorkflowEngine<D>,
    definition: WorkflowId,
    data: D,
) -> WorkflowInstanceId {
    let (pauses_tx, mut pauses) = mpsc::unbounded_channel();
    let subscriber = Arc::new(Pauses(pauses_tx));
    engine.event_bus().subscribe(subscriber).await;
    let id = engine.start_workflow(definition, data).await.unwrap();
    while engine.active_workflow_count() > 0 {
        let mut pause = Duration::ZERO;
        hold_clock_until(&AtomicBool::new(false), || {
            pause = pauses.try_recv().unwrap_or_default();
            !pause.is_zero() || engine.active_workflow_count() == 0
        })
        .await;
        tokio::time::advance(pause).await;
    }
    id
}
