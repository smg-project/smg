use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use tokio::sync::RwLock;
use tracing::{error, info, warn};

use crate::types::{StepId, WorkflowId, WorkflowInstanceId};

const DEFAULT_SUBSCRIBER_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Clone)]
pub enum WorkflowEvent {
    WorkflowStarted {
        instance_id: WorkflowInstanceId,
        definition_id: WorkflowId,
    },
    StepStarted {
        instance_id: WorkflowInstanceId,
        step_id: StepId,
        attempt: u32,
    },
    StepSucceeded {
        instance_id: WorkflowInstanceId,
        step_id: StepId,
        duration: Duration,
    },
    StepFailed {
        instance_id: WorkflowInstanceId,
        step_id: StepId,
        error: String,
        will_retry: bool,
    },
    StepRetrying {
        instance_id: WorkflowInstanceId,
        step_id: StepId,
        attempt: u32,
        delay: Duration,
    },
    WorkflowCompleted {
        instance_id: WorkflowInstanceId,
        duration: Duration,
    },
    WorkflowFailed {
        instance_id: WorkflowInstanceId,
        failed_step: StepId,
        error: String,
    },
    WorkflowCancelled {
        instance_id: WorkflowInstanceId,
    },
}

#[async_trait]
pub trait EventSubscriber: Send + Sync {
    async fn on_event(&self, event: &WorkflowEvent);
}

/// Each notification runs in its own task with a timeout (30 seconds by default).
/// A slow handler does not hold up the others. A panic ends only that task.
/// On timeout the bus drops the handler future and logs the subscriber index.
pub struct EventBus {
    subscribers: Arc<RwLock<Vec<Arc<dyn EventSubscriber>>>>,
    subscriber_timeout: Duration,
}

impl EventBus {
    pub fn new() -> Self {
        Self::with_timeout(DEFAULT_SUBSCRIBER_TIMEOUT)
    }

    pub fn with_timeout(timeout: Duration) -> Self {
        Self {
            subscribers: Arc::new(RwLock::new(Vec::new())),
            subscriber_timeout: timeout,
        }
    }

    pub async fn subscribe(&self, subscriber: Arc<dyn EventSubscriber>) {
        self.subscribers.write().await.push(subscriber);
    }

    /// Removes subscriptions by `Arc` pointer equality. Returns true if any were removed.
    pub async fn unsubscribe(&self, subscriber: &Arc<dyn EventSubscriber>) -> bool {
        let mut subs = self.subscribers.write().await;
        let len_before = subs.len();
        subs.retain(|s| !Arc::ptr_eq(s, subscriber));
        subs.len() < len_before
    }

    /// Returns after spawning all subscriber tasks, without waiting for them to finish.
    pub async fn publish(&self, event: WorkflowEvent) {
        self.notify_all(&event).await;
    }

    /// Waits for all subscriber tasks to finish or time out, ignoring panics.
    pub async fn publish_and_wait(&self, event: WorkflowEvent) {
        for handle in self.notify_all(&event).await {
            let _ = handle.await;
        }
    }

    async fn notify_all(&self, event: &WorkflowEvent) -> Vec<tokio::task::JoinHandle<()>> {
        let subscribers: Vec<_> = self.subscribers.read().await.iter().cloned().collect();
        let timeout = self.subscriber_timeout;
        subscribers
            .into_iter()
            .enumerate()
            .map(|(idx, subscriber)| {
                let event = event.clone();
                #[expect(
                    clippy::disallowed_methods,
                    reason = "one task per subscriber; the caller drops the handles or awaits them"
                )]
                tokio::spawn(async move {
                    if tokio::time::timeout(timeout, subscriber.on_event(&event))
                        .await
                        .is_err()
                    {
                        warn!(
                            subscriber_index = idx,
                            timeout_secs = timeout.as_secs(),
                            "Event subscriber timed out"
                        );
                    }
                })
            })
            .collect()
    }
}

impl Default for EventBus {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for EventBus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EventBus").finish_non_exhaustive()
    }
}

pub struct LoggingSubscriber;

#[async_trait]
impl EventSubscriber for LoggingSubscriber {
    async fn on_event(&self, event: &WorkflowEvent) {
        match event {
            WorkflowEvent::WorkflowStarted {
                instance_id,
                definition_id,
            } => {
                info!(
                    instance_id = %instance_id,
                    definition_id = %definition_id,
                    "Workflow started"
                );
            }
            WorkflowEvent::StepStarted {
                instance_id,
                step_id,
                attempt,
            } => {
                info!(
                    instance_id = %instance_id,
                    step_id = %step_id,
                    attempt = attempt,
                    "Step started"
                );
            }
            WorkflowEvent::StepSucceeded {
                instance_id,
                step_id,
                duration,
            } => {
                info!(
                    instance_id = %instance_id,
                    step_id = %step_id,
                    duration_ms = duration.as_millis(),
                    "Step succeeded"
                );
            }
            WorkflowEvent::StepFailed {
                instance_id,
                step_id,
                error,
                will_retry,
            } => {
                warn!(
                    instance_id = %instance_id,
                    step_id = %step_id,
                    error = error,
                    will_retry = will_retry,
                    "Step failed"
                );
            }
            WorkflowEvent::StepRetrying {
                instance_id,
                step_id,
                attempt,
                delay,
            } => {
                info!(
                    instance_id = %instance_id,
                    step_id = %step_id,
                    attempt = attempt,
                    delay_ms = delay.as_millis(),
                    "Step retrying"
                );
            }
            WorkflowEvent::WorkflowCompleted {
                instance_id,
                duration,
            } => {
                info!(
                    instance_id = %instance_id,
                    duration_ms = duration.as_millis(),
                    "Workflow completed"
                );
            }
            WorkflowEvent::WorkflowFailed {
                instance_id,
                failed_step,
                error,
            } => {
                error!(
                    instance_id = %instance_id,
                    failed_step = %failed_step,
                    error = error,
                    "Workflow failed"
                );
            }
            WorkflowEvent::WorkflowCancelled { instance_id } => {
                info!(instance_id = %instance_id, "Workflow cancelled");
            }
        }
    }
}
