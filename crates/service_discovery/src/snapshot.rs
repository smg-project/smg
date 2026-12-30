#[cfg(any(feature = "consul", feature = "slurm"))]
use std::collections::HashSet;
use std::fmt::Display;

use tokio::time::Instant;
use tracing::{info, warn};

use super::{
    host::DiscoveryHost,
    provider::DiscoveryKind,
    reconciler::{self, DesiredState},
    series,
};

#[cfg(any(feature = "consul", feature = "slurm"))]
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Skip {
    /// The `reason` of `smg_discovery_skipped_total`.
    pub(super) reason: &'static str,
    pub(super) message: String,
}

/// Counted on every read, and logged only when it first appears.
#[cfg(any(feature = "consul", feature = "slurm"))]
pub(super) struct SkipLog {
    kind: DiscoveryKind,
    provider: &'static str,
    last: HashSet<String>,
}

#[cfg(any(feature = "consul", feature = "slurm"))]
impl SkipLog {
    pub(super) fn new(kind: DiscoveryKind, provider: &'static str) -> Self {
        Self {
            kind,
            provider,
            last: HashSet::new(),
        }
    }

    pub(super) fn record(&mut self, skipped: Vec<Skip>) {
        let mut last = HashSet::new();
        for skip in skipped {
            series::record_skip(self.kind.metric_label(), skip.reason);
            if !self.last.contains(&skip.message) {
                warn!("{} left out {}", self.provider, skip.message);
            }
            last.insert(skip.message);
        }
        self.last = last;
    }
}

pub(super) trait SnapshotError: Display {
    /// The `reason` of `smg_discovery_snapshot_errors_total`.
    fn metric_reason(&self) -> &'static str;
}

/// The last snapshot a provider read successfully; a read that fails leaves it in place, so a
/// broken source never removes a worker.
pub(super) struct LastGood {
    kind: DiscoveryKind,
    source: String,
    noun: &'static str,
    desired: Option<DesiredState>,
}

impl LastGood {
    pub(super) fn new(kind: DiscoveryKind, source: String, noun: &'static str) -> Self {
        Self {
            kind,
            source,
            noun,
            desired: None,
        }
    }

    pub(super) fn update<E: SnapshotError>(&mut self, read: Result<DesiredState, E>) {
        match read {
            Ok(desired) => {
                if self.desired.as_ref() != Some(&desired) {
                    info!("{} lists {} worker(s)", self.source, desired.workers.len());
                }
                self.desired = Some(desired);
            }
            Err(error) => {
                series::record_snapshot_error(self.kind.metric_label(), error.metric_reason());
                if self.desired.is_some() {
                    warn!("{error}; keeping the last good {}", self.noun);
                } else {
                    warn!("{error}; no workers discovered yet");
                }
            }
        }
    }

    #[cfg(all(test, any(feature = "consul", feature = "file")))]
    pub(super) fn desired(&self) -> Option<&DesiredState> {
        self.desired.as_ref()
    }

    pub(super) async fn reconcile(&self, host: &dyn DiscoveryHost, started_at: Instant) {
        if let Some(desired) = &self.desired {
            reconciler::reconcile(desired, self.kind, host, started_at).await;
        }
    }
}
