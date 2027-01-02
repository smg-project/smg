//! URL-keyed policy state outlives registry removal. Serialize its eviction with
//! publication under the fleet lock, but never hold that lock across the purge.

use std::{sync::Arc, time::Duration};

use tokio::sync::Notify;

use super::{FleetUpdate, Generation, Worker, WorkerRegistry};

/// An absent entry is idle. Publishers may overlap, cleanup is exclusive.
#[derive(Debug)]
pub(super) enum UrlActivity {
    Publishing(usize),
    Cleaning(CleanupWaiters),
}

#[derive(Debug, Default)]
pub(super) struct CleanupWaiters {
    publishers: Option<Arc<Notify>>,
    retry_import: Option<Arc<Notify>>,
}

impl FleetUpdate {
    pub(super) fn cleaning_url(&self, url: &str) -> bool {
        matches!(self.url_activity.get(url), Some(UrlActivity::Cleaning(_)))
    }
}

/// Exclusive right to evict state for an absent URL until this guard drops.
#[must_use = "keep the claim through URL-specific cleanup"]
pub struct UrlCleanup<'a, G: Generation> {
    registry: &'a WorkerRegistry<G>,
    url: &'a str,
}

impl<G: Generation> Drop for UrlCleanup<'_, G> {
    fn drop(&mut self) {
        let activity = self
            .registry
            .global_routing_update
            .lock()
            .url_activity
            .remove(self.url);
        self.registry.url_cleaned.notify_all();
        if let Some(UrlActivity::Cleaning(waiters)) = activity {
            if let Some(publishers) = waiters.publishers {
                publishers.notify_waiters();
            }
            if let Some(retry) = waiters.retry_import {
                retry.notify_one();
            }
        }
    }
}

/// Short-lived intent to publish. Registrations may still race one another;
/// only a cleanup must wait for their synchronous commits to finish.
#[must_use = "keep the claim through validation and publication of every worker"]
pub struct UrlPublications<'a, G: Generation> {
    registry: &'a WorkerRegistry<G>,
    workers: &'a [Arc<dyn Worker>],
}

impl<G: Generation> Drop for UrlPublications<'_, G> {
    fn drop(&mut self) {
        let mut update = self.registry.global_routing_update.lock();
        let mut released = false;
        for worker in self.workers {
            let url = worker.url();
            if let Some(UrlActivity::Publishing(count)) = update.url_activity.get_mut(url) {
                *count -= 1;
                if *count == 0 {
                    update.url_activity.remove(url);
                    released = true;
                }
            }
        }
        drop(update);
        if released {
            self.registry.url_cleaned.notify_all();
        }
    }
}

impl<G: Generation> WorkerRegistry<G> {
    /// Enable guarded eviction when composing a host that owns URL-keyed policy
    /// state. Configure before starting publishers, including the mesh adapter.
    pub fn enable_url_cleanup(&self, wait: Duration) {
        self.url_cleanup_wait.get_or_init(|| wait);
    }

    /// Maximum time a publisher on this registry can spend waiting for cleanup.
    /// Hosts without guarded eviction need no batch or mesh publication claims.
    pub fn url_cleanup_wait(&self) -> Option<Duration> {
        self.url_cleanup_wait.get().copied()
    }

    pub(super) fn wait_for_url_cleanup(&self, url: &str) {
        let mut update = self.global_routing_update.lock();
        self.url_cleaned.wait_while(&mut update, |u| {
            let blocked = u.cleaning_url(url);
            #[cfg(test)]
            tests::note_contention(self, blocked);
            blocked
        });
    }

    fn try_publish_urls<'a, W>(
        &'a self,
        workers: &'a [Arc<dyn Worker>],
        blocked: impl FnOnce(&mut CleanupWaiters) -> W,
    ) -> Result<UrlPublications<'a, G>, W> {
        let mut update = self.global_routing_update.lock();
        // Subscribe under the same lock that checks the entire batch, before
        // taking any claims. Unrelated URL purges never wake these publishers.
        for worker in workers {
            if let Some(UrlActivity::Cleaning(waiters)) = update.url_activity.get_mut(worker.url())
            {
                return Err(blocked(waiters));
            }
        }
        for worker in workers {
            let url = worker.url();
            if let Some(UrlActivity::Publishing(count)) = update.url_activity.get_mut(url) {
                *count += 1;
            } else {
                update
                    .url_activity
                    .insert(url.to_owned(), UrlActivity::Publishing(1));
            }
        }
        Ok(UrlPublications {
            registry: self,
            workers,
        })
    }

    /// A mesh pass must re-read the store rather than wait with a stale record.
    pub(super) fn try_publish_import<'a>(
        &'a self,
        worker: &'a Arc<dyn Worker>,
        retry: &Arc<Notify>,
    ) -> Option<UrlPublications<'a, G>> {
        self.try_publish_urls(std::slice::from_ref(worker), |waiters| {
            waiters.retry_import = Some(Arc::clone(retry));
        })
        .ok()
    }

    /// Wait without occupying an executor thread or reserving part of a batch.
    /// Hold the returned claim through validation and synchronous publication only.
    pub async fn claim_registration_batch<'a>(
        &'a self,
        workers: &'a [Arc<dyn Worker>],
    ) -> UrlPublications<'a, G> {
        loop {
            match self.try_publish_urls(workers, |waiters| {
                Arc::clone(waiters.publishers.get_or_insert_default()).notified_owned()
            }) {
                Ok(claim) => return claim,
                Err(finished) => finished.await,
            }
        }
    }

    /// Claim an absent worker's exact URL while deleting URL-keyed state on a
    /// blocking thread. Only a fresh registration at this URL has to wait. The
    /// claim holds no registry lock; drop it before calling back into membership.
    #[must_use = "do not evict unless the URL was claimed; hold the claim until eviction ends"]
    pub fn claim_url_cleanup<'a>(&'a self, url: &'a str) -> Option<UrlCleanup<'a, G>> {
        self.url_cleanup_wait()?;
        let mut update = self.global_routing_update.lock();
        self.url_cleaned.wait_while(&mut update, |u| {
            let blocked = u.url_activity.contains_key(url);
            #[cfg(test)]
            tests::note_contention(self, blocked);
            blocked
        });
        if self.get_by_url(url).is_some() {
            return None;
        }
        update.url_activity.insert(
            url.to_owned(),
            UrlActivity::Cleaning(CleanupWaiters::default()),
        );
        Some(UrlCleanup {
            registry: self,
            url,
        })
    }
}

#[cfg(test)]
mod tests;
