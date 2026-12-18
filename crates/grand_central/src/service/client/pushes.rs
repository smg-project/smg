//! The controller pushes its spec for the host to use when the controller gives no decision.
//!
//! From the first poll of [`apply_pushes`], the engine treats the controller as the
//! sole recipient of load reports. Local limits that read them count no workers, emit
//! no metric rows, log no transitions and hold no request without a ticket.
//!
//! Each hello sets `reads_counts` for updates to `ControllerFrame.gateways`. On the first poll,
//! on changes and before each push, the reader passes the latest known count to
//! [`InProcess::set_hosts`]. With a registry that states counts, the default `share: auto`
//! gives each present gateway an equal share of the admission's limits.
//!
//! - A welcome without the count field means one host and the full `auto` share.
//! - On an open session with a controller that reports counts, the engine may wait up to
//!   one grace period after takeover plus one controller sweep for the first count.
//! - A disconnect preserves the last count. If the link has none at disconnect and gets
//!   neither a count nor a new session for one grace period, [`Link::gateways`] assumes one host.
//!
//! Controller generations can restart with the process. [`Link::spec_ack`] echoes the push's
//! generation and later hellos report the last accepted one. The engine numbers specs itself.
//!
//! Once the link knows the engine and breaker settings ([`Link::state_breaker_settings`]),
//! each hello includes a settings digest. A keeper reads the settings from `Objects`.
//! The digest uses the spec in force at hello time if the last accepted generation is
//! nonzero or the last push was refused. Otherwise it uses the unapplied state.

use std::num::NonZeroU32;

use tokio::{
    runtime::Handle,
    sync::oneshot,
    task::{self, JoinHandle},
};
use tracing::{error, info, warn};

use super::Link;
use crate::{
    document::{
        operator::{pushed_against, Format, SpecRejected},
        spec::{AppliedSpec, PolicySpec},
    },
    engine::InProcess,
    service::proto::SpecPush,
    stages::StageRegistry,
    store::StaleGeneration,
};

/// Read [`Link::spec_pushes`] in order, one at a time, starting with the latest.
/// Use one reader per link to avoid duplicate replies. Pushes replaced unread get no reply.
/// Pass the running spec's validation stages and the headers hidden from specs. Set
/// [`StageRegistry::stating_hosts`] or pushed `auto` takes the full limit despite gateway counts.
/// Accept a validated digest match without `put` unless `auto` assumed one host and `catalog`
/// states counts. That first push needs `put` for `auto` to follow the count.
/// `put` must apply the engine's next generation as given and return [`InProcess::apply`]'s
/// result. Failed checks and [`StaleGeneration`] refuse the push with the error text and keep
/// the current spec. Retry requires another push. Panics propagate from `put`.
/// The polling thread runs `put` and validation, which can take tens of milliseconds.
/// The future is `Send` if `put` is. It yields after each push. Poll shutdown first to drop it or
/// use [`LinkKeeper::read_pushes`](crate::service::worker_follower::LinkKeeper::read_pushes).
pub async fn apply_pushes(
    link: &Link,
    engine: &InProcess,
    catalog: &StageRegistry,
    denied_headers: &[&str],
    mut put: impl FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration>,
) {
    engine.asks_a_controller();
    let mut pushes = link.spec_pushes();
    let mut counts = link.gateways();
    let mut hashing = link.hashing_updates();
    state_hosts(engine, *counts.borrow_and_update());
    engine
        .affinity()
        .set_told_block_sizes(hashing.borrow_and_update().clone());
    link.read_spec_from(engine.digest_in_force());
    loop {
        let push = tokio::select! {
            // Prefer a ready push because it also consumes the latest count.
            biased;
            push = pushes.next() => push,
            Ok(()) = counts.changed() => {
                state_hosts(engine, *counts.borrow_and_update());
                continue;
            }
            Ok(()) = hashing.changed() => {
                engine
                    .affinity()
                    .set_told_block_sizes(hashing.borrow_and_update().clone());
                continue;
            }
        };
        let Some(push) = push else {
            break;
        };
        // The link records any count update before the frame's push. Read again
        // to include that update or a newer one, whichever arm ran first.
        state_hosts(engine, *counts.borrow_and_update());
        if hashing.has_changed().unwrap_or(false) {
            engine
                .affinity()
                .set_told_block_sizes(hashing.borrow_and_update().clone());
        }
        let generation = push.generation;
        let answer = match taken(&push, engine, catalog, denied_headers, &mut put) {
            Ok(applied) => {
                if applied {
                    info!(generation, "a pushed policy spec is in force");
                }
                Ok(())
            }
            Err(refused) => {
                warn!(generation, %refused, "a pushed policy spec is refused: the spec in force stays");
                Err(refused.to_string())
            }
        };
        link.spec_ack(generation, answer);
        task::yield_now().await;
    }
}

/// Zero means the link has no count yet. Keep the engine's count.
fn state_hosts(engine: &InProcess, gateways: u32) {
    if let Some(hosts) = NonZeroU32::new(gateways) {
        engine.set_hosts(hosts);
    }
}

/// `Ok(true)` accepts after `put` succeeds. `Ok(false)` accepts without reapplying.
fn taken(
    push: &SpecPush,
    engine: &InProcess,
    catalog: &StageRegistry,
    denied_headers: &[&str],
    put: &mut impl FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration>,
) -> Result<bool, SpecRejected> {
    // Count pre-apply refusals for the host's scrape. Apply counts its own refusals.
    let (next, document) =
        passed(push, engine, catalog, denied_headers).inspect_err(|_| engine.spec_rejected())?;
    let Some(spec) = next else {
        return Ok(false);
    };
    put(document, spec)?;
    Ok(true)
}

/// A controller may repeat its spec after every welcome. [`pushed_against`] checks size and
/// format and validates even a digest match because the digest omits fields such as `kind`.
fn passed(
    push: &SpecPush,
    engine: &InProcess,
    catalog: &StageRegistry,
    denied_headers: &[&str],
) -> Result<(Option<AppliedSpec>, PolicySpec), SpecRejected> {
    let format = Format::named(&push.format).ok_or_else(|| {
        let named = &push.format;
        SpecRejected::Unreadable(format!("the format {named:?} is neither yaml nor json"))
    })?;
    // Release the handle before apply so the engine can free the standing spec.
    let standing = engine.spec();
    pushed_against(&standing, catalog, denied_headers, &push.document, format)
}

/// Dropping the keeper's reader signals shutdown without the wait in [`Self::stop`].
pub(crate) struct PushReader {
    stop: oneshot::Sender<()>,
    read: JoinHandle<()>,
}

impl PushReader {
    /// Poll [`apply_pushes`] on a blocking thread to spare request threads. The runtime waits
    /// for blocking tasks it cannot abort, so dropping the supervisor must drop `alive` too.
    /// See [`LinkKeeper::read_pushes`](crate::service::worker_follower::LinkKeeper::read_pushes)
    /// for host counts and what happens if the reader exits on its own.
    pub(crate) fn start(
        link: Link,
        engine: &'static InProcess,
        catalog: StageRegistry,
        denied_headers: Vec<String>,
        put: impl FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration> + Send + 'static,
    ) -> Self {
        // Mark the engine before spawning so the first request sees it.
        engine.asks_a_controller();
        let catalog = catalog.stating_hosts();
        let runtime = Handle::current();
        let (stop, stopped) = oneshot::channel::<()>();
        let (alive, gone) = oneshot::channel::<()>();
        let polling = runtime.clone();
        let mut thread = runtime.spawn_blocking(move || {
            let denied: Vec<&str> = denied_headers.iter().map(String::as_str).collect();
            let pushes = apply_pushes(&link, engine, &catalog, &denied, put);
            polling.block_on(async {
                tokio::select! {
                    biased;
                    _ = gone => {}
                    () = pushes => {}
                }
            });
        });
        let read = runtime.spawn(async move {
            tokio::select! {
                _ = stopped => {
                    drop(alive);
                    if let Err(end) = thread.await {
                        warn!(%end, "the reader of the controller's policy specs did not end clean");
                    }
                }
                end = &mut thread => error!(
                    ?end,
                    "the reader of the controller's policy specs ended; the spec in force stays"
                ),
            }
        });
        Self { stop, read }
    }

    /// Wait for the reader to exit. Once `alive` drops, at most the current push can finish.
    pub(crate) async fn stop(self) {
        drop(self.stop);
        if let Err(error) = self.read.await {
            warn!(%error, "the reader of the controller's policy specs did not end clean");
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/client/pushes/tests.rs"]
mod tests;
