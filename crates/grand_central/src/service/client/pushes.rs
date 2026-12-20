use std::num::NonZeroU32;

use tokio::{
    runtime::Handle,
    sync::{oneshot, watch},
    task::{self, JoinHandle},
};
use tracing::{error, info, warn};

use super::{Link, SpecPushes};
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

/// Use one reader per link to avoid duplicate replies. `put` must apply the engine's next
/// generation as given and return [`InProcess::apply`]'s result.
pub async fn apply_pushes(
    link: &Link,
    engine: &InProcess,
    catalog: &StageRegistry,
    denied_headers: &[&str],
    put: impl FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration>,
) {
    let channels = prepare_pushes(link, engine);
    read_pushes_loop(link, engine, catalog, denied_headers, channels, put).await;
}

fn prepare_pushes(link: &Link, engine: &InProcess) -> (SpecPushes, watch::Receiver<u32>) {
    engine.asks_a_controller();
    engine.affinity().set_told_block_sizes(link.hashing());
    let pushes = link.spec_pushes();
    let mut counts = link.gateways();
    state_hosts(engine, *counts.borrow_and_update());
    link.read_spec_from(engine.digest_in_force());
    (pushes, counts)
}

async fn read_pushes_loop(
    link: &Link,
    engine: &InProcess,
    catalog: &StageRegistry,
    denied_headers: &[&str],
    (mut pushes, mut counts): (SpecPushes, watch::Receiver<u32>),
    mut put: impl FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration>,
) {
    loop {
        let push = tokio::select! {
            biased;
            push = pushes.next() => push,
            Ok(()) = counts.changed() => {
                state_hosts(engine, *counts.borrow_and_update());
                continue;
            }
        };
        let Some(push) = push else {
            break;
        };
        // The link records any count update before the frame's push. Read again
        // to include that update or a newer one, whichever arm ran first.
        state_hosts(engine, *counts.borrow_and_update());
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

fn taken(
    push: &SpecPush,
    engine: &InProcess,
    catalog: &StageRegistry,
    denied_headers: &[&str],
    put: &mut impl FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration>,
) -> Result<bool, SpecRejected> {
    let (next, document) =
        passed(push, engine, catalog, denied_headers).inspect_err(|_| engine.spec_rejected())?;
    let Some(spec) = next else {
        return Ok(false);
    };
    put(document, spec)?;
    Ok(true)
}

/// Validates even a digest match because the digest omits fields such as `kind`.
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

pub(crate) struct PushReader {
    stop: oneshot::Sender<()>,
    read: JoinHandle<()>,
}

impl PushReader {
    /// The runtime waits for blocking tasks it cannot abort, so dropping the supervisor must drop
    /// `alive` too.
    pub(crate) fn start(
        link: Link,
        engine: &'static InProcess,
        catalog: StageRegistry,
        denied_headers: Vec<String>,
        put: impl FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration> + Send + 'static,
    ) -> Self {
        // Bind the engine synchronously so a delayed thread cannot overwrite a replacement link.
        let channels = prepare_pushes(&link, engine);
        let catalog = catalog.stating_hosts();
        let runtime = Handle::current();
        let (stop, stopped) = oneshot::channel::<()>();
        let (alive, gone) = oneshot::channel::<()>();
        let polling = runtime.clone();
        let mut thread = runtime.spawn_blocking(move || {
            let denied: Vec<&str> = denied_headers.iter().map(String::as_str).collect();
            let pushes = read_pushes_loop(&link, engine, &catalog, &denied, channels, put);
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
