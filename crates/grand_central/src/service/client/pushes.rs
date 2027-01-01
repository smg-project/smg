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

/// Use one reader per link to avoid duplicate replies. Rebinding fences only subsequent gateway
/// counts and new push admissions to the last reader on an engine (earlier ones stay muted even
/// after it ends); an already-admitted `put` can still finish, so drain the previous reader first
/// for an exclusive policy handoff. `put` must apply the engine's next generation as given and
/// return [`InProcess::apply`]'s result.
pub async fn apply_pushes(
    link: &Link,
    engine: &InProcess,
    catalog: &StageRegistry,
    denied_headers: &[&str],
    put: impl FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration>,
) {
    let writer = bind_engine(link, engine);
    read_pushes(
        link,
        engine,
        writer.generation,
        catalog,
        denied_headers,
        put,
    )
    .await;
}

#[must_use = "dropping the guard retires the reader's generation, so it ignores later counts and pushes"]
struct HostsWriter<'a> {
    engine: &'a InProcess,
    generation: u64,
}

impl Drop for HostsWriter<'_> {
    fn drop(&mut self) {
        self.engine.retire_hosts_writer(self.generation);
    }
}

fn bind_engine<'a>(link: &Link, engine: &'a InProcess) -> HostsWriter<'a> {
    engine.asks_a_controller();
    HostsWriter {
        engine,
        generation: engine.claim_hosts_writer(link.hashing()),
    }
}

async fn read_pushes(
    link: &Link,
    engine: &InProcess,
    reader_generation: u64,
    catalog: &StageRegistry,
    denied_headers: &[&str],
    mut put: impl FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration>,
) {
    let mut pushes = link.spec_pushes();
    let mut counts = link.serving_bounds();
    if state_hosts(engine, reader_generation, counts.borrow_and_update().0) {
        link.read_spec_from(engine.digest_in_force());
    }
    loop {
        let push = tokio::select! {
            biased;
            push = pushes.next_in_session() => push,
            Ok(()) = counts.changed() => {
                let _ = state_hosts(engine, reader_generation, counts.borrow_and_update().0);
                continue;
            }
        };
        let Some((session, push)) = push else {
            break;
        };
        // The link records any count update before the frame's push. Read again
        // to include that update or a newer one, whichever arm ran first.
        if !state_hosts(engine, reader_generation, counts.borrow_and_update().0) {
            task::yield_now().await;
            continue;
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
        link.spec_ack_in_session(session, generation, answer);
        task::yield_now().await;
    }
}

/// Returns `true` while this reader still holds the engine's generation, even when `gateways` is
/// zero (the link has no count yet, leaving the engine's count unchanged). Returns `false` once
/// retired or superseded, in which case the push arm drops the push unanswered.
fn state_hosts(engine: &InProcess, reader_generation: u64, gateways: u32) -> bool {
    let active = engine.set_hosts_for(reader_generation, NonZeroU32::new(gateways));
    #[cfg(test)]
    tests::observe_hosts_check(engine, reader_generation, active);
    active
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
    _writer: HostsWriter<'static>,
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
        // Bind before spawning so a delayed thread cannot overwrite a replacement's hashing cell
        // or gateway count.
        let writer = bind_engine(&link, engine);
        let reader_generation = writer.generation;
        let catalog = catalog.stating_hosts();
        let runtime = Handle::current();
        let (stop, stopped) = oneshot::channel::<()>();
        let (alive, gone) = oneshot::channel::<()>();
        let polling = runtime.clone();
        let mut thread = runtime.spawn_blocking(move || {
            let denied: Vec<&str> = denied_headers.iter().map(String::as_str).collect();
            let pushes = read_pushes(&link, engine, reader_generation, &catalog, &denied, put);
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
        Self {
            _writer: writer,
            stop,
            read,
        }
    }

    pub(crate) async fn stop(self) {
        drop(self._writer);
        drop(self.stop);
        if let Err(error) = self.read.await {
            warn!(%error, "the reader of the controller's policy specs did not end clean");
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/client/pushes/tests.rs"]
mod tests;
