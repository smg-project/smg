//! A controller's pushed policy document, put in force on its host's own
//! engine.
//!
//! A host under a controller keeps an engine of its own, which decides the
//! requests the controller answers no decision for. The controller pushes
//! its document over the session ([`Link::spec_pushes`]), so that engine
//! decides under the document the controller runs. [`apply_pushes`] reads
//! each push by the pass every source's document takes, hands its host a
//! document to put in force, and answers the controller
//! ([`Link::spec_ack`]).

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

/// Reads the documents the controller pushes over `link` and has each put
/// in force on `engine`, the host's own, for as long as the future is
/// polled. The call ends where its future is dropped and nowhere else: its
/// host drops it at shutdown. A panic of `put` unwinds out of it.
///
/// The pass and `put` run on the thread that polls the future, and a pass
/// validates for tens of milliseconds. A host that keeps its request
/// threads free of that polls the future on a blocking thread of its
/// runtime, raced there against the host's own shutdown signal: a
/// blocking task cannot be aborted, and a runtime's drop waits for every
/// one to end. The future yields once behind each push, so a race that
/// looks at its signal first hears it ahead of the next push, even one
/// that arrived under the push before. A host under a link's keeper
/// writes none of that: the keeper starts such a reader, stops it and
/// waits for it
/// ([`LinkKeeper::read_pushes`](crate::service::worker_follower::LinkKeeper::read_pushes)).
///
/// Each push takes the pass every source's document takes: the size bound,
/// the form, the digest, then the validator over `catalog`, the stages the
/// host validated its running document over, and `denied_headers`, the
/// header names it denies a document's view. A push the pass refuses is
/// answered refused in the pass's own words, and the document before
/// stands.
///
/// **The number is the engine's own.** A pushed document runs under the
/// next number of `engine`, whatever its bytes write and whatever number
/// the controller pushed it under. A controller's number starts again with
/// its process, and an engine's only rises ([`InProcess::apply`]). The
/// controller's number goes back in the answer and into every later hello
/// of the link, and nowhere else.
///
/// **A document the engine runs already is taken, and nothing is
/// applied.** The test is the document's digest against the standing
/// one's, never a number: a controller can push its document behind every
/// welcome. It holds too where the document the host started under is the
/// controller's.
///
/// Any other document is handed to `put`, with the generation it validated
/// into. `put` puts that generation in force and answers what
/// [`InProcess::apply`] answered, and the push is answered taken behind
/// its `Ok`. A host with nothing to do around that call passes
/// `|_, spec| engine.apply(spec)`. A `put` that answers
/// [`StaleGeneration`], as where its host applied a document beside this
/// call, is answered refused in that error's words. Nothing is tried
/// again: the controller's next push is the retry.
///
/// One push is read at a time, in the link's order, and one that another
/// replaced unread is answered by nothing. One reader a link: a second
/// reads the same pushes and answers each again. A reader that starts
/// behind a push reads the last one first ([`Link::spec_pushes`]). The
/// future is `Send` where `put` is.
///
/// **The engine's host is under a controller from the first poll.** Such a
/// host hears no load report: its controller alone hears them. So a load
/// limit of `engine` that reads a load report counts nothing there. Its
/// series show no row of it, its log says no turn of it, and it holds no
/// request that states no ticket.
pub async fn apply_pushes(
    link: &Link,
    engine: &InProcess,
    catalog: &StageRegistry,
    denied_headers: &[&str],
    mut put: impl FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration>,
) {
    engine.asks_a_controller();
    let mut pushes = link.spec_pushes();
    while let Some(push) = pushes.next().await {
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
        // A turn for a signal the future is raced against: a push that
        // arrived under this one is not read in the poll that answered it.
        task::yield_now().await;
    }
}

/// Has `push`'s document put in force where the engine does not run it
/// already. `Ok(true)`: `put` took it. `Ok(false)`: the engine runs it, and
/// nothing was applied.
fn taken(
    push: &SpecPush,
    engine: &InProcess,
    catalog: &StageRegistry,
    denied_headers: &[&str],
    put: &mut impl FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration>,
) -> Result<bool, SpecRejected> {
    // A push its pass refuses is one document the engine was handed and
    // refused: the engine counts it for its host's scrape. A `put` that
    // refuses answers the engine's own apply, which counted it there.
    let (next, document) =
        passed(push, engine, catalog, denied_headers).inspect_err(|_| engine.spec_rejected())?;
    let Some(spec) = next else {
        return Ok(false);
    };
    put(document, spec)?;
    Ok(true)
}

/// The pass of `push`'s document against the one `engine` runs
/// ([`pushed_against`]): the generation it validated into, none where the
/// engine runs that document already, and the document as read.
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
    // The handle is let go ahead of the apply: the standing document is the
    // engine's to free.
    let standing = engine.spec();
    pushed_against(&standing, catalog, denied_headers, &push.document, format)
}

/// A reader of a link's pushes on a blocking thread of its runtime: what a
/// link's keeper starts, stops and waits for
/// ([`LinkKeeper::read_pushes`](crate::service::worker_follower::LinkKeeper::read_pushes)).
/// Dropped unstopped, it ends without the wait [`Self::stop`] makes.
pub(crate) struct PushReader {
    /// Ends the reader where it is dropped.
    stop: oneshot::Sender<()>,
    /// Ends once the reader's thread has ended.
    read: JoinHandle<()>,
}

impl PushReader {
    /// Starts [`apply_pushes`] over `link`, polled on a blocking thread of
    /// the runtime the call is made in, so no other thread of that runtime
    /// waits for a pass.
    ///
    /// A blocking thread cannot be aborted, and a runtime's end waits for
    /// each one. So the reader is raced there against a signal that fires
    /// where the answered reader is stopped or dropped, and where the
    /// runtime drops the task that holds the signal's other end. The race
    /// looks at the signal first, and [`apply_pushes`] yields behind each
    /// push: once the signal fired, a push that waits behind the one in
    /// hand is not read. A reader that ends by itself says so in one error
    /// line and is not started again: the document in force then stays.
    pub(crate) fn start(
        link: Link,
        engine: &'static InProcess,
        catalog: StageRegistry,
        denied_headers: Vec<String>,
        put: impl FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration> + Send + 'static,
    ) -> Self {
        // Said here, ahead of the reader's thread: the host's first
        // request finds the word.
        engine.asks_a_controller();
        let runtime = Handle::current();
        let (stop, stopped) = oneshot::channel::<()>();
        let (alive, gone) = oneshot::channel::<()>();
        let polling = runtime.clone();
        let mut thread = runtime.spawn_blocking(move || {
            let denied: Vec<&str> = denied_headers.iter().map(String::as_str).collect();
            let pushes = apply_pushes(&link, engine, &catalog, &denied, put);
            polling.block_on(async {
                tokio::select! {
                    // The signal first: once it fired, a push that waits
                    // behind the one in hand is not read.
                    biased;
                    _ = gone => {}
                    () = pushes => {}
                }
            });
        });
        let read = runtime.spawn(async move {
            tokio::select! {
                // The owner's word, or its drop: the reader's thread is
                // told, and this task ends once that thread has.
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

    /// Ends the reader and waits for its thread: for one push at the most,
    /// with its pass and its apply.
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
