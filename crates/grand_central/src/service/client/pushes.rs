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

use tracing::{info, warn};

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
/// one to end.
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
pub async fn apply_pushes(
    link: &Link,
    engine: &InProcess,
    catalog: &StageRegistry,
    denied_headers: &[&str],
    mut put: impl FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration>,
) {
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
    let format = Format::named(&push.format).ok_or_else(|| {
        let named = &push.format;
        SpecRejected::Unreadable(format!("the format {named:?} is neither yaml nor json"))
    })?;
    // The handle is let go ahead of the apply: the standing document is the
    // engine's to free.
    let (next, document) = {
        let standing = engine.spec();
        pushed_against(&standing, catalog, denied_headers, &push.document, format)?
    };
    let Some(spec) = next else {
        return Ok(false);
    };
    put(document, spec)?;
    Ok(true)
}

#[cfg(test)]
#[path = "../../../tests/unit/service/client/pushes/tests.rs"]
mod tests;
