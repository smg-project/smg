//! One call for one request of a host that runs under a controller: the
//! controller is asked over the host's link
//! ([`InProcess::place_asked`]), and the request is placed on the host's
//! own worker object ([`Asked::place`]). Where the controller gives no
//! answer, the host's engine decides the request itself
//! ([`InProcess::place`]).
//!
//! The call stands in two halves around its one wait. A [`PlaceRequest`]
//! is not [`Send`], and a host's handler is: its caller states the request
//! once for each half, between two awaits, and keeps nothing of it across
//! the wait.
//!
//! - The first half makes the request under the document in force, as
//!   [`InProcess::place`] makes it, and writes the frame of its ask. The
//!   future it answers holds the frame and nothing of the request, sends
//!   it, and waits for the answer no longer than its caller says.
//! - The second half reads the answer against the request stated again,
//!   over its lists as they stand now. A target names its worker by the id
//!   of the worker's record, and the holder of the host's worker objects
//!   knows the object that stands for it ([`Objects::object`]). The first
//!   target whose object stands in the request's list, is ready, and is
//!   admitted by the route's own rule ([`PlaceRequest::admits`]) is taken.
//!   The placement holds the answer's lease: what its host says of the
//!   request goes to the controller over the link.
//!
//! **One ask a call.** Where none of the answer's targets can be sent to,
//! the answer's lease is given up as a commit that failed and the host's
//! engine decides. A second ask would be a second wait, and no frame
//! states the route's rule: the rule is asked of the answer's targets, here.
//!
//! **What the host decides itself.** A request the controller gave no
//! answer for, whatever the cause, and one none of whose targets holds. A
//! controller's shed and its queue are the request's answer. A pair and an
//! encode request are not asked: the host's engine decides them.

use std::{
    fmt,
    future::Future,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use smg_worker::{identity::basic::Worker, registry::Generation};

use super::{picked, sendable, target, Made, PlaceRequest, Unplaced};
use crate::{
    engine::{
        decision::Pick,
        decision_engine::RequestMaker,
        in_process::{lists::LentList, InProcess, WorkerLists},
        records::worker_id,
        view::{fingerprint, WorkerId},
    },
    service::{
        client::{wire, Link},
        controller::MAX_REQUEST_ID,
        proto,
    },
    tracking::{lease::ReleaseReason, DecisionGuard, Placement},
    worker_host::Objects,
};

/// The number the next ask of a request that states no id goes under.
static MINTED: AtomicU64 = AtomicU64::new(0);

/// A controller's answer to one request, waited for and not yet placed
/// ([`InProcess::place_asked`]).
///
/// Its holder places the request by it between two awaits
/// ([`Self::place`]), which takes the value whole: an answer is neither
/// copied nor cloned. One dropped unplaced gives the answer's lease up, as
/// a guard dropped with a report owed does ([`DecisionGuard`]).
#[must_use = "an answer is placed by `Asked::place`: one dropped gives its lease up"]
pub struct Asked<'k, G> {
    /// The host's engine: it decides the request where the answer places
    /// none.
    engine: &'static InProcess,
    /// The holder of the host's worker objects, by their records' ids.
    objects: &'k Objects<G>,
    /// The controller's decision, held. None where the controller gave no
    /// answer, and for a request that was not asked.
    answer: Option<Box<DecisionGuard<&'static InProcess>>>,
}

impl<G> fmt::Debug for Asked<'_, G> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Asked")
            .field("answer", &self.answer)
            .finish_non_exhaustive()
    }
}

impl InProcess {
    /// Asks the controller behind `link` to decide one request, for a host
    /// that runs under a controller: the first half of that host's one
    /// call for a request, and [`Asked::place`] is the second.
    ///
    /// The request is made here, before the call returns, under the
    /// document in force, as [`Self::place`] makes it: its keys derived
    /// and its prompt's blocks hashed. Its frame states, beside the facts
    /// a decision reads:
    ///
    /// - the id the ask goes under: the request's own id, else its
    ///   `explain_id`, else the value of the header its
    ///   `explain_id_header` names, else a number this call counts. An id
    ///   longer than a frame carries goes as its fingerprint, never cut;
    /// - `wait` as the time the controller has to decide. The request's
    ///   own budget ([`PlaceRequest::budget_micros`]) is its engine's, and
    ///   is not read here;
    /// - the workers the request's failed attempts were sent to
    ///   ([`PlaceRequest::tried`]), each by the id of its record: the one
    ///   `objects` holds for the worker of that id in the request's list;
    /// - the number the request names its worker by, under a document
    ///   whose binding names a target source.
    ///
    /// The future this call answers holds the frame and nothing of
    /// `request`: it is [`Send`] where the request is not. It sends the
    /// frame over `link` and waits for the answer, `wait` at most.
    ///
    /// A single request is asked. A pair's request, an encode request's and
    /// one over no list are not: the future answers at once, and the host's
    /// engine decides them ([`Asked::place`]). Neither is a request while
    /// no session stands on the link, one whose `wait` is zero, or one
    /// whose hard demand the session's protocol does not state: nothing of
    /// such a request is sent.
    ///
    /// While no session stands on the link, nothing of the request is made
    /// here either, and the future answers at once: a host whose
    /// controller is away makes each request once, in its own engine's
    /// call. A session that comes or goes beside that read costs one
    /// request one making more, or one ask the link answers as ended:
    /// neither changes an answer.
    ///
    /// The route's own rule ([`PlaceRequest::admits`]), the request's ring
    /// and its prompt's entry in a lent tree cross in no frame.
    pub fn place_asked<'k, G: Generation>(
        &'static self,
        link: &'k Link,
        objects: &'k Objects<G>,
        request: &PlaceRequest<'_>,
        wait: Duration,
    ) -> impl Future<Output = Asked<'k, G>> + Send + use<'k, G> {
        // The handle counts its lease's span from the instant the ask
        // leaves: read here, for a request that is asked and for no other.
        let ask = frame(self, link, objects, request, wait).map(|frame| (frame, Instant::now()));
        async move {
            let answer = match ask {
                Some((frame, now)) => {
                    let held = DecisionGuard::answered(link, frame, now, wait, |_, _| Ok(()));
                    // Why there is no answer changes nothing: the host's
                    // engine decides the request.
                    held.await.ok().map(Box::new)
                }
                None => None,
            };
            Asked {
                engine: self,
                objects,
                answer,
            }
        }
    }
}

/// The frame `request` is asked by over `link`, with the block hashes left
/// out of it ([`wire::request`]), and none for a request that is not asked
/// ([`InProcess::place_asked`]). The request is made once, under the
/// document in force, with every block its document reads hashed here: a
/// controller reads no tree its asker lends.
fn frame<G: Generation>(
    engine: &'static InProcess,
    link: &Link,
    objects: &Objects<G>,
    request: &PlaceRequest<'_>,
    wait: Duration,
) -> Option<(proto::DecideRequest, usize)> {
    let WorkerLists::Single(list) = request.lists else {
        return None;
    };
    // Ahead of the making: a host whose controller is away makes each
    // request once, in its own engine's call.
    if request.encode.is_some() || !link.stands() {
        return None;
    }
    let rows = tried_rows(objects, list, request.tried);
    let digest: [u8; 8];
    let document = engine.in_force();
    let spec = &engine.under(&document).document.spec;
    let made = Made {
        // A wait past the field's range is the longest the field states.
        budget_micros: u32::try_from(wait.as_micros()).unwrap_or(u32::MAX),
        ..Made::new(engine, request, &[])
    };
    let mut stated = made.make(spec);
    DecisionGuard::<&'static InProcess>::sendable(link, &stated).ok()?;
    stated.facts.tried = &rows;
    let id = if stated.id.is_empty() {
        made.explain_id()
    } else {
        stated.id
    };
    stated.id = match id.len() {
        0 => {
            digest = MINTED.fetch_add(1, Ordering::Relaxed).to_be_bytes();
            &digest
        }
        1..=MAX_REQUEST_ID => id,
        _ => {
            digest = fingerprint(id).to_be_bytes();
            &digest
        }
    };
    // Whether a binding names a target source was decided when the
    // document was applied: under one that names none, no header is read.
    let named = spec
        .names_target()
        .then(|| target::number(spec, request))
        .flatten();
    Some(wire::request(&stated, named))
}

/// The workers of `list` among `tried`, each by the id of its record as
/// `objects` holds it. A request's host names a tried worker by the
/// fingerprint of its address ([`Placement::id`]), and a controller by its
/// record. A tried worker that left the list, or whose record the holder
/// does not know, is stated by nothing: the controller holds no such row
/// either. Nothing is read for a first attempt.
fn tried_rows<G: Generation>(
    objects: &Objects<G>,
    list: LentList<'_>,
    tried: &[WorkerId],
) -> Vec<WorkerId> {
    if tried.is_empty() {
        return Vec::new();
    }
    let registry = objects.registry();
    let row = |worker: &Arc<dyn Worker>| {
        let object = registry.get_id_by_url(worker.url())?;
        Some(objects.standing(&object)?.row)
    };
    let tried = |worker: &&Arc<dyn Worker>| tried.contains(&worker_id(worker.as_ref()));
    list.workers.iter().filter(tried).filter_map(row).collect()
}

/// The first target of `pick` that `request` can be sent to, best first,
/// with the host's own object of its worker: the object `objects` holds
/// for the target's record, where it stands in `list`, is ready, and is
/// admitted by the route's own rule ([`sendable`]). The rule is asked of a
/// worker of the list that is ready, and of no other. A target whose
/// record the holder was not told, or whose object the list does not hold,
/// is passed over, and so is one that names a pair: the request is single.
fn holds<G: Generation>(
    objects: &Objects<G>,
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
    pick: &Pick,
) -> Option<(usize, Arc<dyn Worker>)> {
    let registry = objects.registry();
    pick.targets.iter().enumerate().find_map(|(index, target)| {
        if target.pair.is_some() {
            return None;
        }
        let object = registry.get(&objects.object(target.id)?)?;
        let listed = list.workers.iter().any(|held| Arc::ptr_eq(held, &object));
        (listed && sendable(request, object.as_ref())).then_some((index, object))
    })
}

impl<G: Generation> Asked<'_, G> {
    /// Places the request the controller was asked about: the second half
    /// of the call [`InProcess::place_asked`] began. `request` is the
    /// request stated again, over its lists as they stand now, and
    /// everything of the answer is read against it: a list that moved
    /// across the wait yields no worker outside it.
    ///
    /// The first target of the answer that holds is taken, best first: the
    /// host's own object of the target's record stands in the request's
    /// list, is ready, and is admitted by the route's own rule
    /// ([`PlaceRequest::admits`]), which is asked of such a worker and of no
    /// other. The placement holds the answer's lease, and its dispatch
    /// names the target taken: what its host says of the request
    /// ([`Placement::sent`], [`Placement::ended`], a side's own words) goes
    /// to the controller over the link, and each side's end is the
    /// controller's to hear. [`Placement::id`] is the host's own id of the
    /// worker, which a next attempt states as tried.
    /// [`Placement::profile`] is `controller`: no profile of the host's
    /// own document picked. [`Placement::routing_key`] is derived under
    /// the host's document in force at this call, and
    /// [`Placement::overlap`] states nothing.
    ///
    /// The host's engine decides the request itself ([`InProcess::place`]),
    /// under its own document over the same lists, in two cases and no
    /// other: the controller gave no answer, or none of the answer's
    /// targets holds. In the second the answer's lease is given up first,
    /// as a commit that failed. A placement the engine made so says
    /// nothing to the controller.
    ///
    /// A route's rule that panics passes its panic to the caller, and the
    /// answer's lease is given up at the unwinding, as abandoned.
    ///
    /// # Errors
    ///
    /// [`Unplaced`]: the controller's shed, under its reason, or its queue,
    /// which are the request's answer; or what [`InProcess::place`] answers
    /// where the host's engine decided.
    pub fn place<'a>(self, request: &PlaceRequest<'a>) -> Result<Placement<'a>, Unplaced> {
        let Self {
            engine,
            objects,
            answer,
        } = self;
        let Some(mut held) = answer else {
            return engine.place(request);
        };
        let taken = match (picked(held.decision()), &request.lists) {
            (Err(unplaced), _) => return Err(unplaced),
            (Ok(pick), &WorkerLists::Single(list)) => holds(objects, request, list, pick),
            // Stated again as another kind of request: no target is its.
            (Ok(_), _) => None,
        };
        let Some((index, worker)) = taken else {
            if held.owes() {
                held.released(ReleaseReason::CommitFailed, Instant::now());
            }
            return engine.place(request);
        };
        let Some(mut placement) = Placement::linked(held, index, worker) else {
            return engine.place(request);
        };
        let document = engine.in_force();
        let spec = &engine.under(&document).document.spec;
        let keys = Made::new(engine, request, &[]).keys(spec, |_, _| None);
        placement.routing_key = keys.session.and_then(|derived| derived.key.plain);
        Ok(placement)
    }
}
