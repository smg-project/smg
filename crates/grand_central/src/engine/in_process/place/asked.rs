//! One call for one request of a host that runs under a controller: the
//! controller is asked over the host's link
//! ([`InProcess::place_asked`]), and the request is placed on the host's
//! own worker object ([`Asked::place`]). Where the controller gives no
//! answer, the host's engine decides the request itself
//! ([`InProcess::place`]), or the host holds it on a ticket and asks
//! again.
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
//!   A pair's target holds where both its workers do, each in its own
//!   list, and where the host's own word of the pair lets it through
//!   ([`opens`]). An encode request's items go to the encoders the answer
//!   names beside its pair, each the host's own object in its encoder
//!   list ([`encoders_hold`]). The placement holds the answer's lease:
//!   what its host says of the request goes to the controller over the
//!   link.
//!
//! **One ask a call.** Where none of the answer's targets can be sent to,
//! the answer's lease is given up as a commit that failed and the host's
//! engine decides. A second ask would be a second wait, and no frame
//! states the route's rule: the rule is asked of the answer's targets, here.
//!
//! **What the host decides itself.** A request the controller gave no
//! answer for, whatever the cause, one whose answer is held past its
//! lease's dispatch deadline, and one none of whose targets holds. Two
//! requests with no answer wait on a ticket instead, where a later ask
//! can mend the cause: one that states a ticket its controller issued,
//! and a first ask of a band the host's own document holds. That ticket
//! of the host's own keeps the first ask while it is out. Its frame states
//! the longest wait of the request's band, which is the admission's but
//! for a band that an entry names, and the request's next
//! ask sends no frame:
//! it waits for the first frame's answer. Where no ask is out, the next
//! ask sends a new frame. A
//! controller's shed and its queue are the request's answer, but for an
//! encode request stated again beside a table of another length than its
//! list, which the host's own engine declines. A host reads the cause of
//! a missing answer ahead of the second half ([`Asked::unavailable`]), and
//! a refusal ahead of a wait of its own ([`Asked::refused`]). Why an
//! answer that picked was given up is said beside the second half's
//! answer ([`Asked::place_saying`]). The
//! placement its own engine makes tells the controller each side's end,
//! best effort: a completion under an id of the host's own, with no
//! dispatch ahead of it.
//!
//! **One placing path.** A host that holds an answer for one request and
//! none for the next places both by one call ([`InProcess::place_by`]): by
//! the answer as this second half places it, and by its own engine's call
//! where it holds none.
//!
//! **A request that names its profile.** Its host hands the name beside
//! the request ([`InProcess::place_asked_overriding`]). The frame states it
//! over a session that reads one, and the controller decides the frame
//! under the document its engine holds for the name. The frame states the
//! request's places on its host's ring by that document's word
//! ([`named_places`]). The answer keeps the
//! name for its second half: where the host's own engine decides the
//! request, it decides it by that name
//! ([`InProcess::place_overriding`]). A pair's placement keeps the name by
//! its number, and its decode call states the name again.

use std::{
    fmt,
    future::Future,
    iter,
    num::NonZeroU16,
    pin::Pin,
    ptr,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use smg_worker::{
    health::circuit_breaker::CircuitState,
    identity::basic::{BasicWorker, Worker},
    registry::Generation,
};

use super::{admitted, picked, sendable, target, GivenUp, Made, PlaceRequest, Ticket, Unplaced};
use crate::{
    engine::{
        decision::{Decision, Pick, Target, ADMISSION_LIMIT},
        decision_engine::{DecisionRefused, DecodeRefused, RequestMaker},
        framework::{EncodeItems, EncodePlaced},
        in_process::{
            document::InForce,
            encode::EncodeLists,
            lists::LentList,
            made::ready_by,
            pair::PairLists,
            tickets::{self, Again},
            InProcess, Loaded, WorkerLists,
        },
        records::worker_id,
        view::{fingerprint, WorkerId},
        Role,
    },
    service::{
        client::{reads_demands, reads_names, wire, DecisionUnavailable, Link},
        proto,
        protocol::{
            frame_ranges::{MAX_NAMED_PROFILE, MAX_REQUEST_ID},
            TAKES_TICKETS,
        },
    },
    store::{EncodeHandoff, GatewayId},
    tracking::{
        decision_guard::{DecodeAnswer, KeptAsk},
        lease::{LeaseId, ReleaseReason, Said, Side},
        DecisionGuard, Encoders, Placement,
    },
    worker_host::{HeldRows, Objects},
};

/// The number the next ask of a request that states no id goes under.
static MINTED: AtomicU64 = AtomicU64::new(0);

/// A controller's answer to one request, waited for and not yet placed
/// ([`InProcess::place_asked`]).
///
/// Its holder places the request by it between two awaits
/// ([`Self::place`]), which takes the value whole: an answer is neither
/// copied nor cloned. One dropped unplaced gives the answer's lease up, as
/// a guard dropped with a report owed does ([`DecisionGuard`]). A queue
/// bears no lease: one dropped unplaced gives the queue's ticket up by
/// name, where no request of the host waits on that ticket already.
///
/// The value stands in one of four states, and [`Self::place`] is the one
/// mapping of all four. Two readers say what a host may need of them
/// ahead of the placing:
///
/// - the call asks no controller of the request, by its own rule:
///   [`Self::unavailable`] answers `None`, and [`Self::refused`] `false`;
/// - the controller gave no answer: the cause, and `false`;
/// - the answer picks: `None`, and `false`;
/// - the answer is the controller's shed or its queue: `None`, and `true`.
#[must_use = "an answer is placed by `Asked::place`: one dropped gives its lease up"]
pub struct Asked<'k, G> {
    /// The host's engine: it decides the request where the answer places
    /// none.
    engine: &'static InProcess,
    /// The holder of the host's worker objects, by their records' ids.
    objects: &'k Objects<G>,
    /// The host's link: a request the host's engine decides tells its
    /// end over it ([`decided_itself`]).
    link: &'k Link,
    /// The controller's answer, held ([`Held`]). Else why there is none,
    /// where the controller was asked or was to be
    /// ([`Self::unavailable`]), and no cause for a request the call asks
    /// no controller of. The cause stands in the answer's place, and
    /// nothing is allocated for it. Beside it stands the end of a held
    /// band's first ask, where no answer came inside the host's wait and
    /// the ask is out still ([`KeptAsk`]): the second half hands it to the
    /// request's ticket of the host's own ([`InProcess::asked_own`]).
    /// Dropped unplaced, it lets the ask go. An answered request holds
    /// none.
    answer: Answered,
    /// The profile the request names, as its host handed it
    /// ([`InProcess::place_asked_overriding`]): empty for a request that
    /// names none, which allocates nothing. The second half decides by it
    /// where the host's own engine decides, and numbers it for a placement
    /// the answer made.
    named: Box<[u8]>,
    /// Whether the host's wait lets the call ask at all. Under a wait of
    /// zero nothing is asked, so a request that states a ticket has no
    /// ask to make again ([`asks_again`]).
    asks: bool,
    /// The ticket of the answer's queue, until the second half takes it
    /// ([`Unfiled`]): none for any other answer.
    unfiled: Option<Unfiled>,
}

/// How the first half asks ([`InProcess::place_asked_overriding`]).
#[expect(
    clippy::large_enum_variant,
    reason = "held by its call's future alone; a boxed frame would allocate at each ask"
)]
enum Ask<'k> {
    /// By its frame, with the instant the frame was made: every ask but
    /// a kept one's.
    Frame((proto::DecideRequest, usize), Instant),
    /// By a road of its own ([`Apart`]): a held band's first ask, which
    /// its request's ticket may keep ([`keeping`]), and the ask that
    /// waits on a kept one ([`waiting`]).
    Apart(Apart<'k>),
}

/// The road of a kept ask, apart from its call's future: boxed in the
/// first half, and polled by one call. The future of any other ask holds
/// none of its code, and nothing beside the ask it held before a ticket
/// kept one. Only a request of a held band allocates for it.
type Apart<'k> = Pin<Box<dyn Future<Output = Answered> + Send + 'k>>;

/// The ticket of a queue that an asker read and has not placed yet
/// ([`Asked::place`]). A queue bears no lease, so its ticket would keep
/// its place in the controller's order with no request on it. Dropped
/// before the second half took the queue, it gives the ticket up by name,
/// as abandoned, and the link lets the ticket go ([`Link::lets_go`]): a
/// turn that crosses the word takes no place among the turns it keeps. A
/// ticket that a request of the host waits on already is said no word of
/// ([`Link::waited_on`]): that request's own hold ends it.
struct Unfiled {
    link: Link,
    ticket: u64,
}

impl Unfiled {
    /// The ticket of `decision`, where it is a queue under a number a
    /// controller mints: never 0, and never under the bit of a host's own
    /// ids. The link is cloned for such an answer alone.
    fn of(link: &Link, decision: &Decision) -> Option<Self> {
        match decision {
            Decision::Queue(queue) if queue.ticket != 0 && queue.ticket & LeaseId::OWN == 0 => {
                Some(Self {
                    link: link.clone(),
                    ticket: queue.ticket,
                })
            }
            _ => None,
        }
    }

    /// The second half took the queue: the file says the ticket's word from
    /// here, as kept or as given up, so this guard says none at its drop.
    fn taken(&mut self) {
        self.ticket = 0;
    }
}

impl Drop for Unfiled {
    fn drop(&mut self) {
        if self.ticket != 0 && !self.link.waited_on(self.ticket) {
            self.link.lets_go(self.ticket);
            let gone = wire::ticket_released(self.ticket, ReleaseReason::Abandoned);
            self.link.queue_frame(gone);
        }
    }
}

/// A controller's answer as [`Asked`] holds it: the decision, and where
/// the answer puts an encode request's items, as the frame said it beside
/// the decision. That is read against the items of the request stated
/// again ([`encoders_hold`]).
type Held = (
    Box<DecisionGuard<&'static InProcess>>,
    Option<proto::EncodePlaced>,
);

/// What an ask answers its call ([`Asked`]): the controller's answer,
/// held, else why there is none, with the end of a kept ask beside it.
type Answered = Result<Held, (Option<DecisionUnavailable>, Option<Box<KeptAsk>>)>;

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
    ///   `objects` holds for the worker of that id in the request's list,
    ///   or in either of a pair's two;
    /// - the number the request names its worker by, under a document
    ///   whose binding names a target source. An encode request's frame
    ///   states its items, and no number.
    ///
    /// The future this call answers holds the frame and nothing of
    /// `request`: it is [`Send`] where the request is not. It sends the
    /// frame over `link` and waits for the answer, `wait` at most. One
    /// request waits longer: a request that states a ticket on this
    /// engine's file of its controller's tickets waits as long as that
    /// ticket has left, where `wait` is shorter and not zero, and its
    /// frame states that wait. An answer that comes behind an ask's wait
    /// is not taken, and a turn's pick would be lost with it. A pick
    /// that comes more than its lease's dispatch deadline behind its ask
    /// is not placed all the same ([`Asked::place`]).
    ///
    /// One ask is kept behind `wait`: the first ask of a request whose
    /// band the host's own document holds under `enforce`. With no
    /// answer its host places no such request, so its frame states the
    /// band's longest wait under its admission, where that is longer than
    /// `wait`. The call still waits `wait` at most. With no answer by
    /// then the ask stays out, and the request's ticket of the host's own
    /// keeps it ([`Asked::place`]). The request's next ask states that
    /// ticket: it sends no frame, and waits for the first frame's answer
    /// as long as the ticket has left, and no longer than the time the
    /// frame states. The two are one wait, but for a spec that changed
    /// the admission's wait in between. So an answer behind `wait` is
    /// placed, and its controller's limits charge the request once. A
    /// request that leaves lets the kept ask go, and the link gives a
    /// later answer back.
    ///
    /// A single request, a pair's and an encode request's are asked. A
    /// pair is asked at its prefill. Where its request asks its decode
    /// again ([`PlaceRequest::decode_again`]) under a document that picks
    /// the decode behind the prefill, its frame states the later decode
    /// over a session of protocol 2 or later: the controller issues the
    /// prefill's side alone, and the placement's decode stands chosen
    /// ([`Placement::decode_chosen`]). Its host asks that decode again
    /// behind the prefill's answer, in two halves
    /// ([`Placement::decode_asked`]), or sends it, and its send books it.
    /// Any other pair is asked for both its sides at once. An encode request is its
    /// pair's one ask, with its items; three lists with no item are asked
    /// as their pair. A request over no list is not asked, nor one that
    /// states items over other lists than an encode request's three, nor
    /// an encode request with items that names its worker, which the
    /// host's engine holds to that worker, or whose facts or classes are
    /// of another length than their list, which it declines: the future
    /// answers at once, and the host's engine answers them
    /// ([`Asked::place`]). Neither is a
    /// request while no session stands on the link, one whose `wait` is
    /// zero, or one whose hard demand the session's protocol does not
    /// state: nothing of such a request is sent.
    ///
    /// A request held to one runtime
    /// ([`Demands::runtime`](crate::engine::Demands::runtime)) is asked
    /// under the one number the controller reads the held workers' rows
    /// by, in every list it reads for the request: a single request's
    /// list, a pair's two, an encode request's encoders too where its
    /// items state a key, and the decode list at a pair's decode call.
    /// Where those lists state facts and no one number names the held
    /// workers of them all, the request is not asked. An answer is placed
    /// only on workers the host states the request's runtime of, on every
    /// side.
    ///
    /// While no session stands on the link, nothing of the request is made
    /// here either, and the future answers at once: a host whose
    /// controller is away makes each request once, in its own engine's
    /// call. So it is for a `wait` of zero, and for a hard demand the
    /// session's protocol does not state. A session that ends just behind
    /// that read costs one request one making more: its ask is answered as
    /// ended, and the host's engine makes it again. One that starts just
    /// behind it leaves that request to the host's engine. Neither changes
    /// how an answer is read.
    ///
    /// Why a request has no answer is kept in the value the future
    /// answers, as the link said it ([`Asked::unavailable`]): the ask's
    /// own cause, or the one that kept its frame from leaving. A request
    /// that states a ticket its controller issued keeps the ticket where
    /// it has no answer, and asks again ([`Asked::place`]). A request
    /// the call does not ask by its own rule states none, whatever the
    /// link's state. So an encode request with items whose frame cannot
    /// leave is read for one thing more, under a document that names a
    /// target source: the number it names its worker by.
    ///
    /// The route's own rule ([`PlaceRequest::admits`]), the request's ring
    /// and its prompt's entry in a lent tree cross in no frame. Neither
    /// does what a pair's host states beside its lists ([`PairLists`]):
    /// the places a side may take, the host's standing vetoes, its pair
    /// classes and its admission. Nor what an encode request's host states
    /// beside its encoders ([`EncodeLists`]): their places, the host's
    /// vetoes, and what its encode side reads of each.
    pub fn place_asked<'k, G: Generation>(
        &'static self,
        link: &'k Link,
        objects: &'k Objects<G>,
        request: &PlaceRequest<'_>,
        wait: Duration,
    ) -> impl Future<Output = Asked<'k, G>> + Send + use<'k, G> {
        self.place_asked_overriding(link, objects, request, &[], wait)
    }

    /// [`Self::place_asked`] for a request that names the profile to decide
    /// it: the asked road's form of [`Self::place_overriding`]. `profile`
    /// is that name, as the document writes a profile's. A host reads it
    /// where its client states it and hands it here. An empty name names
    /// none: [`Self::place_asked`] is this call with an empty name.
    ///
    /// A host that calls this says so on the catalog its documents are
    /// validated over
    /// ([`StageRegistry::naming_profiles`](crate::stages::StageRegistry::naming_profiles)).
    ///
    /// - The frame states the name (`DecideRequest.named_profile`) over a
    ///   session of protocol 3 or later. The controller decides the frame
    ///   under the document its engine holds for the name, where the
    ///   binding that takes the frame says `override: allowed`. Under any
    ///   other binding it ignores the name. A name that binding cannot
    ///   take is the request's decline under
    ///   [`PROFILE_OVERRIDE`](crate::engine::PROFILE_OVERRIDE), as in
    ///   process.
    /// - Over a session of an older protocol the frame states no name. A
    ///   controller of that protocol takes no document that says the
    ///   word, and decides each request by its binding's own profile.
    /// - A name longer than a frame carries, 256 bytes, is not asked: the
    ///   host's engine decides the request by the name.
    /// - The answer keeps the name ([`Asked`]). Where the host's own
    ///   engine decides the request ([`Asked::place`]), it decides it by
    ///   [`Self::place_overriding`] under that name.
    /// - A pair's placement the answer made keeps the name by its number
    ///   in the process, where a binding of the host's document in force
    ///   at the second half lets the request name it. The pair's decode
    ///   call ([`Placement::decode_asked`]) states the name again, as the
    ///   document in force at that call writes the name of that number.
    ///   The call states none where that document writes no such name, or
    ///   where the placement kept no number.
    ///
    /// The name is copied once, into the value the future answers. A
    /// request that names none copies and allocates nothing.
    pub fn place_asked_overriding<'k, G: Generation>(
        &'static self,
        link: &'k Link,
        objects: &'k Objects<G>,
        request: &PlaceRequest<'_>,
        profile: &[u8],
        wait: Duration,
    ) -> impl Future<Output = Asked<'k, G>> + Send + use<'k, G> {
        // The handle counts its lease's span from the instant the ask
        // leaves: read here, for a request that is asked and for no other.
        let names = Names::Stated(profile);
        // An ask that states its controller's ticket waits as long as the
        // ticket has left: an answer behind a shorter wait is not taken.
        // A wait of zero asks nothing, whatever the request states. A
        // kept ask goes by a road of its own, apart from this future.
        let mut apart = None;
        let waits = match request.ticket {
            Some(ticket) if !wait.is_zero() => {
                let left = self.asked_left(ticket.id);
                // A ticket of the host's own may keep its request's first
                // ask: the ask then waits on that end, to the wait the
                // ticket held it to at its mint, and makes no frame.
                let kept = self.asked_first(ticket.id);
                apart = kept.map(|kept| Ok(waiting(link, kept)));
                left.map_or(wait, |left| left.max(wait))
            }
            // The first ask of a band the host's own document holds is
            // kept behind the host's wait, where its admission holds a
            // request for longer. A host whose document holds no band so
            // reads one word.
            None if !wait.is_zero() && self.holds_own() => {
                apart = keeping(self, link, objects, request, wait, names);
                wait
            }
            _ => wait,
        };
        let ask = match apart {
            Some(apart) => apart.map(Ask::Apart),
            None => {
                let ask = frame(self, link, objects, request, waits, None, names);
                ask.map(|frame| Ask::Frame(frame, Instant::now()))
            }
        };
        let named = Box::<[u8]>::from(profile);
        // Whether the host's wait lets the call ask at all, read here: the
        // future keeps the one wait it asks with, and this word.
        let asks = !wait.is_zero();
        async move {
            let answer = match ask {
                Ok(Ask::Frame(frame, now)) => {
                    // Where an encode request's items go is kept as told:
                    // it is read against the items stated again.
                    let mut beside = None;
                    let held = DecisionGuard::answered(link, frame, now, waits, |told, _| {
                        beside = told.cloned();
                        Ok(())
                    });
                    // Why there is no answer changes the placing of a
                    // request that states a ticket, and of no other: the
                    // host's engine decides any other. The cause is kept
                    // as the link said it, for its holder too.
                    match held.await {
                        Ok(held) => Ok((Box::new(held), beside)),
                        Err(cause) => Err((Some(cause), None)),
                    }
                }
                // A kept ask's road stands apart: one call from here.
                Ok(Ask::Apart(apart)) => apart.await,
                Err(unasked) => Err((unasked, None)),
            };
            // A queue's ticket is read off the answer where it lies, in
            // its box and behind the wait: the answer moves once, as an
            // answer with no ticket to read does, and the future keeps
            // nothing for the ticket across its wait.
            let unfiled = match &answer {
                Ok((held, _)) => Unfiled::of(link, held.decision()),
                Err(_) => None,
            };
            Asked {
                engine: self,
                objects,
                link,
                answer,
                named,
                asks,
                unfiled,
            }
        }
    }

    /// An id of the engine's own for a word under no lease it issued: one
    /// step of its count, as a pair's lease takes its id. It carries the
    /// bit of a gateway's own ids ([`LeaseId::OWN`]), is never 0, and names
    /// no lease a controller holds.
    pub(crate) fn own_id(&self) -> LeaseId {
        LeaseId(self.leases.0.fetch_add(1, Ordering::Relaxed) + 1)
    }
}

/// The road of a held band's first ask, apart from its call's future
/// ([`Ask::Apart`]). `None` for a request this host's own document does
/// not hold so, and where the band's admission holds a request of the
/// band no longer than `wait`: such a request asks by its frame, as every
/// other.
///
/// The frame is made as any first ask's, and states the band's longest
/// wait under its admission. A frame that cannot leave is the call's own
/// refusal, as on the other road. The road waits `wait` for the answer.
/// With none by then it answers the cause, and beside it the ask's end,
/// kept ([`KeptAsk`]).
#[cold]
#[inline(never)]
fn keeping<'k, G: Generation>(
    engine: &'static InProcess,
    link: &'k Link,
    objects: &Objects<G>,
    request: &PlaceRequest<'_>,
    wait: Duration,
    names: Names<'_>,
) -> Option<Result<Apart<'k>, Option<DecisionUnavailable>>> {
    let keep = engine.asked_first_wait(request);
    let keep = keep.filter(|keep| *keep > wait)?;
    let asked = frame(engine, link, objects, request, keep, None, names);
    Some(asked.map(|frame| -> Apart<'k> {
        let now = Instant::now();
        Box::pin(async move {
            let (mut beside, mut kept) = (None, None);
            let read = |told: Option<&proto::EncodePlaced>, _: &Decision| {
                beside = told.cloned();
                Ok(())
            };
            let waits = (wait, keep);
            let held = DecisionGuard::answered_keeping(link, frame, now, waits, read, &mut kept);
            match held.await {
                Ok(held) => Ok((Box::new(held), beside)),
                Err(cause) => Err((Some(cause), kept)),
            }
        })
    }))
}

/// The road of an ask that waits on `kept`, its request's first ask,
/// apart from its call's future ([`Ask::Apart`]). It makes no frame: the
/// answer of the first one is waited for to the end of the wait its
/// ticket held it to at its mint, and read as that frame's.
#[cold]
#[inline(never)]
fn waiting(link: &Link, kept: Box<KeptAsk>) -> Apart<'_> {
    Box::pin(async move {
        let mut beside = None;
        let read = |told: Option<&proto::EncodePlaced>, _: &Decision| {
            beside = told.cloned();
            Ok(())
        };
        match DecisionGuard::answered_kept(link, *kept, read).await {
            Ok(held) => Ok((Box::new(held), beside)),
            Err(cause) => Err((Some(cause), None)),
        }
    })
}

/// The host's own engine's answer for `request`, which names the profile
/// `named`: [`InProcess::place`] for a request that names none, behind one
/// test, and [`InProcess::place_overriding`] under the name.
#[inline(always)]
fn own<'a>(
    engine: &'static InProcess,
    request: &PlaceRequest<'a>,
    named: &[u8],
) -> Result<Placement<'a>, Unplaced> {
    if named.is_empty() {
        engine.place(request)
    } else {
        engine.place_overriding(request, named)
    }
}

/// The pause before a request that keeps its ticket asks again, where its
/// ask had no answer and no time was named ([`asks_again`]). It is long
/// against an answer's budget: the wait a host gives an ask is no pace,
/// and a controller that decides nothing for a time is asked once in
/// this pause by each request it holds. It is short against a turn's
/// deadline: a turn whose ask met such a refusal is asked for four times
/// more before its controller ends it. A ticket that waits for its link's
/// room asks at this pause's end at the latest ([`Again::Room`]).
const ASK_PAUSE: Duration = Duration::from_secs(1);

/// When a request that keeps its ticket asks again, where its ask had no
/// answer for `cause`. `asks` says whether its host's wait lets it ask.
/// `None` for a cause no later ask mends: a frame that cannot leave, a
/// request the call asks of no controller, and a wait of zero, under
/// which nothing is sent, whether a session stands or none.
/// [`Again::Session`] where no session stood for a host whose wait lets
/// it ask: the next session's start is the word. [`Again::Room`] where
/// the stream held no credit and nothing was sent: the link's room is the
/// word, and [`ASK_PAUSE`] the latest time. Else the pause behind which
/// the host asks: a refusal's retry time where it names one, and
/// [`ASK_PAUSE`] where it names none or where an ask under the id is out
/// still. An answer that is late came behind all the wait the ticket had
/// left ([`InProcess::place_asked`]): that ticket's wait ends it,
/// whatever the pause.
fn asks_again(cause: Option<&DecisionUnavailable>, asks: bool) -> Option<Again> {
    match cause? {
        // The link names no session ahead of the wait's own test: a host
        // whose wait is zero asks at no later session either.
        DecisionUnavailable::Ended => asks.then_some(Again::Session),
        DecisionUnavailable::Busy(busy) if busy.retry_after_micros > 0 => {
            let named = Duration::from_micros(busy.retry_after_micros.into());
            Some(Again::Pause(named))
        }
        DecisionUnavailable::NoCredit => asks.then_some(Again::Room(ASK_PAUSE)),
        DecisionUnavailable::Busy(_)
        | DecisionUnavailable::Late
        | DecisionUnavailable::InFlight => asks.then_some(Again::Pause(ASK_PAUSE)),
        DecisionUnavailable::Unsent(_) => None,
    }
}

/// The profile a frame's request names, as the frame's maker is handed it
/// ([`frame`]).
#[derive(Clone, Copy)]
enum Names<'n> {
    /// The name's own text, as a first ask's host hands it: empty for a
    /// request that names none.
    Stated(&'n [u8]),
    /// The number a pair's placement kept the name by, where it kept one:
    /// a decode call's. Its frame states the name the document in force
    /// writes under that number.
    Kept(Option<NonZeroU16>),
}

/// What the host's own engine answers a request its controller was to
/// place: the asked call's falls to that engine ([`Asked::place`]). The
/// placement tells the controller each side's end over `link`, as a
/// completion that names the controller's row of the worker that served
/// ([`Placement::tells`]): a controller places no such request and holds no
/// lease of it, and a worker's health is read of every request it serves.
/// The tell is best effort. A request placed while no session stands tells
/// nothing, whatever stands at its end. One whose ask found no session is
/// not handed here ([`Asked::place`]): a host whose controller is away
/// reads its link once a request, at the ask, as it did. A request the
/// call asks of no controller by its own rule is handed here whatever its
/// link, which is read here: a second time for an encode request with
/// items that names its worker, whose frame's making read it first. A
/// placement neither of whose workers stands for a row pays the rows'
/// read: no id is drawn for it and nothing is made. The engine's answer
/// is made where it is returned: a placement is moved nowhere for its
/// tell. It stands out of line: an answered request and one with no
/// session hold none of it. A request that names its profile is decided by
/// `named`, that name ([`own`]).
#[inline(never)]
fn decided_itself<'a, G: Generation>(
    engine: &'static InProcess,
    link: &Link,
    objects: &Objects<G>,
    request: &PlaceRequest<'a>,
    named: &[u8],
) -> Result<Placement<'a>, Unplaced> {
    let mut answer = own(engine, request, named);
    let Ok(placement) = &mut answer else {
        return answer;
    };
    if link.stands() {
        // The row this very object stands for, by one read of the holder:
        // none where the holder keeps no row for it, or has laid another
        // object in its place. An end is told of the object that served. A
        // key's next life stands under the same address with a row of its
        // own, and a list lent before it may still hold the old life's
        // object: an end told under the address's row would count on a
        // worker that never served the request.
        let row = |worker: &Arc<dyn Worker>| objects.row_standing(worker);
        let rows = [
            row(&placement.worker),
            placement.decode.as_ref().and_then(row),
        ];
        if rows != [None, None] {
            placement.tells(link, engine, rows);
        }
    }
    answer
}

/// What the host's own engine answers a request whose stated ticket
/// followed one the host minted itself ([`InProcess::asked_decided`]):
/// [`decided_itself`] where `tells`, else that engine's call alone
/// ([`own`]), for an ask that found no session. The request states
/// `minted` in the place of its ticket, a number of that mint. The engine
/// judges and books the request as it stands, and counts no second answer
/// of it: the mint counted it `held`. Out of line and cold: no other
/// request holds any of it.
#[cold]
#[inline(never)]
fn decided_counted<'a, G: Generation>(
    engine: &'static InProcess,
    link: &Link,
    objects: &Objects<G>,
    request: &PlaceRequest<'a>,
    named: &[u8],
    minted: Ticket,
    tells: bool,
) -> Result<Placement<'a>, Unplaced> {
    let request = PlaceRequest {
        ticket: Some(minted),
        ..*request
    };
    if tells {
        decided_itself(engine, link, objects, &request, named)
    } else {
        own(engine, &request, named)
    }
}

/// What the host's own engine answers a request whose controller's answer
/// is given up ([`decided_itself`]). `counted` is the ticket that the
/// request states to that engine where its own followed one the host
/// minted itself ([`decided_counted`]).
///
/// `picks` says that the answer given up is a pick: one held past its
/// lease's dispatch deadline, or one none of whose targets the host
/// holds. Its controller judged that request, passed it and charged it.
/// So the engine takes it as an ask made again that states no ticket
/// ([`PlaceRequest::asked_again`]): it charges no limit a second time,
/// judges and counts the request against no admission, and holds it
/// nowhere. It keeps no word of a charge for the request either
/// ([`PlaceRequest::passed`]): no limit of tokens takes anything of it at
/// its end. A ticket the request stated ended with the answer
/// ([`InProcess::asked_decided`]), and the engine is handed none.
///
/// One ticket did not end there: a ticket of the engine's own file, which
/// its request states at its turn ([`tickets::engines`]). No word of the
/// file of a controller's tickets names it, and the engine's hold takes it
/// at that turn. Such a request is asked of the engine as it stands,
/// behind a pick too: that engine charged and judged it when it issued the
/// ticket.
///
/// No controller passed a shed or a queue that is given up: the engine is
/// asked of such a request as it stands.
#[inline(always)]
fn decided_behind<'a, G: Generation>(
    engine: &'static InProcess,
    link: &Link,
    objects: &Objects<G>,
    request: &PlaceRequest<'a>,
    named: &[u8],
    counted: Option<Ticket>,
    picks: bool,
) -> Result<Placement<'a>, Unplaced> {
    let engines = |stated: Ticket| tickets::engines(stated.id);
    if picks && !request.ticket.is_some_and(engines) {
        let judged = PlaceRequest {
            ticket: None,
            asked_again: true,
            passed: true,
            ..*request
        };
        return decided_itself(engine, link, objects, &judged, named);
    }
    match counted {
        Some(minted) => decided_counted(engine, link, objects, request, named, minted, true),
        None => decided_itself(engine, link, objects, request, named),
    }
}

/// The frame `request` is asked by over `link`, with the block hashes left
/// out of it ([`wire::request`]). A request that is not asked has none
/// ([`InProcess::place_asked`]): the error is why, where a controller was
/// to be asked ([`Asked::unavailable`]), and no cause where the call asks
/// no controller of such a request. The request is made once, under the
/// document in force, with every block its document reads hashed here: a
/// controller reads no tree its asker lends.
///
/// The frame states the profile the request names, as `profile` says it
/// (`DecideRequest.named_profile`), over a session that reads one
/// ([`reads_names`]). A request whose name is longer than a frame carries
/// is not asked, by the call's own rule: its host's engine decides it by
/// that name.
///
/// The frame states the size of the request's body as the request does
/// ([`PlaceRequest::body_tokens`]), over a session of any protocol: a
/// limit of tokens charges it where the controller counts the request.
///
/// In line at each caller: the call that asks takes the frame where it is
/// made, beside the kept road's own.
#[inline(always)]
fn frame<G: Generation>(
    engine: &'static InProcess,
    link: &Link,
    objects: &Objects<G>,
    request: &PlaceRequest<'_>,
    wait: Duration,
    decode_of: Option<LeaseId>,
    profile: Names<'_>,
) -> Result<(proto::DecideRequest, usize), Option<DecisionUnavailable>> {
    let lists = match &request.lists {
        WorkerLists::Single(list) => [Some(*list), None, None],
        WorkerLists::Pair(pair) => [Some(pair.prefill), Some(pair.decode), None],
        WorkerLists::Encode(three) => {
            let pair = three.pair;
            [Some(pair.prefill), Some(pair.decode), Some(three.encoders)]
        }
        WorkerLists::None => return Err(None),
    };
    // Items over other lists than an encode request's three are the
    // engine's own call's to decline, and so are items beside a table of
    // another length than its list. A decode call is a pair's: it states
    // no item, whatever its request. Its word is older than protocol 2, and
    // a controller older than that version may predate it: the call is asked
    // over a session of protocol 2 or a later one. The link holds that for the
    // session that takes the frame, under its lock (`Link::ask`): the read
    // here spares the making of a frame that would not leave.
    let declined = match (decode_of, &request.lists) {
        (Some(_), _) => lists[1].is_none() || !reads_demands(link.welcome().protocol),
        (None, WorkerLists::Encode(three)) => !columns_fit(three, request.encode.as_ref()),
        (None, _) => request.encode.is_some(),
    };
    // A name past the field's range crosses in no frame.
    let long = matches!(profile, Names::Stated(name) if name.len() > MAX_NAMED_PROFILE);
    // The call's own rule states no cause, whatever the link's state.
    if declined || long {
        return Err(None);
    }
    // A wait past the field's range is the longest the field states.
    let budget_micros = u32::try_from(wait.as_micros()).unwrap_or(u32::MAX);
    // Ahead of the making: a request that is not asked is made once, in
    // its own engine's call. What the link and the handle refuse of a
    // request is known of the session, of the wait and of the request's
    // demands, before anything is made.
    let refused = if link.stands() {
        let demands = request.demands;
        DecisionGuard::<&'static InProcess>::sendable_stating(link, budget_micros, demands).err()
    } else {
        Some(DecisionUnavailable::Ended)
    };
    // Whether a binding names a target source was decided when the
    // document was applied: under one that names none, no header is read.
    // The number is read off the binding that takes the request, as the
    // host's own call reads it, and that binding's place is answered
    // beside it where the request found it. A fault of that lookup states
    // no cause: the call asks nobody, and the host's own engine answers the
    // request.
    let names = |own: Loaded<'static, '_>| {
        if !own.document.spec.names_target() {
            return Ok(None);
        }
        target::number(own, request).map_err(|_| None::<DecisionUnavailable>)
    };
    // No frame of an encode request states the number: the host's engine
    // holds the pair of one that names its worker to that worker.
    let items = request.encode.filter(|_| decode_of.is_none());
    if let Some(cause) = refused {
        // The call's own rule states no cause here either, and this one is
        // told under the document alone: a request with items is read for
        // the number it names its worker by, and no other for anything.
        let by_rule = items.is_some() && {
            let document = engine.in_force();
            names(engine.under(&document))?.is_some()
        };
        return Err((!by_rule).then_some(cause));
    }
    // A request held to one runtime is asked by the number its controller
    // reads the held workers' rows by: one number for every list the
    // controller reads for the call. Those are a single request's list, a
    // pair's two, an encode request's three where its items state a key,
    // and the decode list alone at a decode call. Where it reads them by
    // no one number the call asks nobody: a controller would hold the
    // request to some of those workers, or to none.
    let read_by = match request.demands.runtime {
        0 => HeldRows::AsStated,
        held => {
            // A controller reads no encoder for items that state no key.
            let keyed = items.is_some_and(|items| !items.keys.is_empty());
            let read = match (decode_of, keyed) {
                (Some(_), _) => [None, lists[1], None],
                (None, true) => lists,
                (None, false) => [lists[0], lists[1], None],
            };
            read_by_all(objects, read.into_iter().flatten(), held)
        }
    };
    if read_by == HeldRows::NoNumber {
        return Err(None);
    }
    let digest: [u8; 8];
    let document = engine.in_force();
    let own = engine.under(&document);
    let spec = &own.document.spec;
    let named = names(own)?;
    if named.is_some() && items.is_some() {
        return Err(None);
    }
    let rows = tried_rows(objects, lists.into_iter().flatten(), request.tried);
    let made = Made {
        budget_micros,
        ..Made::new(engine, request, &[])
    };
    // A second maker of the request, made for a request that names its
    // profile alone: the places of another document's word are its own.
    let again;
    let mut stated = made.make(spec);
    stated.facts.tried = &rows;
    // A decode call states the name its pair's placement kept, as the
    // document in force writes the name of that number: a lease keeps none.
    let name = match profile {
        Names::Stated(name) => name,
        Names::Kept(number) => {
            let kept = number.and_then(|number| document.name_of(number));
            kept.map_or(&[][..], str::as_bytes)
        }
    };
    // The link holds the same for the session that takes the frame, under
    // its lock: the read here spares the copy of a name that would not
    // leave. A request whose name does not cross is decided as one that
    // names none, and is stated its places as such a request is.
    //
    // The link reads the name alone again. A session that falls back to a
    // protocol older than names between this read and the send has the
    // name taken out of its frame, and the list stays as the named
    // document's word cut it: its controller reads that one frame's list
    // by its own word.
    let names_profile = !name.is_empty() && reads_names(link.welcome().protocol);
    // A frame states the one list of places that the word of the document
    // deciding the request reads: its routing value's own place, or its
    // heads' places, the deepest head's first. A controller walks its lay
    // of the ring from them. A pair whose sides read the ring by two words
    // is stated two lists, and those cross in no frame: a controller
    // places such a pair by its own ring. One lookup of the binding
    // answers both words. It is asked by the request, as its making asked
    // it: under a document of two rules for one model the request's own
    // binding answers, and the controller asks its frame the same.
    //
    // A request that names a profile is decided under that profile's
    // document, whose word may be another than this document's: its list
    // is that document's ([`named_places`]).
    let places = &mut stated.facts.ring_positions;
    if names_profile {
        again = Made::new(engine, request, &[]);
        *places = named_places(engine, &document, request, name, &again, places);
    } else if !places.is_empty() {
        let engine = spec.engine();
        let (model, phase) = (request.model, request.phase());
        let profiles = engine.ring_profiles_of(model, phase, || made.matched(spec));
        if !engine.key_place_of(profiles) && engine.head_rule_of(profiles).is_none() {
            *places = &[];
        }
    }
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
    let (mut asked, left_out) = match items {
        // Left above where the request names its worker: no number is stated.
        Some(items) => wire::encode_request(&stated, items, None),
        None => wire::request(&stated, named.map(|(number, _)| number)),
    };
    if let (HeldRows::Number(number), Some(demands)) = (read_by, asked.demands.as_mut()) {
        demands.runtime = number;
    }
    match decode_of {
        // A decode call names its lease, and states no later decode.
        Some(lease) => asked.decode_of = Some(lease.0),
        // A pair asks its decode later where the link's frames state the
        // word: the rule is the link's, and a handle's own ask goes by it.
        // A pair whose number the request's own binding answered, under a
        // document that matches by a fact of the request, states no later
        // decode where that binding's decode side reads the number: its
        // controller issues the pair whole, as the host's own call books a
        // decode its request names with its prefill. No decode call leaves
        // for it, so the worker it names stands whatever binding a later
        // request of the pair finds. The side is asked of the document
        // that decides the frame: the one held for the name it states
        // ([`decode_named`]).
        None => {
            let found = named.and_then(|(_, found)| found);
            let crossing = names_profile.then_some(name);
            let whole = found.is_some_and(|at| decode_named(&document, at, crossing));
            let later = !whole && stated.constraints.decode_later;
            asked.decode_later = link.states_later(later);
            asked.ticket = request
                .ticket
                .and_then(|ticket| stated_ticket(link, ticket));
            // The host's word that it keeps a request on a ticket: its
            // controller issues one to an ask that says so alone.
            asked.holds_requests = spec.engine().host_holds();
        }
    }
    if names_profile {
        asked.named_profile = name.to_vec();
    }
    // Zero states none, and writes no byte.
    asked.body_tokens = request.body_tokens;
    Ok((asked, left_out))
}

/// Whether the decode side of the binding at `at` reads the number its
/// request names, under the document that decides the request at its
/// controller: what says that a pair names its decode. `document` is the
/// one in force, and `name` the profile the frame states, where it states
/// one.
///
/// A controller decides a frame that states a name under the document it
/// holds for that name. So the side is asked of the one `document` holds
/// for the name ([`InForce::named`]), by the lookup the host's own call
/// finds its deciding document by. `document` itself answers for a frame
/// that states no name, for the name of the binding's own profile and
/// under a locked binding. A name the binding cannot take names no decode
/// here: its controller declines that frame, and the frame keeps what its
/// caller says of a later decode.
///
/// Out of line and cold: only a pair whose number its own binding answered
/// comes here, under a document that matches by a fact of the request.
#[cold]
#[inline(never)]
fn decode_named(document: &InForce, at: u32, name: Option<&[u8]>) -> bool {
    let deciding = match name.map(|name| document.named(at, name)) {
        None | Some(Ok(None | Some((None, _)))) => document,
        Some(Ok(Some((Some(held), _)))) => held,
        Some(Err(_)) => return false,
    };
    deciding.spec.engine().names_worker_at(at)[1]
}

/// The places that the frame of a request naming the profile `name`
/// states: the one list that the word of the document deciding it reads.
/// `made` are the places its making under `document`, the one in force,
/// stated, and `again` is a second maker of the request, for the places of
/// another document's word. A request that is lent no ring states none.
///
/// Where the word of `document` for the request is a routing value's own
/// place, the frame states `made` as it did: that place alone. A
/// controller reads such a frame by the value's word, whichever build it
/// is of. The word is asked by the request, as its making asked it
/// ([`Engine::ring_profiles_of`](crate::engine::Engine::ring_profiles_of)):
/// under a document of two rules for one model the request's own binding
/// answers, and the controller asks its frame the same.
///
/// Under any other word the frame states the list of the document that
/// decides the request ([`InProcess::named_under`]). That is the one held
/// for the name, where the request's binding takes it: the value's own
/// place or the heads' places by that document's word, made by `again`.
/// It is `document` itself for a name that counts for nothing and for the
/// name of the binding's own profile: the heads' places in `made`, as a
/// request that names no profile is stated them. A name the binding
/// cannot take states no place: its controller declines the frame.
///
/// Out of line and cold: a request that names no profile runs none of it.
#[cold]
#[inline(never)]
fn named_places<'m>(
    engine: &'static InProcess,
    document: &'m InForce,
    request: &PlaceRequest<'_>,
    name: &[u8],
    again: &'m Made<'_, '_>,
    made: &'m [u64],
) -> &'m [u64] {
    // A request that is lent no ring has no place under any document's
    // word: neither document is asked. `again` is made of the request,
    // and states another document's places by the ring it is lent.
    let Some(ring) = again.request.ring else {
        return &[];
    };
    let base = document.spec.engine();
    let (model, phase) = (request.model, request.phase());
    let profiles = base.ring_profiles_of(model, phase, || again.matched(&document.spec));
    if base.key_place_of(profiles) {
        return made;
    }
    // No frame carries an estimate: the count beside the name is none here.
    match engine
        .named_under(document, request, name)
        .map(|(named, _)| named)
    {
        Ok(None | Some((None, _))) if base.head_rule_of(profiles).is_some() => made,
        Ok(Some((Some(deciding), _))) => {
            // A pair whose sides read the ring by two words has no one
            // list, as under the document in force.
            let (_, _, places, apart) = again.stated(&deciding.spec, ring);
            if apart.is_some() {
                &[]
            } else {
                places
            }
        }
        _ => &[],
    }
}

/// What a host's controller reads the workers a request is held to by
/// over every list of `lists`, each by its own read
/// ([`Objects::read_by`]): the one number all of them answer, or that
/// none of them states a fact. One field of a frame carries the demand for
/// every list. So lists that answer two numbers are read by none, and
/// neither is a list that answers none, or one that states facts beside
/// one that states nothing.
fn read_by_all<'l, G: Generation>(
    objects: &Objects<G>,
    lists: impl Iterator<Item = LentList<'l>>,
    held: u32,
) -> HeldRows {
    let mut all = None;
    for list in lists {
        let read = objects.read_by(list, held);
        if read == HeldRows::NoNumber || all.is_some_and(|all| all != read) {
            return HeldRows::NoNumber;
        }
        all = Some(read);
    }
    all.unwrap_or(HeldRows::AsStated)
}

/// The number a frame states for `ticket`, which its request hands back:
/// a ticket a controller issued, over a session whose welcome chose a
/// protocol that takes tickets. A ticket of the host's own engine crosses
/// no wire. A controller of an older protocol reads no such field, and
/// issued no ticket.
fn stated_ticket(link: &Link, ticket: Ticket) -> Option<u64> {
    let asked = ticket.id != 0 && ticket.id & LeaseId::OWN == 0;
    (asked && link.welcome().protocol >= TAKES_TICKETS).then_some(ticket.id)
}

/// The workers of `lists` among `tried`, each by the id of its record as
/// `objects` holds it, once: a single request's one list, a pair's two,
/// or an encode request's three.
/// A request's host names a tried worker by the fingerprint of its address
/// ([`Placement::id`], [`Placement::decode_id`]), and a controller by its
/// record. A tried worker that left the lists, or whose record the holder
/// does not know, is stated by nothing: the controller holds no such row
/// either. Nothing is read for a first attempt.
///
/// In line at each caller, as the frame's maker is: a first attempt pays
/// the test of its empty list, and no call.
#[inline(always)]
fn tried_rows<'l, G: Generation>(
    objects: &Objects<G>,
    lists: impl Iterator<Item = LentList<'l>>,
    tried: &[WorkerId],
) -> Vec<WorkerId> {
    let mut rows = Vec::new();
    if tried.is_empty() {
        return rows;
    }
    let registry = objects.registry();
    let row_of = |worker: &Arc<dyn Worker>| {
        let object = registry.get_id_by_url(worker.url())?;
        Some(objects.standing(&object)?.row)
    };
    let was_tried = |worker: &&Arc<dyn Worker>| tried.contains(&worker_id(worker.as_ref()));
    for list in lists {
        for row in list.workers.iter().filter(was_tried).filter_map(row_of) {
            if !rows.contains(&row) {
                rows.push(row);
            }
        }
    }
    rows
}

/// A target taken: its place in the pick, the host's own object of its
/// worker, and of a pair's decode.
type Taken = (usize, Arc<dyn Worker>, Option<Arc<dyn Worker>>);

/// Whether `request` can be sent to `worker`, the host's own object of the
/// record `row` that an answer names: the worker is ready and the route's
/// own rule admits it, as [`sendable`] reads it, on one read of its state.
/// The rule is asked of a worker that is ready, and of no other. A worker
/// its own circuit breaker refuses can have the host's veto said of it
/// ([`stands_ready`]): `found` is where the answer's target was found.
fn sends<G: Generation>(
    found: Found<'_, G>,
    request: &PlaceRequest<'_>,
    row: WorkerId,
    worker: &dyn Worker,
) -> bool {
    stands_ready(found, row, worker) && admitted(request, worker)
}

/// Where an answer's target was found: the holder of the host's worker
/// objects, the link the answer came over, and the list of the request
/// that the target's worker stands in. What the saying of the host's veto
/// reads ([`says_refused`]): three words that its caller holds already,
/// so a target that holds reads nothing for it.
struct Found<'a, G> {
    objects: &'a Objects<G>,
    link: &'a Link,
    list: &'a Arc<[Arc<dyn Worker>]>,
}

impl<G> Clone for Found<'_, G> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<G> Copy for Found<'_, G> {}

/// Whether `worker` is ready, on one read of its state: the host's own
/// object of the record `row` that an answer names. A worker that is
/// ready by its status and refused by its own circuit breaker is what a
/// host alone knows of it at the instant of a send. Where the host turned
/// the saying on ([`Link::say_breaker_vetoes`]), its veto of that worker
/// is said over the link where another worker stands ([`says_refused`]).
/// The test stands in the arm that passes the target over: a target that
/// holds pays nothing for it. A worker refused for its status says
/// nothing.
fn stands_ready<G: Generation>(found: Found<'_, G>, row: WorkerId, worker: &dyn Worker) -> bool {
    let state = worker.routing_state();
    let ready = ready_by(state);
    if !ready && state.healthy && found.link.says_breaker_vetoes() {
        says_refused(found, row, worker);
    }
    ready
}

/// Says the host's veto of the breaker's kind on the record `row` over the
/// link, for what is left of the open window of `worker`'s breaker
/// ([`open_window_left`]). The controller then answers the host that
/// worker no more until the veto ends: by its length, with its session,
/// or sooner by the lift of the host's follower
/// ([`Link::say_breaker_vetoes`]). One frame says it a window in one
/// session ([`Link::veto_window`]). A worker that states no window says
/// nothing.
///
/// The veto is said only where another worker stands ([`stands_beside`]).
/// A controller sheds a request all of whose workers its host vetoed, and
/// the shed is the request's answer. So a worker the veto would leave
/// alone says nothing: the controller answers it on, each such target is
/// passed over, and the answer's next target or the host's engine takes
/// the request, as with no veto. The link is handed the workers found,
/// and tests them again under the lock that writes the veto
/// ([`Link::veto_window`]): two sayings at one instant cannot each lean
/// on the other's worker.
///
/// One session is read once ([`Link::standing_session`]). Its welcome
/// names the gateway the other workers are counted for, and the link says
/// the veto only while that session stands. So an answer placed while the
/// link is dialed again says nothing: not under the welcome of a session
/// that was let go, and not into the queue of one whose welcome has not
/// come. With no session standing nothing is counted.
///
/// Cold and out of line: only a target passed over comes here.
#[cold]
#[inline(never)]
fn says_refused<G: Generation>(found: Found<'_, G>, row: WorkerId, worker: &dyn Worker) {
    let Some(left) = open_window_left(worker) else {
        return;
    };
    let Some((session, gateway)) = found.link.standing_session() else {
        return;
    };
    if let Some(beside) = stands_beside(found, row, worker, gateway) {
        found.link.veto_window(row, left, &beside, session);
    }
}

/// The workers the host's veto of `worker` would leave it, by their
/// records: one of every list the worker stands in. `None` where one of
/// those lists holds no other worker that stands. One list is the one
/// its target was found in: the request's own, for the worker's place. A
/// worker that names more than one model stands in more: each such
/// model's workers of its role, as the holder's registry lists them, are
/// read too. The models are the ones its object serves now and the ones
/// its registration listed.
///
/// Another worker stands where the controller can still answer it to this
/// host. That is the family of what makes a gateway's view of a list its
/// own: the worker's status is ready, the holder knows its row, this host
/// dials it, it states every wire `worker` states, and the link holds no
/// veto of any kind on its record ([`Link::vetoed`]). Who dials a worker
/// and the wires it states are read by the controller's own rule of a
/// gateway's view of a worker, asked of what the two rows state
/// ([`Reach::stands_in_for`](crate::worker_host::reach::Reach::stands_in_for)).
/// This host is `gateway`: the gateway that the welcome of the link's
/// standing session names, as the caller read it beside that session
/// ([`Link::standing_session`]). Where that welcome echoes no subject the
/// host is no gateway the rule can name: no row that names a gateway
/// stands, and a worker every gateway reaches still does.
/// Every list is read by this one test. Where the holder no longer knows
/// `row`, no worker stands. The lists are read as they stand at this
/// call, and no worker's breaker is moved by the read.
///
/// A request's own words are none of that family: a subset hint, the
/// labels of its binding, a demand. Each holds one request, and this
/// engine and the controller's read it of the request itself, over the
/// list left to it. So a request that no worker beside `worker` can take
/// is shed by either while the breaker refuses `worker`, veto or none.
/// The veto ends by its length, with its session, or by the lift of the
/// host's follower: where the breaker lets a trial through sooner, such
/// a request is shed until that end.
fn stands_beside<G: Generation>(
    found: Found<'_, G>,
    row: WorkerId,
    worker: &dyn Worker,
    gateway: Option<GatewayId>,
) -> Option<Vec<WorkerId>> {
    let Found {
        objects,
        link,
        list,
    } = found;
    let refused = objects.reach_of(row)?;
    // A link whose welcome echoes no subject names no gateway: `0` is no
    // gateway of a controller's, so no row that names one stands beside.
    let gateway = gateway.unwrap_or(GatewayId::LOCAL);
    let this = |held: &Arc<dyn Worker>| ptr::addr_eq(Arc::as_ptr(held), ptr::from_ref(worker));
    // The record of a worker that stands.
    let stands = |other: &Arc<dyn Worker>| {
        let ready = !this(other) && other.is_healthy();
        let (record, reach) = ready.then(|| objects.reach_standing(other)).flatten()?;
        let stands = reach.stands_in_for(refused, gateway) && !link.vetoed(record);
        stands.then_some(record)
    };
    let mut beside = vec![list.iter().find_map(stands)?];
    // A worker of one model stands in its request's list alone.
    let primary = worker.model_id();
    let mut others: Vec<String> = Vec::new();
    let mut named = |id: &str| {
        if id != primary && !others.iter().any(|known| known == id) {
            others.push(id.to_owned());
        }
    };
    worker.any_model(&mut |card| {
        named(&card.id);
        false
    });
    for card in worker.metadata().spec.models.all() {
        named(&card.id);
    }
    if others.is_empty() {
        return Some(beside);
    }
    let (registry, role) = (objects.registry(), worker.worker_type());
    for model in iter::once(primary).chain(others.iter().map(String::as_str)) {
        let listed = registry.get_by_model(model);
        if listed.iter().any(this) {
            let of_role = |other: &&Arc<dyn Worker>| other.worker_type() == role;
            beside.push(listed.iter().filter(of_role).find_map(stands)?);
        }
    }
    Some(beside)
}

/// What is left of the open window of `worker`'s circuit breaker: the time
/// until that breaker lets a request through again. `None` for a breaker
/// that is not open, for one whose window has passed, and for a worker
/// whose object is not the worker crate's own ([`BasicWorker`]): another
/// kind of object states no window. The read moves nothing: a breaker past
/// its window reads open here with nothing left, and the next routing read
/// moves it.
fn open_window_left(worker: &dyn Worker) -> Option<Duration> {
    let object = worker.as_any().downcast_ref::<BasicWorker>()?;
    let breaker = object.circuit_breaker.load();
    if !matches!(breaker.peek_state(), CircuitState::Open) {
        return None;
    }
    let window = breaker.config().timeout_duration;
    let left = window.checked_sub(breaker.time_since_last_state_change())?;
    (!left.is_zero()).then_some(left)
}

/// The host's own object of the record `row` that an answer names, and
/// its place in `list`. `None` for a record the holder was not told, and
/// for one whose object `list` does not hold.
///
/// The object is read off the holder's own entry, by one lookup of the
/// record's id ([`Objects::object_of`]): the holder writes its registry,
/// so the object its entry holds is the one the registry lists. The
/// registry is asked only where `list` does not hold that object, by the
/// id the entry names: a list lent in the instant of a lay still holds the
/// object the lay replaces, and the registry names that one until the
/// lay's write of it.
///
/// The registry is asked nothing while a write of the holder takes a row
/// out ([`Objects::leaving`]). A key's next life is such a write: its lay
/// writes the next life's entry ahead of the registry's write, and between
/// the two the registry lists the old life's object under that entry's
/// id. That object is another record's, so a target of the next life is
/// passed over there.
fn object_in<G: Generation>(
    objects: &Objects<G>,
    list: LentList<'_>,
    row: WorkerId,
) -> Option<(Arc<dyn Worker>, usize)> {
    let place = |object: &Arc<dyn Worker>| list.cell.place_of(list.workers, object);
    let own = objects.object_of(row)?;
    if let Some(at) = place(&own) {
        return Some((own, at));
    }
    if objects.leaving() {
        return None;
    }
    let listed = objects.registry().get(&objects.object(row)?)?;
    let at = place(&listed)?;
    Some((listed, at))
}

/// The first target of `pick` that `request` can be sent to, best first,
/// with the host's own object of its worker: the object `objects` holds
/// for the target's record ([`object_in`]), where it stands in `list`, is
/// ready, is admitted by the route's own rule ([`sends`]), and is on the
/// runtime the request is held to ([`on_held_runtime`]). The rule is asked
/// of a worker of the list that is ready, and of no other. A target whose
/// record the holder was not told, or whose object the list does not hold,
/// is passed over, and so is one that names a pair: the request is single.
fn holds<G: Generation>(
    objects: &Objects<G>,
    link: &Link,
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
    pick: &Pick,
) -> Option<Taken> {
    let found = Found {
        objects,
        link,
        list: list.workers,
    };
    pick.targets.iter().enumerate().find_map(|(index, target)| {
        if target.pair.is_some() {
            return None;
        }
        let (object, place) = object_in(objects, list, target.id)?;
        let sent = sends(found, request, target.id, object.as_ref())
            && on_held_runtime(request, Role::Single, place);
        sent.then_some((index, object, None))
    })
}

/// Whether the worker at `place` of the list `request` states for `role`
/// is one the request is held to: every worker, for a request held to no
/// runtime. A request held to one is held by what its host states of its
/// workers ([`states_runtime`]). A request held to no runtime pays this
/// one test for the hold, on every side.
fn on_held_runtime(request: &PlaceRequest<'_>, role: Role, place: usize) -> bool {
    request.demands.runtime == 0 || states_runtime(request, role, place)
}

/// Whether the host states the runtime `request` is held to of the worker
/// at `place` of the list the request states for `role`
/// ([`LentList::facts`]): the worker states the request's own number.
/// Where the list carries no facts the host states nothing of its
/// workers: its ask went out as stated ([`Objects::read_by`]), and every
/// worker passes. A list whose facts name nobody the request is held to
/// passes no worker: a request over one is asked of nobody, and an answer
/// placed over another list than it was asked over is held to that list's
/// facts. A request that states no list for the role holds nobody.
///
/// The function stands out of line and reads the list off the request: a
/// call that handed it a list's fields would read them for every request,
/// held or not.
#[cold]
#[inline(never)]
fn states_runtime(request: &PlaceRequest<'_>, role: Role, place: usize) -> bool {
    let list = match (role, &request.lists) {
        (Role::Single, WorkerLists::Single(list)) => list,
        (
            Role::Prefill,
            WorkerLists::Pair(pair) | WorkerLists::Encode(EncodeLists { pair, .. }),
        ) => &pair.prefill,
        (Role::Decode, WorkerLists::Pair(pair) | WorkerLists::Encode(EncodeLists { pair, .. })) => {
            &pair.decode
        }
        (Role::Encode, WorkerLists::Encode(three)) => &three.encoders,
        _ => return false,
    };
    let Some(facts) = list.facts else {
        return true;
    };
    let held = request.demands.runtime;
    facts
        .get(place)
        .is_some_and(|facts| facts.demands.runtime == held)
}

/// [`holds`] for a pair over `lists`: the first target of `pick` both of
/// whose workers `request` can be sent to, best first. The host's own
/// object of the target's prefill stands in the prefill list and that of
/// its decode in the decode list, the host's own word lets the pair
/// through at those two places ([`opens`]), and each worker is ready and
/// admitted by the route's own rule, which is asked of both workers of
/// such a target and of no other. A target that names no decode is passed
/// over: the request is a pair's. The target is answered with its
/// prefill's place in the prefill list. Each side is read as a single
/// request's worker is ([`sends`]), and is on the runtime the request is
/// held to, each in its own list ([`on_held_runtime`]).
fn pair_holds<G: Generation>(
    objects: &Objects<G>,
    link: &Link,
    request: &PlaceRequest<'_>,
    lists: &PairLists<'_>,
    pick: &Pick,
) -> Option<(Taken, usize)> {
    let found = |list| Found {
        objects,
        link,
        list,
    };
    let (prefills, decodes) = (found(lists.prefill.workers), found(lists.decode.workers));
    pick.targets.iter().enumerate().find_map(|(index, target)| {
        let (prefill, at) = object_in(objects, lists.prefill, target.id)?;
        let decode_row = target.pair?.decode_id;
        let (decode, decode_at) = object_in(objects, lists.decode, decode_row)?;
        let both = opens(lists, at, decode_at, false)
            && sends(prefills, request, target.id, prefill.as_ref())
            && sends(decodes, request, decode_row, decode.as_ref())
            && on_held_runtime(request, Role::Prefill, at)
            && on_held_runtime(request, Role::Decode, decode_at);
        both.then_some(((index, prefill, Some(decode)), at))
    })
}

/// [`pair_holds`] for an encode request over its three `lists`: the first
/// target of its pair that holds, and each item's encoder beside it
/// ([`encoders_hold`]), which hands to that target's prefill. Three lists
/// with no item stated are their pair, and name no encoder. `told` is the
/// answer's decision and where it puts the items.
fn encode_holds<G: Generation>(
    objects: &Objects<G>,
    link: &Link,
    request: &PlaceRequest<'_>,
    lists: &EncodeLists<'_>,
    told: (&Decision, Option<&proto::EncodePlaced>),
    pick: &Pick,
) -> Option<(Taken, Encoders)> {
    let (taken, prefill) = pair_holds(objects, link, request, &lists.pair, pick)?;
    let encoders = match request.encode {
        Some(items) => encoders_hold(objects, link, request, lists, told, &items, prefill)?,
        None => Encoders::default(),
    };
    Some((taken, encoders))
}

/// Whether `place` of a host's list is among `stated`, places of that
/// list in ascending order.
fn among(stated: &[u32], place: usize) -> bool {
    u32::try_from(place).is_ok_and(|place| stated.binary_search(&place).is_ok())
}

/// Whether a side may take `place` of its list: one of `places`, or any
/// place where the host holds the side to no part of its list.
fn taken(places: Option<&[u32]>, place: usize) -> bool {
    places.is_none_or(|places| among(places, place))
}

/// Whether the host's own word lets a pair go to the prefill at place
/// `prefill` and the decode at place `decode` of `lists`: what a pair's
/// host states beside its lists, which a decision of its own engine reads
/// and no frame carries. Each place is one its side may take, where the
/// host holds the side to a part of its list; no standing veto of the
/// host masks either; the host's classes pair the two; and its admission
/// has a prefill's capacity and a decode's room there, each asked once.
/// `behind` says the prefill was sent already, for a decode asked behind
/// its answer: the decode's own tests are made, and the classes pair it
/// with that prefill.
///
/// A veto its own engine's rule would lift holds here: the host's engine
/// decides such a pair itself, behind an answer none of whose targets
/// holds.
fn opens(lists: &PairLists<'_>, prefill: usize, decode: usize, behind: bool) -> bool {
    // A prefill that was sent is asked nothing more, behind its answer.
    let prefill_open =
        || taken(lists.prefill_places, prefill) && !among(lists.prefill_stalled, prefill);
    (behind || prefill_open())
        && taken(lists.decode_places, decode)
        && !among(lists.decode_stalled, decode)
        && lists.classes.pairs(prefill, decode)
        && (behind || lists.admission.has_capacity(prefill))
        && lists.admission.has_room(decode)
}

/// Whether the two tables a host states beside an encode request's lists
/// are one entry a row ([`EncodeLists::of`]): its facts one an encoder,
/// its classes one a prefill. They are read for `items` that state a key:
/// a request with none fits, whatever its host hands in them. The host's
/// own engine declines a request with items beside a table of another
/// length, under the column's name and ahead of every profile. So no
/// controller is asked of such a request, and the answer to one whose
/// tables turned so across the wait is given up, whatever it says: the
/// engine's decline is the request's answer, as with no controller. No
/// other column of the engine's test is a host's.
fn columns_fit(lists: &EncodeLists<'_>, items: Option<&EncodeItems<'_>>) -> bool {
    items.is_none_or(|items| items.keys.is_empty())
        || (lists.facts.len() == lists.encoders.workers.len()
            && lists.prefill_classes.len() == lists.pair.prefill.workers.len())
}

/// The encoders the answer names beside its pick, in the keys' order,
/// where every one of them can be sent to: `None` otherwise,
/// and no target of such an answer is taken, as none is behind an encoder
/// the host's own engine cannot send to. `told` is read against `items`,
/// the items of the request stated again ([`wire::placed`]): an answer
/// whose encoders are not one where it says so, else one a key or one a
/// chunk of keys, places nothing.
/// Nor does one by chunks whose encoder hands no prepared input on.
///
/// An encoder holds where the host's own object of its record stands in
/// the encoder list of `lists` and is ready, at a place the request may
/// take and no standing veto of the host masks, and where the host's own
/// word of it takes the items ([`EncodeLists::facts`]): it hands to the
/// prefill at place `prefill`, processes the items' references itself
/// where they are references, pushes where the answer puts the items as
/// one, and hands a prepared input on where the answer names fewer
/// encoders than keys. What the host states beside its encoders crosses
/// in no frame.
/// The route's own rule is asked of no encoder. The host's tables are one
/// entry a row here, for items that state a key ([`columns_fit`]). An
/// encoder its own circuit breaker refuses has the host's veto said of it,
/// as a target's worker has ([`stands_ready`]). Each encoder is on the
/// runtime `request` is held to, as the encoder list states it
/// ([`on_held_runtime`]).
fn encoders_hold<G: Generation>(
    objects: &Objects<G>,
    link: &Link,
    request: &PlaceRequest<'_>,
    lists: &EncodeLists<'_>,
    (decision, told): (&Decision, Option<&proto::EncodePlaced>),
    items: &EncodeItems<'_>,
    prefill: usize,
) -> Option<Encoders> {
    let mut placed = EncodePlaced::new();
    wire::placed(told, decision, items, &mut placed).ok()?;
    // The class the prefill names: no encoder hands to one of class 0.
    let class = lists.prefill_classes.get(prefill).copied();
    let class = class.filter(|&class| class != 0);
    let one = placed.one();
    // An answer by chunks names fewer encoders than keys.
    let chunked = !one && placed.encoders().len() < items.keys.len();
    // What the host's encode side reads of the encoder at a place: it hands
    // to the prefill's class, processes the items' references itself where
    // they are references, pushes where the items go as one, and hands a
    // prepared input on where it takes a chunk of them.
    let takes = |place: usize| {
        lists.facts.get(place).is_some_and(|of| {
            let pushes = of.handoff == EncodeHandoff::Push;
            let prepared = of.handoff == EncodeHandoff::PreparedInput;
            let form = (!one || pushes) && (!chunked || prepared);
            class == Some(of.class) && (!items.references || of.references) && form
        })
    };
    let mut workers = Vec::with_capacity(placed.encoders().len());
    for encoder in placed.encoders() {
        let list = lists.encoders;
        let (object, place) = object_in(objects, list, encoder.id)?;
        let found = Found {
            objects,
            link,
            list: list.workers,
        };
        let open = taken(lists.encoders_places, place)
            && !among(lists.encoders_stalled, place)
            && takes(place)
            && stands_ready(found, encoder.id, object.as_ref())
            && on_held_runtime(request, Role::Encode, place);
        if !open {
            return None;
        }
        workers.push(object);
    }
    // An answer that placed no item names no encoder.
    if workers.is_empty() {
        return Some(Encoders::default());
    }
    Some(Encoders::named(workers, one))
}

impl<G: Generation> Asked<'_, G> {
    /// Why the controller gave no answer to place the request by. `None`
    /// where an answer is held: a pick, or the controller's shed or its
    /// queue, which [`Self::refused`] reads. `None` too for a request the
    /// call asks no controller of by its own rule
    /// ([`InProcess::place_asked`]), whatever the link's state. It is read
    /// ahead of [`Self::place`], which takes the value whole: the host's
    /// engine decides such a request itself, whatever the cause, and a
    /// host that counts or logs the cause reads it here. Two requests
    /// are not decided so where a later ask can mend the cause, and
    /// [`Self::place`] keeps each on a ticket: one that states a ticket
    /// its controller issued, and a first ask of a band the host's own
    /// document holds.
    ///
    /// The record is the link's own, and it may grow
    /// ([`DecisionUnavailable`]). This call answers:
    ///
    /// - [`DecisionUnavailable::Late`]: no answer came within the wait. A
    ///   wait below one microsecond is no time a frame states: nothing of
    ///   such a request is sent;
    /// - [`DecisionUnavailable::Ended`]: no session stood on the link when
    ///   the request was stated, and nothing was sent; or the session
    ///   ended under the ask. [`Link::ended`] tells why the last one ended;
    /// - [`DecisionUnavailable::Busy`]: the controller left the request to
    ///   its host, under its reason's code and with the wait it names;
    /// - [`DecisionUnavailable::NoCredit`] and
    ///   [`DecisionUnavailable::InFlight`]: the link sent nothing, for a
    ///   stream with no credit or an ask in flight under the same id;
    /// - [`DecisionUnavailable::Unsent`]: the request could not be sent, as
    ///   one whose hard demand the session's protocol does not state, or
    ///   its answer could not be read.
    ///
    /// An answer none of whose targets holds is an answer too, and so is
    /// one held past its lease's dispatch deadline: neither states a cause
    /// here. [`Self::place`] gives each up, and [`Self::place_saying`] says
    /// which beside its answer.
    ///
    /// The cause stands in the answer's place: keeping it allocates
    /// nothing, and an answered request holds none.
    #[must_use]
    pub fn unavailable(&self) -> Option<&DecisionUnavailable> {
        let (cause, _) = self.answer.as_ref().err()?;
        cause.as_ref()
    }

    /// What the controller made of the ask, for a host that counts its
    /// asks' round trips. `Some(true)` where its answer was read: a pick,
    /// its shed or its queue, or its [`DecisionUnavailable::Busy`].
    /// `Some(false)` where no answer came inside the wait
    /// ([`DecisionUnavailable::Late`]). `None` where no frame left or no
    /// answer can be told:
    ///
    /// - the call asks no controller of the request by its own rule;
    /// - the link sent nothing ([`DecisionUnavailable::NoCredit`],
    ///   [`DecisionUnavailable::InFlight`]), or the request could not be
    ///   sent or its answer read ([`DecisionUnavailable::Unsent`]);
    /// - [`DecisionUnavailable::Ended`]: no session stood, or the one that
    ///   did ended under the ask, which the link does not tell apart.
    ///
    /// A request that waits on its first ask, kept behind a hold, sends
    /// no frame of its own and reads as that ask's answer reads.
    #[must_use]
    pub fn heard(&self) -> Option<bool> {
        match &self.answer {
            Ok(_) | Err((Some(DecisionUnavailable::Busy(_)), _)) => Some(true),
            Err((Some(DecisionUnavailable::Late), _)) => Some(false),
            Err((
                None
                | Some(
                    DecisionUnavailable::Ended
                    | DecisionUnavailable::NoCredit
                    | DecisionUnavailable::InFlight
                    | DecisionUnavailable::Unsent(_),
                ),
                _,
            )) => None,
        }
    }

    /// Whether the controller's answer is its own refusal of the request:
    /// its shed, or its queue. `false` for an answer that picks. `false`
    /// too where the controller gave no answer, as where it left the
    /// request to its host: [`Self::unavailable`] reads that cause.
    ///
    /// For a host that waits between the two halves, as one that queues a
    /// request at an admission of its own. It reads this first and, where
    /// it says `true`, places at once: [`Self::place`] answers the refusal,
    /// as [`Unplaced::Shed`], [`Unplaced::Queued`] or a queue's ticket
    /// ([`Unplaced::Held`]), and reads no worker
    /// of the request's lists for it. So a request its controller refused
    /// takes no place in that wait. One request is answered otherwise
    /// there: an encode request stated again beside a table of another
    /// length than its list, which the host's own engine declines.
    #[must_use]
    pub fn refused(&self) -> bool {
        matches!(&self.answer, Ok((held, _)) if picked(held.decision()).is_err())
    }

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
    /// other. A pair's target holds where both its workers do, each in its
    /// own list, and where what its host states beside the lists lets the
    /// pair through: the places a side may take, the host's standing
    /// vetoes, its pair classes, and its admission, asked of those two
    /// places. The placement names the pair's decode
    /// ([`Placement::decode`]), and [`Placement::decode_profile`] is
    /// `controller` too. An encode request's placement names each item's
    /// encoder as the answer puts it ([`Placement::encoders`]), the host's
    /// own object of its record in the encoder list: every encoder must be
    /// ready, stand at a place the request may take and no veto of the
    /// host masks, and take the items by the host's own word of it: hand
    /// to the pair's prefill, process references itself where the items
    /// are references, and push where they go as one. Behind an encoder
    /// that does not hold no target is taken.
    /// The placement holds the answer's lease, and its dispatch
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
    /// A target passed over for the host's own circuit breaker can say the
    /// host's veto of its worker: one that is ready by its status and
    /// refused by the breaker of the host's own object. Where the host
    /// turned that saying on ([`Link::say_breaker_vetoes`]), the veto goes
    /// over the link for what is left of the breaker's open window, one
    /// frame a window, and the controller answers the host that worker no
    /// more until then. It goes only where another worker stands: a worker
    /// the veto would leave alone in one of its lists says nothing, and
    /// the controller answers it on. A pair's side, a decode call's decode
    /// and an encoder say theirs alike. A link that was not told says
    /// nothing.
    ///
    /// The host's engine decides the request itself ([`InProcess::place`]),
    /// under its own document over the same lists, in three cases and no
    /// other: the controller gave no answer, the answer's lease is past
    /// its dispatch deadline at this call, or none of the answer's targets
    /// holds. One request is not decided so in the first: a request that
    /// states a ticket its controller issued keeps it
    /// ([`Unplaced::Held`], with the wait the ticket has left), and its
    /// host waits on it and asks again ([`InProcess::turn`]). That wait
    /// ends as a turn does where a session stands on the link, behind
    /// the retry time a `Busy` answer named, or a second on where no
    /// time was named: nothing was sent, or the refusal named none.
    /// An ask whose answer is late waited as long as its ticket had left:
    /// the ticket's own wait ends it. Its engine decides such a request
    /// where a later ask would not leave either, and behind its close:
    /// the ticket is then given up by name. A queue that is given up for
    /// an encode request's tables gives its ticket up by name too, and
    /// the ticket that the request stated ends with it.
    /// In the second and the third the answer's lease
    /// is given up first: as abandoned where its deadline passed, which
    /// is the controller's own word for a lease whose dispatch nobody
    /// named in time, and as a commit that failed where no target holds.
    /// [`Self::place_saying`] is this call with a word for those two
    /// beside its answer ([`GivenUp`]). The engine takes a pick given up
    /// so as one its controller judged ([`PlaceRequest::asked_again`]):
    /// it charges no limit a second time, and holds the request under no
    /// admission. No target
    /// holds for an encode request stated again with items beside facts or
    /// classes of another length than their list, whatever the answer
    /// says: a shed and a queue are given up for it too, and the engine
    /// declines it.
    ///
    /// One request with no answer is not decided here. Only a controller
    /// places a request of a band its admission holds, and a host that
    /// holds requests knows such a band by its own document: the
    /// admission that every binding of the request's model names, under
    /// `enforce`, for the request's band. A first ask of such a band that
    /// gets no answer is answered a ticket of the host's own
    /// ([`Unplaced::Held`]), whatever the admission's load limits read. No
    /// controller tells that ticket's turn: the request asks again as
    /// one that kept its ticket, and no word of the ticket crosses the
    /// wire. Its wait ends at its band's longest wait, with the
    /// admission's retry hint, or at the host's close
    /// ([`InProcess::turn`]). The ticket keeps the request's first ask
    /// where that ask is out still: its turn then comes at once, and the
    /// ask that states it waits for the first frame's answer, with no
    /// second frame ([`InProcess::place_asked`]). The admission's cap
    /// bounds those tickets in
    /// one host, and the cap of an entry those of the
    /// entry's bands: a request over either is shed under the admission's
    /// name. The host's engine counts such a request and its ticket in
    /// the admission's series ([`InProcess::render_series`]), and its
    /// controller counts the request once a frame: again where a new
    /// frame leaves, behind an ask that ended with nothing decided. A
    /// request the call asks no controller of by its own rule is
    /// decided here as before. So is one that no later ask would mend,
    /// and one asked again behind a send that failed.
    ///
    /// No controller judged a request that got no answer, so the host's
    /// own engine charges and judges it where it decides it. It holds
    /// that request under no load limit that reads a load report or a
    /// signal: a host under a controller hears none, and such a load
    /// limit would hold the request to its longest wait. Under load
    /// limits that count sends alone the engine judges it by this host's
    /// own count.
    ///
    /// The deadline is the one the client keeps
    /// ([`Leased::due`](crate::engine::Leased::due)): the span the answer
    /// states, counted from the instant the ask left. So it ends ahead of
    /// the controller's own, and its test stands first: an answer past it
    /// is given up as abandoned, whatever the request stated again holds.
    /// A host that waits between the two halves reads [`Self::refused`]
    /// first: a controller's refusal is the request's answer at any age.
    ///
    /// A placement the engine made so holds no lease of the controller's
    /// and says it no dispatch. It tells the controller each side's end,
    /// as a completion that names the worker that served, under an id of
    /// the host's own. The tell is best effort: it goes to a session that
    /// stands and has room, and is dropped otherwise, counted nowhere. A
    /// request tells nothing where the link said no session stood for its
    /// ask ([`DecisionUnavailable::Ended`]), whatever stands since: the
    /// engine places it and the link is not read again. Nor does one
    /// placed while no session stands, an encode side, or a side that ends
    /// with no outcome. Nor does a worker the holder keeps no row for, or
    /// one whose object it has laid another in the place of: the row under
    /// that address is another worker's. A request the call does not ask
    /// by its own rule keeps no word of its link ([`Self::unavailable`]):
    /// the link is read at this call for it, and it tells where a session
    /// stands then. Until its ends are told the placement owes them
    /// ([`Placement::owes_events`]), so a host that keeps the sides of a
    /// placement that owes keeps this one's ([`Placement::sides`]).
    /// A decode the engine takes again behind the prefill's answer is told
    /// under its own row where the decode call's second half took it
    /// ([`Placement::decode_placed`]), which reads that row. Nothing is
    /// told of one the placement's own call took
    /// ([`Placement::decode_again`]): the tell read the first decode's
    /// row, and that call reads no other. A controller records a tell on
    /// the circuit breaker of the worker it names.
    ///
    /// An encode request placed by its answer, where the placement names
    /// an encoder, says the controller the encode side's dispatch at this
    /// call: the request's items go out from here, ahead of its pair's
    /// send. The controller's file keeps the pair's lease from that word
    /// while its prefill waits for its dispatch, so an encode of any
    /// length ends no side of it. Its host says nothing for that: the
    /// placement's sides say the pair's words as before, and a placement
    /// let go unsent says its release. A frame that reaches the controller
    /// behind the lease's deadline holds nothing: the pair's own dispatch
    /// is then counted as any dispatch said late
    /// ([`DecisionGuard::dispatched`](crate::tracking::DecisionGuard::dispatched)).
    ///
    /// A route's rule that panics passes its panic to the caller, and the
    /// answer's lease is given up at the unwinding, as abandoned.
    ///
    /// # Errors
    ///
    /// [`Unplaced`]: the controller's shed, under its reason, or its queue,
    /// which are the request's answer; the ticket a request keeps where
    /// its ask had no answer; the host's own ticket, or its shed, for a
    /// held band's first ask that got no answer; or what
    /// [`InProcess::place`] answers where the host's engine decided.
    pub fn place<'a>(self, request: &PlaceRequest<'a>) -> Result<Placement<'a>, Unplaced> {
        self.placed(request, &mut None)
    }

    /// [`Self::place`], and beside its answer why the call gave the
    /// controller's answer up: for a host that counts or logs it.
    ///
    /// The word is of an answer that picked and that this call did not
    /// place. It is [`GivenUp::PastDeadline`] where the answer's lease was
    /// past its dispatch deadline at the call, and
    /// [`GivenUp::NoTargetHeld`] where none of its targets held. The host's
    /// own engine decided the request in both, and the first answer is its
    /// placement, or its refusal.
    ///
    /// `None` for an answer placed. `None` too where the controller's shed
    /// or its queue is the request's answer, where the controller gave no
    /// answer, which [`Self::unavailable`] reads ahead of the call, and
    /// for a request the call does not ask. One request is given up
    /// whatever its answer says: an encode request stated again beside a
    /// table of another length than its list. A pick says
    /// [`GivenUp::NoTargetHeld`] there. A shed and a queue say no word:
    /// the engine's own decline is that request's answer.
    ///
    /// The word is written where an answer is given up and nowhere else.
    /// Nothing is kept in a placement, and a request placed by its answer
    /// reads nothing more for it.
    pub fn place_saying<'a>(
        self,
        request: &PlaceRequest<'a>,
    ) -> (Result<Placement<'a>, Unplaced>, Option<GivenUp>) {
        let mut gave_up = None;
        let placed = self.placed(request, &mut gave_up);
        (placed, gave_up)
    }

    /// The second half's one body ([`Self::place`]). Where it gives an
    /// answer that picked up, it writes why to `gave_up`, and it writes
    /// there at no other place.
    fn placed<'a>(
        self,
        request: &PlaceRequest<'a>,
        gave_up: &mut Option<GivenUp>,
    ) -> Result<Placement<'a>, Unplaced> {
        let Self {
            engine,
            objects,
            link,
            answer,
            named,
            asks,
            mut unfiled,
        } = self;
        let (mut held, beside) = match answer {
            Ok(answered) => answered,
            Err((cause, first)) => {
                // No controller judged a request that falls to the host's
                // own engine below, and the request says so to that engine
                // ([`PlaceRequest::unjudged`]). One that states a ticket of
                // that engine's own file says no such word: the engine
                // takes it at that ticket's turn, with the turn's booking
                // ([`tickets::engines`]).
                let engines = |stated: Ticket| tickets::engines(stated.id);
                // A host whose ask has no answer asks a controller, and
                // says so to its engine where no reader of its controller's
                // specs said it first ([`InProcess::asks_a_controller`]).
                engine.asks_a_controller();
                let request = &PlaceRequest {
                    unjudged: !request.ticket.is_some_and(engines),
                    ..*request
                };
                let again = asks_again(cause.as_ref(), asks);
                if let Some(stated) = request.ticket {
                    // Its controller may still hold the ticket the request
                    // states: the request keeps it, and asks again.
                    let kept = again.and_then(|again| engine.asked_kept(stated.id, again));
                    if let Some(kept) = kept {
                        return Err(Unplaced::Held(kept));
                    }
                    // A ticket that no later ask would mend is given up
                    // by name, and so is one behind the close. One of the
                    // host's own is counted as a turn: its request goes
                    // on to the host's engine. So does the request of a
                    // controller's ticket that followed one, under a
                    // number of that mint.
                    if let Some(minted) = engine.asked_decided(stated) {
                        let tells = !matches!(cause, Some(DecisionUnavailable::Ended));
                        return decided_counted(
                            engine, link, objects, request, &named, minted, tells,
                        );
                    }
                } else if let Some(again) = again.filter(|_| engine.holds_own()) {
                    // Only a controller places a request of a band this
                    // host's own document holds: with no answer the
                    // request waits on a ticket of the host's own, and
                    // asks again as one that kept its ticket. A host
                    // whose document holds no band so reads one word.
                    // The ticket keeps the request's first ask, where
                    // that ask is out still.
                    if let Some(held) = engine.asked_own(link, request, again, first) {
                        return Err(held);
                    }
                }
                return match cause {
                    // The link said no session stood for the ask: nothing
                    // is told of the request, and its link is read no
                    // second time.
                    Some(DecisionUnavailable::Ended) => own(engine, request, &named),
                    _ => decided_itself(engine, link, objects, request, &named),
                };
            }
        };
        // A rate limit under `count-only` that had no room for the request
        // at its controller: the answer states the amount beside its
        // decision, a pick, a queue or a shed, and the request's host reads
        // it in the cell the request lends, as of a request its own engine
        // charges. It is written whatever becomes of the answer here, and
        // never cleared: a later ask of a ticket's request is charged no
        // more, and its answer states none.
        if let Some(amount) = held.would_refuse() {
            request.would_refuse(amount);
        }
        // An answer that is no queue ended the ticket the request states,
        // and the host gives it up by name. Its controller reads a stated
        // ticket at its hold alone. An answer made ahead of that step, or
        // on a road that runs none, left the ticket on that file, and the
        // word ends it there. A ticket on file no more is no error to it.
        // One of the host's own is counted as a turn: the answer took its
        // place. A controller's ticket that followed one gives way to a
        // number of that mint, which the request states to the host's own
        // engine where a shed or a queue is given up. A pick given up
        // states that engine none of them ([`decided_behind`]). A ticket
        // of the engine's own file is none of this file's: no word here
        // ends it, and its request states it to that engine still.
        let mut counted = None;
        if let Some(stated) = request.ticket {
            if !matches!(held.decision(), Decision::Queue(_)) {
                counted = engine.asked_decided(stated);
            }
        }
        // An answer held past its lease's dispatch deadline is not placed:
        // its controller ends such a lease, and a dispatch said from here
        // would meet none. The clock is read under a lease alone, once,
        // and dates what this call gives up.
        let read = held.lease().map(|leased| (leased.due, Instant::now()));
        if let Some((_, now)) = read.filter(|(due, now)| due <= now) {
            held.released(ReleaseReason::Abandoned, now);
            *gave_up = Some(GivenUp::PastDeadline);
            return decided_behind(engine, link, objects, request, &named, counted, true);
        }
        let no_item = |taken| (taken, Encoders::default());
        let pick = picked(held.decision());
        // A refusal given up below says no word: the engine's own decline
        // is that request's answer.
        let picks = pick.is_ok();
        let taken = match (pick, &request.lists) {
            // The host's own engine declines such a request, whatever the
            // answer says: a pick, a shed and a queue are each given up.
            (_, WorkerLists::Encode(lists)) if !columns_fit(lists, request.encode.as_ref()) => None,
            (Err(unplaced), _) => {
                return Err(match held.decision() {
                    // The controller holds the request: a host that holds
                    // requests keeps it on the ticket. The file takes the
                    // queue's ticket from here: it files it, or gives it
                    // up.
                    Decision::Queue(queue) => {
                        if let Some(guard) = &mut unfiled {
                            guard.taken();
                        }
                        engine.asked_held(link, request, queue)
                    }
                    // A limit's shed names the amount with no room, for a
                    // host that lent the request a cell for it. A shed of
                    // a controller older than the wire's field names none,
                    // and the cell then reads none.
                    refused @ Decision::Shed(shed) if shed.emptied_by == ADMISSION_LIMIT => {
                        super::single::names_amount(request, refused);
                        unplaced
                    }
                    _ => unplaced,
                });
            }
            (Ok(pick), WorkerLists::Single(list)) => {
                holds(objects, link, request, *list, pick).map(no_item)
            }
            (Ok(pick), WorkerLists::Pair(lists)) => {
                let pair = pair_holds(objects, link, request, lists, pick);
                pair.map(|(taken, _)| no_item(taken))
            }
            (Ok(pick), WorkerLists::Encode(lists)) => {
                let told = (held.decision(), beside.as_ref());
                encode_holds(objects, link, request, lists, told, pick)
            }
            (Ok(_), WorkerLists::None) => None,
        };
        let Some(((index, worker, decode), encoders)) = taken else {
            if held.owes() {
                let now = read.map_or_else(Instant::now, |(_, now)| now);
                held.released(ReleaseReason::CommitFailed, now);
            }
            // A queue is given up here where the host's own engine declines
            // its request. Its ticket is given up by name, and the ticket
            // the request stated ends with it: nobody waits on either. The
            // file says that word, so the queue's own guard says none.
            if let Decision::Queue(queue) = held.decision() {
                if let Some(guard) = &mut unfiled {
                    guard.taken();
                }
                engine.asked_declined(link, request.ticket, queue);
            }
            *gave_up = picks.then_some(GivenUp::NoTargetHeld);
            return decided_behind(engine, link, objects, request, &named, counted, picks);
        };
        held.hosted_by(engine);
        let Some(mut placement) = Placement::linked(held, index, worker, decode) else {
            // The pick held no target at the place its own read found a
            // line above: no target of it was taken.
            *gave_up = Some(GivenUp::NoTargetHeld);
            return decided_behind(engine, link, objects, request, &named, counted, true);
        };
        placement.encoders = encoders;
        // The items of an encode request go out from here, ahead of its
        // pair's send: the controller hears it, and keeps the pair's lease
        // while the encode runs. A request that names no encoder says
        // nothing, and the clock was read under the lease above.
        let sends_items = !placement.encoders.workers().is_empty();
        if let Some((_, now)) = read.filter(|_| sends_items) {
            placement.encode_out(now);
        }
        let document = engine.in_force();
        let spec = &engine.under(&document).document.spec;
        let keys = Made::new(engine, request, &[]).keys(spec, |_, _| None);
        placement.routing_key = keys.session.and_then(|derived| derived.key.plain);
        if !named.is_empty() && placement.decode.is_some() {
            // A pair's name by its number, as the document in force here
            // numbers it under the request's binding: the pair's decode
            // call states it again. The binding's own profile is kept by
            // its number too: the controller's document may write another
            // profile on that binding, and a call that states no name is
            // decided by that one. A name that document cannot number is
            // kept nowhere, and the call then states none. No later call
            // of a single request reads its name.
            let binding = engine.naming_binding(&document, request).ok();
            let binding = binding.and_then(|(binding, _)| binding);
            let numbered = |binding| document.named(binding, &named).ok().flatten()?.1;
            placement.named = binding.and_then(numbered);
        }
        Ok(placement)
    }
}

/// A controller's answer to a pair's decode call, waited for and not yet
/// placed ([`Placement::decode_asked`],
/// [`PlacementSide::decode_asked`](crate::tracking::PlacementSide::decode_asked)).
///
/// Its holder places the decode by it between two awaits
/// ([`Placement::decode_placed`]), which takes the value whole: an answer
/// is neither copied nor cloned. One dropped unplaced releases by name what
/// its answer issued and leaves the decode side given up: the first
/// decision's decode is then sent with no word said of it. An answer is
/// its own placement's: another placement refuses it by name, and it is
/// then dropped unplaced.
#[must_use = "a decode call's answer is placed by `decode_placed`: one dropped gives the side up"]
pub struct DecodeAsked<'k, G> {
    /// The holder of the host's worker objects, by their records' ids.
    objects: &'k Objects<G>,
    /// The link the call goes over and the lease it names. None where
    /// nothing is asked: of a placement the host's own engine made, and of
    /// a call out of turn.
    over: Option<(Link, LeaseId)>,
    /// The call's frame and the instant it was written at, until it is
    /// sent, and the wait its answer is given.
    ask: Option<((proto::DecideRequest, usize), Instant)>,
    wait: Duration,
    /// What the call was answered. A frame that was not written did not
    /// leave.
    answer: Option<DecodeAnswer>,
    /// The name a call out of turn was refused by, with nothing sent.
    refused: Option<DecodeRefused>,
}

impl<G> fmt::Debug for DecodeAsked<'_, G> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DecodeAsked")
            .field("refused", &self.refused)
            .finish_non_exhaustive()
    }
}

impl<G> Drop for DecodeAsked<'_, G> {
    /// A pick nobody placed: the side its call issued is released by name.
    fn drop(&mut self) {
        if let (Some(DecodeAnswer::Picked(_)), Some((link, lease))) = (&self.answer, &self.over) {
            let released = Said::Released(Some(Side::Decode), ReleaseReason::Abandoned);
            link.queue_frame(wire::frame(*lease, Side::Decode, released));
        }
    }
}

impl<'k, G: Generation> DecodeAsked<'k, G> {
    /// A call refused by name, with nothing asked.
    pub(crate) fn refused(objects: &'k Objects<G>, refused: Option<DecodeRefused>) -> Self {
        Self {
            objects,
            over: None,
            ask: None,
            wait: Duration::ZERO,
            answer: None,
            refused,
        }
    }

    /// The first half of the call of the placement whose guard is `held`,
    /// for `request` stated again, made under the placement's lock. A
    /// placement the host's own engine made asks nothing: its second half
    /// is the engine's own call. One a controller's answer made has its
    /// turn read ([`DecisionGuard::decode_call`]), and its frame written
    /// as its first ask's was, under the lease the call names and with no
    /// item. `named` is the number the placement kept the profile its
    /// request names by, where it kept one: the frame states that name
    /// again.
    pub(crate) fn of(
        held: Option<&mut DecisionGuard<&'static InProcess>>,
        objects: &'k Objects<G>,
        request: &PlaceRequest<'_>,
        wait: Duration,
        named: Option<NonZeroU16>,
    ) -> Self {
        let Some(held) = held.filter(|held| held.door().is_none()) else {
            return Self::refused(objects, None);
        };
        let (engine, link, lease) = match held.decode_call() {
            Ok(call) => call,
            Err(refused) => return Self::refused(objects, Some(refused)),
        };
        // Why a decode call's frame is not written is read by nobody: the
        // first decision's decode stands.
        let names = Names::Kept(named);
        let ask = frame(engine, &link, objects, request, wait, Some(lease), names).ok();
        Self {
            objects,
            over: Some((link, lease)),
            answer: ask.is_none().then_some(DecodeAnswer::NotSent),
            ask: ask.map(|frame| (frame, Instant::now())),
            wait,
            refused: None,
        }
    }

    /// What the controller made of the call, read behind its wait, for a
    /// host that counts its asks: `None` where no frame left (a placement
    /// the host's own engine made, a call out of turn, or a frame that was
    /// not written or that the link sent nowhere), `Some(true)` where the
    /// controller's answer was read (a pick, a decision of nobody, or its
    /// refusal), and `Some(false)` where the frame left and no answer came
    /// in the wait, or the session ended under it.
    #[must_use]
    pub fn heard(&self) -> Option<bool> {
        match self.answer.as_ref()? {
            DecodeAnswer::NotSent => None,
            DecodeAnswer::Lost => Some(false),
            DecodeAnswer::Kept(_) | DecodeAnswer::Picked(_) => Some(true),
        }
    }

    /// The call's wait: its frame sent over its link, and its answer read.
    /// The future holds the frame and the link, and no lock of the pair.
    pub(crate) async fn answered(mut self) -> Self {
        if let (Some((link, lease)), Some((frame, now))) = (&self.over, self.ask.take()) {
            let answer = DecodeAnswer::of(link, frame, *lease, now, self.wait);
            self.answer = Some(answer.await);
        }
        self
    }
}

/// The host's own object of the decode `target` names, where the request
/// can be sent to it behind `prefill`, the prefill that was sent: the
/// object stands in the decode list of `lists`, the host's own word pairs
/// it with that prefill's place ([`opens`]), and it is ready and admitted
/// by the route's own rule ([`sendable`]), and on the runtime the request
/// is held to ([`on_held_runtime`]). `link` is the link the call went
/// over: a decode its own circuit breaker refuses has the host's veto said
/// of it there, as a first ask's target has ([`sends`]).
fn decode_holds<G: Generation>(
    objects: &Objects<G>,
    link: Option<&Link>,
    request: &PlaceRequest<'_>,
    lists: &PairLists<'_>,
    prefill: &Arc<dyn Worker>,
    target: &Target,
) -> Option<Arc<dyn Worker>> {
    let row = target.pair?.decode_id;
    let (decode, at) = object_in(objects, lists.decode, row)?;
    let list = lists.prefill;
    let prefill = list.cell.place_of(list.workers, prefill)?;
    let found = |link| Found {
        objects,
        link,
        list: lists.decode.workers,
    };
    let sent = || match link {
        Some(link) => sends(found(link), request, row, decode.as_ref()),
        None => sendable(request, decode.as_ref()),
    };
    let held = || on_held_runtime(request, Role::Decode, at);
    (opens(lists, prefill, at, true) && sent() && held()).then_some(decode)
}

impl<G: Generation> DecodeAsked<'_, G> {
    /// The second half of a pair's decode call, on `placement`
    /// ([`Placement::decode_placed`]): the decode the request now goes to.
    /// `gave_up` is handed on to the guard's read of the answer
    /// ([`DecisionGuard::decode_answered`]), which writes why it gave a
    /// pick back in the call's turn. Nothing is written to it here.
    ///
    /// Beside the decode stands the routing key the host's own engine read
    /// where it took the decode and the pair's first decision read
    /// another ([`Placement::decode_again_keyed`]). A controller's answer
    /// names none: its leases count the request. `counted` is handed on to
    /// the host's own engine where it takes the decode
    /// ([`Placement::decode_taken`]).
    pub(crate) fn placed<'k>(
        mut self,
        placement: &mut Placement<'_>,
        request: &PlaceRequest<'k>,
        gave_up: &mut Option<GivenUp>,
        counted: Option<u64>,
    ) -> Result<(Arc<dyn Worker>, Option<&'k str>), Unplaced> {
        let refused = |refused| Unplaced::Refused(DecisionRefused::Decode(refused));
        let Some(answer) = self.answer.take() else {
            return match self.refused {
                Some(out_of_turn) => Err(refused(out_of_turn)),
                None => {
                    // The host's own engine takes the decode. A placement
                    // that tells its controller each side's end tells this
                    // decode's under the row of the very object taken: the
                    // row is read for such a placement and for no other.
                    let (decode, key) = placement.decode_taken(request, counted)?;
                    let decode = Arc::clone(decode);
                    placement.tells_decode(|| self.objects.row_standing(&decode));
                    Ok((decode, key))
                }
            };
        };
        let objects = self.objects;
        let (worker, decode, held) = placement.decode_parts();
        // An answer is its own placement's: its call named the lease this
        // guard holds. A pick no guard takes, or one of another placement's
        // call, is released at this value's drop.
        let named = self.over.as_ref().map(|(_, lease)| *lease);
        let Some(held) = held.filter(|held| held.lease().map(|own| own.lease.id) == named) else {
            self.answer = Some(answer);
            return Err(refused(DecodeRefused::NoLease));
        };
        let lists = match &request.lists {
            WorkerLists::Pair(lists) | WorkerLists::Encode(EncodeLists { pair: lists, .. }) => {
                Some(lists)
            }
            WorkerLists::None | WorkerLists::Single(_) => None,
        };
        // A controller's own word that it placed nobody: its shed or queue.
        let unpicked = match &answer {
            DecodeAnswer::Kept(Some(decision)) => picked(decision).err(),
            _ => None,
        };
        let link = self.over.as_ref().map(|(link, _)| link);
        let mut taken = None;
        let placed = held.decode_answered(answer, Instant::now(), gave_up, |target| {
            let holds = |lists| decode_holds(objects, link, request, lists, worker, target);
            taken = lists.and_then(holds);
            taken.is_some()
        });
        match (placed.map_err(refused)?, taken) {
            (true, Some(taken)) => Ok((Arc::clone(decode.insert(taken)), None)),
            _ => Err(unpicked.unwrap_or(Unplaced::NoWorkers)),
        }
    }
}
