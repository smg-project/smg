//! A host's link to its controller. The session takes lifecycle reports and
//! one decide stream carries the host's concurrent asks. A watch opens on
//! the same channel in a stream of its own.

use std::{
    borrow::Borrow,
    collections::{hash_map::Entry, VecDeque},
    hash::{Hash, Hasher},
    mem,
    ops::Deref,
    pin::pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

use parking_lot::{Mutex, MutexGuard};
use prost::{length_delimiter_len, Message as _};
use rustc_hash::{FxHashMap, FxHashSet};
use tokio::{
    sync::{mpsc, oneshot, watch, Mutex as AsyncMutex},
    task::JoinHandle,
    time::{timeout_at, Instant},
};
use tokio_stream::{
    iter,
    wrappers::{ReceiverStream, UnboundedReceiverStream},
    Stream, StreamExt,
};
use tonic::{transport::Endpoint, Code, Status};
use tracing::warn;

use super::{
    dial_leader, fit, hello, kept_alive, numbered, reads_demands, reads_names, Answer, Decide,
    Error, Session, Stub, VetoRefused, Watch, ANSWER_WAIT,
};
use crate::{
    engine::{
        decision::MAX_TARGETS,
        in_process::Waiter,
        view::{Phase, WorkerId},
    },
    service::{
        proto::{
            busy, controller_frame, decide_answer, decision, gateway_frame, gateway_veto, released,
            Busy, ControllerFrame, DecideAnswer, DecideRequest, Decision, Demands, EncodePlaced,
            GatewayFrame, GatewayVeto, HelloPage, Lease, LeaseAssertion, Pin, Released, Side,
            SpecAck, SpecPush, VetoAssertion, WatchWorkersRequest, Welcome,
        },
        protocol::{
            frame_ranges::{self, Refusal, HELLO_LEASES, MAX_FRAME, MAX_REQUEST_ID, VETOES_MAX},
            gateway_id, PAGED_FROM, PAGE_NAMED,
        },
    },
    store::GatewayId,
    tracking::lease::{DISPATCH_TTL, REMEMBERED_FOR},
};

/// About six seconds at ten thousand reports a second, and about three
/// where tells hold the half of the queue they may take ([`Link::tell`]).
const FRAME_QUEUE: usize = 65_536;

/// The reports that wait for a session at most: half of what a session's
/// queue holds, so the next session takes the line whole and keeps room
/// for the reports made while it sends it.
const LINE: usize = FRAME_QUEUE / 2;

/// The ids a link keeps for the word of an ask sent again at most
/// ([`Link::ask`]).
const UNANSWERED: usize = 4_096;

/// The longest request id the link keeps in place, in bytes ([`Id`]). A
/// UUID in text fits under a prefix of twelve bytes.
const ID_KEPT: usize = 48;

/// The leases one page lists at most. A page is held to a frame's bound as
/// encoded too ([`MAX_FRAME`]): a request's id can take 256 bytes of its
/// lease's entry.
const PAGE_LEASES: usize = 512;

/// The room a page keeps for one more lease: an entry at its longest as
/// encoded, and the frame around the page. A request's id takes 256 bytes
/// of an entry. Every other field of the entry, its worker's key among
/// them, and of the frame takes under 170 together.
const ENTRY_MAX: usize = MAX_REQUEST_ID + 170;

/// How far apart two readings of the end of one open window of a circuit
/// breaker lie at the most: the worker crate's breaker counts its window in
/// whole milliseconds, on a clock of its own. A window's veto said again
/// inside this much of the end the link holds is that window's own, and
/// one frame says it ([`Link::veto_window`]).
const WINDOW_GRAIN: Duration = Duration::from_millis(2);

/// The kinds of a gateway's veto, as the contract names them: each is a
/// key of the link's table beside its worker. A worker is vetoed for the
/// gateway while one kind stands, so a read of whether a worker is vetoed
/// asks each. A case holds the list to the contract's kinds.
const VETO_KINDS: [gateway_veto::Kind; 2] =
    [gateway_veto::Kind::Breaker, gateway_veto::Kind::Liveness];

/// The pins one page lists at most. A pin takes 41 bytes of a page at its
/// longest as encoded: three fixed numbers, two short ones, no model, and
/// its entry's tag and length.
const PAGE_PINS: usize = 1_024;

/// The keys one generation of the link's pins holds at most ([`Pins`]):
/// its two generations hold what a hello counts.
const PIN_GENERATION: usize = HELLO_LEASES as usize / 2;

/// The turns a link keeps of tickets nobody waits on yet, at most
/// ([`State::turn`]), and the tickets it remembers that it let go
/// ([`Link::lets_go`]).
const TURNS: usize = 1_024;

/// The workers one generation of the keys of those that left holds at most
/// ([`Keys`]): as many keys as a store files as gone.
const KEYS_LEFT: usize = 4_096;

/// A stream's clean end, as the message of the `OK` status the link keeps
/// of it ([`Link::ended`]).
const SESSION_ENDED: &str = "the session ended";
const DECIDE_ENDED: &str = "the decide stream ended";

/// A host's session and one decide stream, shared by its requests.
///
/// A link is dialed again in place ([`Link::redial`]): its next session
/// opens in the state its clones share. A request in flight holds a clone,
/// so what it reports rides the session that stands when it reports,
/// whichever session its decision came over. A report made while no
/// session stands waits for the next one ([`Link::queue_frame`]).
///
/// A controller can push its policy document over the session
/// ([`Link::spec_pushes`]). The link's holder applies a push to its own
/// engine and answers it ([`Link::spec_ack`]). Every hello of the link
/// states the generation the holder took last.
///
/// A host says its vetoes of workers through the link ([`Link::veto`]).
/// The link keeps the ones that stand, and every hello lists them whole.
/// A host can leave the vetoes of its circuit breakers to the crate
/// ([`Link::say_breaker_vetoes`]): a veto of that kind then ends with its
/// session, and no later hello lists it.
///
/// The link keeps each lease its asks were answered, from the answer its
/// asker took to the report of the lease's end: a single's, and each side
/// of a pair's to that side's own end. A decode that no call issued and
/// no dispatch booked has no end of its own: it leaves with its prefill.
/// A hello to a controller that reads pages counts those sides, and its
/// pages list them ([`Link::redial`]): a controller that took the lead
/// holds none of them otherwise.
///
/// The link keeps a session's pin too: the worker each keyed request, or
/// keyed side of a pair, was last sent to, and when, for the keys it sent
/// last. The pages list them behind the leases, so a controller that took
/// the lead places the session's next request where its last one went.
/// Where an encode request's items went is in no page.
#[derive(Clone, Debug)]
pub struct Link {
    shared: Arc<Shared>,
}

/// Why an ask has no usable decision from the controller. The host can
/// decide the request itself.
#[derive(Debug)]
#[non_exhaustive]
pub enum DecisionUnavailable {
    /// The stream holds no credit. Nothing was sent.
    NoCredit,
    /// The controller's reason for leaving the request to the host and the
    /// wait it names.
    Busy(Busy),
    /// No answer inside the budget. The link releases a decision that arrives
    /// later, and the ask's id stays taken until then.
    Late,
    /// An ask under this id is in flight already, or one that left has its
    /// answer still due. Nothing was sent.
    InFlight,
    /// No session stands, or the request queue closed. [`Link::ended`]
    /// tells why the last session ended.
    Ended,
    /// The request could not be sent, or a handle could not read the
    /// decision it got back. An unread decision's leases are released as late.
    Unsent(Error),
}

/// The documents a controller pushes over a link, as the link's holder
/// reads them ([`Link::spec_pushes`]).
#[derive(Debug)]
pub struct SpecPushes {
    last: watch::Receiver<Option<Arc<SpecPush>>>,
}

impl SpecPushes {
    /// Waits for a push this reader has not read, and answers the last one
    /// the link read: a later push replaces an earlier one unread. None
    /// once the link's last clone is gone.
    pub async fn next(&mut self) -> Option<Arc<SpecPush>> {
        loop {
            self.last.changed().await.ok()?;
            if let Some(push) = self.last.borrow_and_update().clone() {
                return Some(push);
            }
        }
    }
}

impl Link {
    /// Dials the endpoint, asks who leads, opens the session and one decide
    /// stream, and starts their readers on the calling runtime.
    ///
    /// The link sets its own keepalive on the endpoint, over any the caller
    /// set: a ping every [`KEEPALIVE`](super::KEEPALIVE), idle or not, and
    /// [`ANSWER_WAIT`] for its answer. The link's readers wait with no
    /// bound of their own, as a watch does, so the keepalive is what ends
    /// a session whose controller went silent.
    pub async fn connect(endpoint: Endpoint, gateway_id: &str) -> Result<Self, Error> {
        let link = Self::idle();
        link.redial(endpoint, gateway_id).await?;
        Ok(link)
    }

    /// A link that never had a session, for a holder that shares it ahead
    /// of its first dial ([`Self::redial`]). Until a session stands an ask
    /// answers [`DecisionUnavailable::Ended`] and a report waits in the
    /// line ([`Self::queue_frame`]).
    pub(crate) fn idle() -> Self {
        Self {
            shared: Shared::new(),
        }
    }

    /// Opens the link's next session at `endpoint`, as [`Self::connect`]
    /// opened its first, in the state the link's clones share. The reports
    /// that waited for a session are sent first, in their order
    /// ([`Self::queue_frame`]).
    ///
    /// A controller keeps a gateway's leases while it holds the gateway
    /// present: through its sessions, and one grace period past the last
    /// one's end as the controller read it. The gateway's next session
    /// works on them. So a request that outlasts its session still reports
    /// its dispatch and its end where the controller reads them.
    ///
    /// A replica that took the lead holds none of them. Where the replica's
    /// `Leader` answer offers protocol 3, the hello counts the leases the
    /// link holds, a pair's as its two sides, and its pages list them, so
    /// that replica holds each from its welcome on. A controller that refuses the pages
    /// by name is sent none by the next hello: by `UNIMPLEMENTED` or
    /// `INVALID_ARGUMENT` in words that begin `HelloPage`, ahead of its
    /// welcome or, where it reads no page, behind it. No other end does
    /// so: not a refusal that names no page, behind the pages or behind
    /// the welcome, and not the word that the replica does not lead.
    /// The hello behind the next welcome pages again. A lease no dispatch
    /// was reported of is listed until 120 seconds past its dispatch
    /// deadline, and a dispatched one until the report of its end. A
    /// pair's decode is listed while its prefill is, whatever its age.
    ///
    /// A session that still stands is let go once the dial and its `Leader`
    /// ask have answered, ahead of the next session's welcome
    /// ([`Error::Redialed`]): the controller lets it go at the next
    /// session's hello. Two dials at once open their sessions one after
    /// the other, so the session the controller keeps is the one the link
    /// keeps. A dial dropped ahead of its session's start lets that
    /// session go.
    ///
    /// # Errors
    ///
    /// What the dial, the `Leader` ask, the session's open or the decide
    /// stream's open failed with. [`Error::FrameQueueFull`] where a veto
    /// said ahead of the session's welcome let the session go
    /// ([`Self::veto`]). The link holds no new session then, and the
    /// reports that waited still wait.
    pub async fn redial(&self, endpoint: Endpoint, gateway_id: &str) -> Result<(), Error> {
        let shared = &self.shared;
        // One open at a time: a later dial's hello leaves after an earlier
        // one's welcome, so the controller and the link keep the same
        // session.
        let _turn = shared.dialing.lock().await;
        let endpoint = kept_alive(endpoint);
        let (mut stub, floor, offered) =
            dial_leader(endpoint.connect(), gateway_id, ANSWER_WAIT).await?;
        let (report, reports) = mpsc::channel(FRAME_QUEUE);
        let (request, requests) = mpsc::unbounded_channel();
        // Dropped ahead of the session's start, by an open that failed or
        // by a caller that left, the seat lets its session go.
        let (seat, floor) = shared.seat(stub.clone(), floor, report, request);
        let session = seat.session;
        let first = shared.hello(gateway_id, floor, offered);
        let frames = shared.session_frames(session, first, reports);
        // A controller that refuses the pages ahead of its welcome is sent
        // none by the next hello.
        let (controller, welcome, term) = Session::welcomed(&mut stub, frames, floor, ANSWER_WAIT)
            .await
            .inspect_err(|why| shared.state.lock().refused(why))?;
        let requests = shared.decide_requests(session, requests);
        let decisions = Decide::opened(&mut stub, requests, ANSWER_WAIT).await?;
        match shared.start(session, welcome, term, controller, decisions) {
            Some(_) => Ok(()),
            None => Err(shared.unstarted(session)),
        }
    }

    /// The welcome of the session that stands, or of the last one. A link
    /// that never had a session answers a welcome that states nothing:
    /// every field reads zero, its protocol among them.
    pub fn welcome(&self) -> Arc<Welcome> {
        Arc::clone(&self.shared.state.lock().welcome)
    }

    /// Whether a frame asked over this link states the later decode its
    /// request states (`DecideRequest.decode_later`); `later` is the
    /// request's own word. The two words of a later decode are older than
    /// protocol 2, and a controller older than that version may predate
    /// them. So the frame states the word over a session whose welcome
    /// chose protocol 2 or a later version the hello offered. The request's
    /// word is read first: a request that states no later decode takes no
    /// lock of the link here.
    ///
    /// The session can change between this read and the send, and the link
    /// tests no word of a later decode under the lock its frame is queued
    /// under. It need not. A controller that predates the word issues both
    /// sides, and the answer is read for either shape.
    pub(crate) fn states_later(&self, later: bool) -> bool {
        later && reads_demands(self.shared.state.lock().welcome.protocol)
    }

    /// Whether a session and its decide stream stand.
    pub fn stands(&self) -> bool {
        self.shared.stands()
    }

    /// Why the last session ended, and none while one stands. None too
    /// where the link never had a session: a dial that fails writes no
    /// cause. The first cause is kept, including the whole status of the
    /// session or decide stream. A clean end reads as an `OK` status that
    /// names the stream. A frame below the term floor, a replica that
    /// stopped leading, an empty answer, a full report queue, a turn the
    /// link has no room to keep or the link's next dial
    /// ([`Error::Redialed`]) can also end a session.
    pub fn ended(&self) -> Option<Arc<Error>> {
        self.shared.state.lock().ended.clone()
    }

    /// Waits for the end of the session that stands, or of one whose
    /// welcome has not come. Returns at once where there is neither.
    pub async fn closed(&self) {
        let mut stopped = self.shared.state.lock().stopped.clone();
        let _ = stopped.changed().await;
    }

    /// The reports the line dropped at its bound, each the oldest of a
    /// full line ([`Self::queue_frame`]).
    pub fn frames_dropped(&self) -> usize {
        self.shared.state.lock().dropped
    }

    /// The documents the controller pushes over this link, for its holder.
    /// The reader's first read answers the last push the link read, where
    /// one came ahead of it. The welcome states the generation that stands
    /// at the controller ([`Self::welcome`]).
    pub fn spec_pushes(&self) -> SpecPushes {
        let mut last = self.shared.spec.subscribe();
        if last.borrow().is_some() {
            last.mark_changed();
        }
        SpecPushes { last }
    }

    /// Answers the push of `generation`: taken, or refused with why. A
    /// generation the holder took is the one every later hello of the link
    /// states. A refused one changes nothing.
    ///
    /// The answer rides the session that stands. With no session it is not
    /// sent and does not wait, also while a dial waits for its welcome: the
    /// next hello built states what the holder runs, and the controller
    /// pushes its document behind that hello's welcome, whatever the hello
    /// states. So the holder can read a push of the generation it already
    /// runs. An answer that meets a full queue ends the session, as a
    /// report does.
    pub fn spec_ack(&self, generation: u64, taken: Result<(), String>) {
        self.shared.spec_ack(generation, taken);
    }

    /// Opens a watch of the controller's workers on the link's channel,
    /// within [`ANSWER_WAIT`]. The watch has its own stream, so the session
    /// and asks can proceed while it waits.
    ///
    /// The watch can outlive the session. Wait for [`Self::closed`]
    /// alongside [`Watch::next`] to stop following it when the session
    /// ends.
    ///
    /// # Errors
    ///
    /// [`Error::LinkEnded`] where no session stands: a session lets its
    /// channel go at its end, and nothing is dialed. Otherwise what the
    /// open answers.
    pub async fn watch_workers(&self, request: WatchWorkersRequest) -> Result<Watch, Error> {
        let stub = self
            .shared
            .state
            .lock()
            .open
            .as_ref()
            .map(|open| open.stub.clone());
        let Some(mut stub) = stub else {
            return Err(Error::LinkEnded);
        };
        Watch::open(&mut stub, request, ANSWER_WAIT).await
    }

    /// The highest term an answer carried.
    pub fn term_floor(&self) -> u64 {
        self.shared.state.lock().floor
    }

    /// The block hashes the link cut from the tails of the asks it queued,
    /// each cut to fit its ask in a frame: the count the contract has a
    /// sender keep on its own side.
    pub fn hashes_cut(&self) -> usize {
        self.shared.state.lock().cut
    }

    /// Sends one ask if the stream holds credit and waits up to `budget`
    /// for its answer. A budget past the clock's range waits with no bound.
    /// The answer is the controller's decision and, beside a pick of a
    /// request that stated encode items (`DecideRequest.encode`), where
    /// its items go (`DecideAnswer.encode`).
    ///
    /// An id stays taken until its ask's answer arrives, also where the
    /// asker left or its budget ended. An ask under it in that time is
    /// [`DecisionUnavailable::InFlight`], so no ask takes an answer made for an
    /// earlier one.
    ///
    /// **A lease the link keeps.** The link keeps the lease of an answer
    /// its asker took until the report of its end, a pair's a side at a
    /// time ([`Self::queue_frame`]): the pages of its hellos list it
    /// ([`Self::redial`]). So a host that does not dispatch the request
    /// reports the lease released. An entry with no dispatch and no end
    /// reported leaves at the first hello 120 seconds past its dispatch
    /// deadline, and stays until that hello.
    ///
    /// **An ask sent again.** A session's end can leave an ask with no
    /// answer read: its asker read [`DecisionUnavailable::Ended`], or left
    /// ahead of the answer. The link keeps that id, and the next ask it
    /// sends under it says so (`DecideRequest.again`), once: the controller
    /// then ends what the unread answer issued. An ask whose answer the
    /// link delivered, or released as late, leaves no such id, and no ask
    /// says the word over the session that carried the first one. The
    /// link keeps 4,096 such ids at most and drops the ones it kept first
    /// for new ones: an ask under a dropped id goes without the word, and its
    /// earlier lease waits out its dispatch deadline, as every such lease
    /// did before the word. A word the caller's own frame states is left
    /// as it is.
    ///
    /// The word is spent with the frame that says it. Where the controller
    /// answers that frame busy before a decider takes it (no credit, a
    /// full queue, a budget of zero), the word ends nothing and the link
    /// keeps the id no longer: the earlier lease waits out its dispatch
    /// deadline. The word is two bytes of its frame, and the frame is
    /// fitted to the call's size with them: where they take it over the
    /// size it loses a block hash, counted with its cut
    /// ([`Self::hashes_cut`]). With no hash to cut the ask is
    /// [`DecisionUnavailable::Unsent`], and its id keeps the word.
    ///
    /// The word reads the id alone, whatever else the frame carries.
    /// Beside `decode_of` the controller reads it for the one side that
    /// field names. An id a decode call's frame left marks a first frame
    /// too: the word there ends the side the unread call issued, and
    /// leaves the prefill. Two requests a host sends under one id read as
    /// one request: a word one of them left can end the other's lease
    /// while that lease waits for its dispatch.
    ///
    /// A request the controller's check refuses is refused here, by the
    /// same check, and nothing is sent: a frame out of its ranges ends the
    /// stream it is sent on, and the link's stream is every caller's.
    ///
    /// A request that states a hard demand (`DecideRequest.demands`) is
    /// sent only over a session whose welcome chose protocol 2 or later.
    /// Over any other it is refused here by `demands`, and nothing is
    /// sent. A controller older than protocol 2 reads no demand, and would
    /// decide the request among the workers its demand rules out.
    ///
    /// A request that names a decode call's lease
    /// (`DecideRequest.decode_of`) is sent over such a session alone too,
    /// and refused over any other by `decode_of`. A controller of protocol
    /// 1 may predate the word, and would decide the frame as a new pair's.
    ///
    /// A request that names its profile (`DecideRequest.named_profile`) is
    /// sent with the name over a session whose welcome chose protocol 3 or
    /// later. Over any other the name leaves the frame: such a controller
    /// reads none, and decides the request by its binding's profile. A
    /// name of more than 256 bytes is refused here by `named_profile`,
    /// over a session of any protocol, and nothing is sent.
    pub async fn ask(
        &self,
        request: DecideRequest,
        budget: Duration,
    ) -> Result<(Decision, Option<EncodePlaced>), DecisionUnavailable> {
        self.ask_cut(request, 0, budget).await
    }

    /// [`Self::ask`] for a request whose maker left `left_out` block hashes
    /// out of it already. They are counted with the frame's own cut once
    /// the ask is queued ([`Self::hashes_cut`]).
    pub(crate) async fn ask_cut(
        &self,
        mut request: DecideRequest,
        left_out: usize,
        budget: Duration,
    ) -> Result<(Decision, Option<EncodePlaced>), DecisionUnavailable> {
        let cut = match fit(&mut request).and_then(|cut| in_range(&request).map(|()| cut)) {
            Ok(cut) => cut,
            Err(_) if !self.stands() => return Err(DecisionUnavailable::Ended),
            Err(error) => return Err(DecisionUnavailable::Unsent(error)),
        };
        let deadline = Instant::now().checked_add(budget);
        let pending = self.shared.begin(request, deadline, cut + left_out)?;
        if budget.is_zero() {
            return Err(DecisionUnavailable::Late);
        }
        match pending.wait().await? {
            Answer::Decision(decision, encode) => Ok((decision, encode)),
            Answer::Busy(busy) => Err(DecisionUnavailable::Busy(busy)),
        }
    }

    /// [`Self::ask_cut`] for an ask whose answer its asker may take behind
    /// `budget`. The ask is registered for `keep`, the time its frame
    /// states, and waited for `budget`. With no answer by then the asker
    /// has not left: the call answers [`DecisionUnavailable::Late`], and
    /// writes its record of the ask to `kept` ([`Kept`]). An answer that
    /// comes inside `keep` is delivered to that record, and one behind it
    /// is released as late, as behind any ask's time. Every other cause
    /// writes no record: no ask is out for it.
    pub(crate) async fn ask_keeping(
        &self,
        mut request: DecideRequest,
        left_out: usize,
        (budget, keep): (Duration, Duration),
        kept: &mut Option<Kept>,
    ) -> Result<(Decision, Option<EncodePlaced>), DecisionUnavailable> {
        let cut = match fit(&mut request).and_then(|cut| in_range(&request).map(|()| cut)) {
            Ok(cut) => cut,
            Err(_) if !self.stands() => return Err(DecisionUnavailable::Ended),
            Err(error) => return Err(DecisionUnavailable::Unsent(error)),
        };
        let now = Instant::now();
        let (registered, cut) = (now.checked_add(keep), cut + left_out);
        let (session, id, answer) = self.shared.queued(request, registered, cut)?;
        // The asker does not leave at `budget`: its record holds the
        // link's state by count and outlives this wait, which reads the
        // record's end by reference.
        let mut pending = Pending {
            shared: Arc::clone(&self.shared),
            session,
            id,
            deadline: registered,
            answer,
        };
        let end = &mut pending.answer;
        let answer = match now.checked_add(budget) {
            Some(at) => timeout_at(at, end).await,
            None => Ok(end.await),
        };
        match answer {
            Ok(Ok(Answer::Decision(decision, encode))) => Ok((decision, encode)),
            Ok(Ok(Answer::Busy(busy))) => Err(DecisionUnavailable::Busy(busy)),
            Ok(Err(_)) => Err(DecisionUnavailable::Ended),
            Err(_) => {
                *kept = Some(Kept(pending));
                Err(DecisionUnavailable::Late)
            }
        }
    }

    /// Queues a report for the session that stands, without waiting for
    /// room. With no session to take it the report waits in the link's
    /// line, and the next session sends the line first, in its order.
    ///
    /// The line is bounded by its length alone: half of what a session's
    /// queue holds. Past that it drops its oldest report for a new one
    /// and counts it ([`Self::frames_dropped`]). The link drops no report
    /// by its age. Whether the controller still holds a lease is the
    /// controller's to know, and a report of a lease it let go is no error
    /// there.
    ///
    /// A completion that waited past the grace period the last welcome
    /// told is said as a release with the reason `EXPIRED`. Its lease
    /// ends, and its outcome is not said: the controller would read it as
    /// one of the instant it arrives.
    ///
    /// A full queue ends the session: it took no report for as long as its
    /// queue covers. The report that met it waits for the next session,
    /// and the reports the queue held are lost with it.
    ///
    /// A veto is no report, and [`Self::veto`] is its door. A veto frame
    /// handed here is in no hello's list, so the link's next hello lifts
    /// it.
    pub fn queue_frame(&self, frame: gateway_frame::Frame) {
        self.shared.report(frame);
    }

    /// Tells the controller the end of a request its host placed itself:
    /// a completion under the host's own id, of no lease the controller
    /// holds. A tell is best effort and no report: it gives way to the
    /// leases' reports in everything. It is handed to the session that
    /// stands, and only where that session's queue holds less than half
    /// its bound. Else it is dropped: with no session, with a queue at half
    /// or more, and with a queue whose stream is gone. A tell never waits
    /// in the line, never ends a session and never pushes a report out: the
    /// reports keep the other half of the queue. A dropped tell is counted
    /// nowhere.
    pub(crate) fn tell(&self, frame: gateway_frame::Frame) {
        self.shared.tell(frame);
    }

    /// Says the host's veto of `kind` on `worker` for `standing` from this
    /// call, about 71 minutes at most, and lifts it where `standing` is
    /// zero. Each kind of a worker stands and lifts apart.
    ///
    /// The link keeps the end of every veto that stands, and each hello of
    /// the link lists them whole with the time each has left. So a
    /// controller holds them behind every dial, a new leader among them,
    /// with no call of the host's. A veto the list leaves out is lifted
    /// there.
    ///
    /// The veto rides the session that stands, or the one whose welcome
    /// has not come: its frame leaves behind that session's hello. With
    /// neither, nothing is sent and nothing waits, and the next hello lists
    /// the veto: a frame's time counts from its arrival, so one that waited
    /// would stand too long. A lift is sent whether or not the link kept
    /// the veto. A full queue ends the session, as it does under a report,
    /// and the next hello lists what stands. A session whose welcome has
    /// not come is let go sooner, where a veto would take of the room its
    /// queue keeps for the reports that waited: its dial then fails with
    /// [`Error::FrameQueueFull`].
    ///
    /// A longer `standing` is said, and kept, as the most the frame's field
    /// holds, so the link and the controller keep one end. One under a
    /// microsecond is said as one microsecond: zero alone lifts. A veto
    /// said again stands until the later call's end.
    ///
    /// **What the controller keeps can differ.** It counts a veto's time
    /// from its frame's arrival. It keeps no veto on a worker it holds no
    /// row for, and nothing of the link says that veto again when the row
    /// comes: its next hello lists it, and no frame ahead of that. A host
    /// that follows the controller's workers says its veto again when its
    /// watch tells the worker. A veto the link took can also end the
    /// session at the controller's own count of them, and the next hello
    /// is inside the bound.
    ///
    /// A host that turned the saying of its breaker vetoes on leaves the
    /// breaker's kind to the crate ([`Self::say_breaker_vetoes`]): a veto
    /// of that kind said here and the crate's own move each other's end.
    /// A link keeper lifts a veto of that kind too, one said here among
    /// them: behind an event it lays of the worker, where that worker's
    /// breaker lets a request through.
    /// Each stands for one session then: the one that takes its frame.
    /// The link's next session is seated with neither and its hello lists
    /// neither, so one said here with no session standing and none seated
    /// reaches no controller.
    ///
    /// # Errors
    ///
    /// [`VetoRefused::NoKind`] for the kind that is none.
    /// [`VetoRefused::Full`] where the link holds as many vetoes that stand
    /// as a controller keeps for one gateway, and this one is of a worker
    /// and kind it does not hold: a hello that listed one more would be
    /// refused, and the link would open no session. A veto of a kind that
    /// stands, and a lift, are never refused so.
    pub fn veto(
        &self,
        worker: WorkerId,
        kind: gateway_veto::Kind,
        standing: Duration,
    ) -> Result<(), VetoRefused> {
        self.shared.veto(worker, kind, standing, None)
    }

    /// Turns on the saying of the host's breaker vetoes over this link,
    /// for every clone of it and for good. A link that was not told says
    /// none, and no call turns the saying off.
    ///
    /// From this call the second half of the host's asked call says a veto
    /// where it passes a controller's target over for the host's own
    /// circuit breaker ([`Asked::place`](crate::engine::Asked::place)): the
    /// worker is ready by its status, and the breaker of the host's own
    /// object refuses it. That is what a host alone knows of a worker at
    /// the instant of a send. The veto is of the breaker's kind and stands
    /// for what is left of the breaker's open window. So the controller
    /// answers the host that worker no more while the veto stands, and it
    /// answers every other host as before.
    ///
    /// The veto is said only where another worker stands for the host. A
    /// controller sheds a request all of whose workers its host vetoed,
    /// and that shed is the request's answer. So the list the target was
    /// found in must hold another worker that the controller can still
    /// answer this host. That worker is ready by its status, this host
    /// dials it, it states every wire the refused worker states, and it
    /// bears no veto of any kind of this link. A worker that names more
    /// than one model is held to that among each such model's workers of
    /// its role, as the holder's registry lists them. A worker the veto
    /// would leave alone says nothing: the controller answers it on, and
    /// the host passes it over as a host that says no veto does.
    ///
    /// The lists are read as they stand at the pass-over, and the link's
    /// own vetoes again under the lock that writes this one. A list can
    /// still go empty while the veto stands: its other workers leave,
    /// turn not ready, go behind the controller's own breaker, or come
    /// under a veto the host says itself. The controller then sheds the
    /// host's requests of that list until the veto ends.
    ///
    /// The veto ends by its length or with its session. A host whose link
    /// keeper follows the controller's workers takes it back sooner
    /// ([`LinkKeeper`](crate::service::worker_follower::LinkKeeper)). A
    /// worker's status that the watch tells is laid on the host's object,
    /// and a status that turns ready puts an open breaker on trial ahead
    /// of its window. Behind each event of a worker it lays, and behind a
    /// snapshot, the keeper lifts the veto of a worker whose breaker lets
    /// a request through again. The lift follows the breaker and not the
    /// status: a lay that leaves the breaker open says nothing. A breaker
    /// that lets requests through with nothing told of its worker, as one
    /// its host closes by hand, leaves the veto standing to the window's
    /// end.
    /// Until then the controller sheds a request that the refused worker
    /// alone can take, by a demand its frame states or by the labels of
    /// its binding, where the host's own engine would place it.
    ///
    /// One frame is said a window in one session, however many targets it
    /// refuses. A target passed over for its status or for an object that
    /// left says nothing. Neither does one the route's rule refuses while
    /// its breaker lets it through: the rule is asked of a ready worker
    /// alone, so a worker both refuse says the veto. Nor does a worker
    /// whose object is not the worker crate's own: it states no window.
    ///
    /// A veto is judged and said under one session. The crate counts the
    /// workers a veto leaves the host by the welcome of the session that
    /// stands, and says the veto on that session alone. A link dialed
    /// again meanwhile says nothing: its next welcome can name another
    /// gateway, which dials other workers. So a veto of the breaker's
    /// kind ends at the link with its session. The next session is seated
    /// with none and its hello lists none. That lifts each at the
    /// controller for the gateway the next welcome names: under another
    /// name the controller keeps the old name's until they end, or until
    /// that name's grace period ends with no new hello. A window
    /// still open says its veto again at its next target passed over,
    /// counted by the welcome that stands then.
    ///
    /// A host that turns the saying on leaves the breaker's kind to the
    /// crate. A veto of that kind it says itself ([`Self::veto`]) is moved
    /// by the crate's next one where that one ends later. Its lift lifts
    /// the crate's, the keeper's lift lifts its own, and it ends with its
    /// session as the crate's does. The liveness kind stays the host's
    /// own, and every hello lists it.
    pub fn say_breaker_vetoes(&self) {
        self.shared.says_breaker.store(true, Ordering::Relaxed);
    }

    /// Whether the host turned the saying of its breaker vetoes on
    /// ([`Self::say_breaker_vetoes`]): one relaxed load, and no lock.
    pub(crate) fn says_breaker_vetoes(&self) -> bool {
        self.shared.says_breaker.load(Ordering::Relaxed)
    }

    /// Says the host's veto of the breaker's kind on `worker` for `left`,
    /// what is left of the open window of the host's own breaker, once a
    /// window ([`Self::say_breaker_vetoes`]). Nothing is said where the
    /// link holds a veto of that kind on that worker to the same end or a
    /// later one. Two readings of one window's end lie inside
    /// [`WINDOW_GRAIN`] of each other, and count as one end. Else the veto
    /// is said as [`Self::veto`] says one. A link that holds as many
    /// vetoes as a controller keeps says nothing more.
    ///
    /// `beside` are the workers its caller found the veto to leave the
    /// host. The veto is said only while the link holds no veto of any
    /// kind on any of them, tested under the lock that writes it. So of
    /// two sayings at one instant, each beside the other's worker, one is
    /// said.
    ///
    /// `session` is the session its caller found them under
    /// ([`Self::standing_session`]): its welcome names the gateway they
    /// were counted for. The veto is said only while that session stands,
    /// tested under the same lock. A session seated since takes none of
    /// it, ahead of its welcome or behind it, and the link keeps none.
    pub(crate) fn veto_window(
        &self,
        worker: WorkerId,
        left: Duration,
        beside: &[WorkerId],
        session: u64,
    ) {
        let breaker = gateway_veto::Kind::Breaker;
        // A full table refuses the veto: the worker is passed over as it
        // was, and its window's next target says the veto again.
        let _ = self
            .shared
            .veto(worker, breaker, left, Some((beside, session)));
    }

    /// Whether the link holds a veto on `worker` whose end has not passed,
    /// of any kind: one the crate said of a breaker's window
    /// ([`Self::veto_window`]), or one the host said itself, of either
    /// kind ([`Self::veto`]). A worker is vetoed for the gateway while one
    /// kind stands, and the controller answers the host no such worker.
    /// One lock and one lookup a kind, asked where a target is passed over.
    pub(crate) fn vetoed(&self, worker: WorkerId) -> bool {
        self.shared.state.lock().vetoed(worker, Instant::now())
    }

    /// The store's key of the gateway this link is at its controller
    /// ([`gateway_id`]): what the controller keys it by, and names for a
    /// worker this gateway alone dials. It is the key of the subject the
    /// link's welcome echoes: the welcome of the session that stands, or
    /// of the last one ([`Self::welcome`]). `None` where that welcome
    /// echoes no principal, or one with no subject. A link that never had
    /// a session reads so.
    ///
    /// The link keeps no key. It reads the welcome under its lock where
    /// it is asked: where a target is passed over, and where a watch
    /// opens on the link (`Watcher::open_on`). So the two read one
    /// filter. Nothing a dial states makes the key, and a dial that fails
    /// moves none.
    pub(crate) fn gateway(&self) -> Option<GatewayId> {
        self.shared.state.lock().gateway()
    }

    /// The session that stands, by its number, beside the key of the
    /// gateway this link is under it ([`Self::gateway`]): one lock reads
    /// both. A veto the crate says is counted by that key and said under
    /// that session ([`Self::veto_window`]). `None` while no session
    /// stands. From a session's end to the next one's welcome the link
    /// keeps the welcome of the last one, and nothing is counted by it.
    pub(crate) fn standing_session(&self) -> Option<(u64, Option<GatewayId>)> {
        let state = self.shared.state.lock();
        let stands = state.open.is_some();
        stands.then(|| (state.session, state.gateway()))
    }

    /// The workers the link holds a veto of the breaker's kind on whose
    /// end has not passed. A veto of the other kind names none here. The
    /// follower of the controller's workers asks it behind an event it
    /// lays, to lift the veto of a worker whose breaker lets a request
    /// through again ([`Self::say_breaker_vetoes`]). One lock and one walk
    /// of the link's vetoes. A link that holds none builds no list.
    pub(crate) fn breaker_vetoes(&self) -> Vec<WorkerId> {
        let now = Instant::now();
        let state = self.shared.state.lock();
        let stands = |(&(worker, kind), end): (&(WorkerId, gateway_veto::Kind), &Instant)| {
            (kind == gateway_veto::Kind::Breaker && *end > now).then_some(worker)
        };
        state.vetoes.iter().filter_map(stands).collect()
    }

    /// Files `waiter` for the ticket of number `id`, which an answer of
    /// the link's controller queued a request under: the session's reader
    /// tells it the ticket's turn, and a session that stands tells it to
    /// ask again ([`State::asks_again`]). A turn the link kept for the
    /// ticket is told here ([`State::turn`]): the answer was still on the
    /// other stream, or the waiter before this one had ended. So is the
    /// word of a session that stood while that waiter had ended. A waiter
    /// filed again under its number takes the place of the one before.
    pub(crate) fn holds(&self, id: u64, waiter: &Arc<Waiter>) {
        let mut state = self.shared.state.lock();
        let early = state.turned.iter().position(|(told, _)| *told == id);
        if let Some(early) = early {
            state.turned.swap_remove(early);
        }
        let filed = Filed {
            waiter: Arc::clone(waiter),
            turned: false,
        };
        let before = state.tickets.insert(id, filed);
        if early.is_some() || before.is_some_and(|before| before.turned) {
            waiter.turned();
        }
    }

    /// The ticket of number `id` ended at its host, filed here or given
    /// up ahead of that: the reader tells no turn of it from here, and a
    /// turn kept for it goes. The link remembers the [`TURNS`] tickets it
    /// let go last, and keeps no turn told of one ([`State::turn`]): such
    /// a turn crossed the word that ended its ticket.
    pub(crate) fn lets_go(&self, id: u64) {
        self.shared.lets_go(id);
    }

    /// The ticket of number `id` ended at its host, and no controller
    /// minted that number: the waiter filed under it goes, and the link
    /// remembers nothing of the ticket. No controller tells a turn of
    /// such a ticket, so no turn crosses its end. The tickets the link
    /// remembers as let go are those of its controller
    /// ([`Self::lets_go`]), and this one takes no place among them.
    pub(crate) fn forgets(&self, id: u64) {
        self.shared.state.lock().tickets.remove(&id);
    }

    /// The keeper's word of one event its watch laid ([`Keys`]): the row
    /// `left` stands in its list of workers no more, and the row `laid`
    /// entered it, with the fingerprint of the registration key that row
    /// states. A replacement says both, a removal the first and a
    /// registration the second. One lock of the keys.
    pub(crate) fn key_row(&self, left: Option<WorkerId>, laid: Option<(WorkerId, u64)>) {
        let left = left.map(|left| left.0);
        let laid = laid.map(|(laid, key)| (laid.0, key));
        self.shared.keys.lock().row(left, laid);
    }

    /// The keeper's word of a snapshot its watch laid ([`Keys`]): `rows`
    /// are its list of workers whole, each with the fingerprint of the
    /// registration key it states. Every worker the keys listed that
    /// `rows` do not hold left the list. The table is made ahead of the
    /// lock.
    pub(crate) fn key_rows(&self, rows: Vec<(WorkerId, u64)>) {
        let listed = rows.into_iter().map(|(row, key)| (row.0, key)).collect();
        self.shared.keys.lock().rows(listed);
    }

    /// Whether a request of the host waits on the ticket of number `id`:
    /// the link holds a waiter under it. A queue's ticket that none waits
    /// on is given up by name where its answer is not placed: it bears no
    /// lease, and would keep its place in the controller's order, and its
    /// turn's room, until that file's own pass.
    pub(crate) fn waited_on(&self, id: u64) -> bool {
        self.shared.waited_on(id)
    }

    /// Gives back the leases of a decision its host could not read, and
    /// the ticket of a queue that no request of the host waits on.
    pub(crate) fn release_late(&self, decision: Decision) {
        self.shared.release(decision);
    }
}

/// The ranges the controller's check reads in a request, by that check's
/// own functions: the lease a decode call names, then the facts, then the
/// ticket the request holds, then the items of an encode request, then the
/// hard demands it states, then the profile it names. A request with no
/// facts reads as one that leaves every field of them unset, a single's.
fn in_range(request: &DecideRequest) -> Result<(), Error> {
    let checked = frame_ranges::asked_decode(request.decode_of).and_then(|decode_of| {
        let phase = match &request.facts {
            Some(facts) => frame_ranges::ranges(facts)?.0,
            None => Phase::Single,
        };
        frame_ranges::asked_ticket(request.ticket, decode_of)?;
        frame_ranges::stated_items(request.encode.as_ref(), phase, decode_of)?;
        if let Some(stated) = &request.demands {
            frame_ranges::stated_demands(stated)?;
        }
        frame_ranges::named_profile(&request.named_profile)
    });
    match checked {
        Ok(()) => Ok(()),
        Err(Refusal::OutOfRange(field)) => Err(Error::OutOfRange(field)),
    }
}

/// Whether `request` states a hard demand: a message with no part states
/// none.
fn states_demand(request: &DecideRequest) -> bool {
    request
        .demands
        .is_some_and(|demands| demands != Demands::default())
}

#[derive(Debug)]
struct Shared {
    state: Mutex<State>,
    // Held over a session's open: one dial at a time.
    dialing: AsyncMutex<()>,
    // The document the controller pushed last, for the link's holder.
    spec: watch::Sender<Option<Arc<SpecPush>>>,
    // Whether the host turned the saying of its breaker vetoes on
    // (`Link::say_breaker_vetoes`). It is never turned off.
    says_breaker: AtomicBool,
    // The key of each worker a page can name, as the link's keeper told it
    // (`Link::key_row`). A lock of its own: a hello reads it and the
    // keeper writes it, and no request's road takes it.
    keys: Mutex<Keys>,
}

#[derive(Debug)]
struct State {
    floor: u64,
    // The session that stands: its welcome came, and neither of its
    // streams has ended.
    open: Option<Open>,
    // The session whose open has not ended. A report waits in the line
    // until it has, so an open that fails takes no report with it.
    seated: Option<Open>,
    // Why the last session ended: the first cause, written as the queues
    // are taken. None while a session stands.
    ended: Option<Arc<Error>>,
    // The block hashes cut from the asks the link queued.
    cut: usize,
    // The number of the session seated last. A stream, a reader, an end and
    // a waiting ask act on their own session alone: what an ended session
    // left behind reaches nothing of the next.
    session: u64,
    // The welcome of the session that stands, or of the last one.
    welcome: Arc<Welcome>,
    // Closed at the end of the session seated last, for who waits on it.
    stopped: watch::Receiver<()>,
    // The reports made with no session to take them, in their order, each
    // with the instant it was made.
    line: VecDeque<(Instant, gateway_frame::Frame)>,
    // The reports the line dropped at its bound.
    dropped: usize,
    // The controller's generation whose document the holder took last.
    // Every hello states it.
    generation: u64,
    // The end of each veto the host said, by its worker and kind. One
    // whose end passed leaves at the next hello, or where the table is
    // full. Every hello lists the rest. On a link that says its breaker's
    // vetoes itself, one of that kind leaves where the next session is
    // seated: it stood for the session it was said under.
    vetoes: FxHashMap<(WorkerId, gateway_veto::Kind), Instant>,
    // The ids the ended sessions' tables held with no answer read. The
    // next ask under one says so.
    unanswered: Unanswered,
    // Each lease an asker took, by its id, until the report of its end
    // leaves the link: what a hello's pages list. The entry is the lease's
    // own side: a single's, or a pair's prefill. One no dispatch was
    // reported of leaves at a hello too, once its controller can file
    // nothing of it.
    leases: FxHashMap<u64, Held>,
    // Each pair's decode side, by the pair's id: held and listed as its
    // prefill is, until the report of its own end leaves the link. One
    // that still stands chosen leaves with its prefill.
    decodes: FxHashMap<u64, Decode>,
    // Where each keyed side was sent last, by its session key: what a
    // hello's pages list of pins.
    pins: Pins,
    // Whether the hello made last sent pages: the hello of the session
    // seated last, made under its dial's turn.
    paged: bool,
    // A controller refused the pages of the hello before, by name: the
    // next hello sends none. The welcome after it clears the word.
    unpaged: bool,
    // Who waits for the turn of each ticket the controller's answers
    // queued this host's requests under, by the ticket's number.
    tickets: FxHashMap<u64, Filed>,
    // The turns told of tickets nobody waits on yet, each with the
    // instant it was told.
    turned: Vec<(u64, Instant)>,
    // The tickets the host let go last, the newest first.
    gone: VecDeque<u64>,
}

/// A ticket on the link's file: who waits for its turn, and whether a
/// word was told of it behind that waiter's end: its turn
/// ([`State::turn`]), or a session that stood ([`State::asks_again`]).
/// The next waiter filed under the number is told that word
/// ([`Link::holds`]).
#[derive(Debug)]
struct Filed {
    waiter: Arc<Waiter>,
    turned: bool,
}

/// Where a keyed request, or a keyed side of a pair, was sent last: the
/// worker and the rank its `Dispatched` named, and the instant of that
/// report.
#[derive(Clone, Copy, Debug)]
struct Pinned {
    worker: u64,
    rank: u32,
    at: Instant,
}

/// The session pins a link lists: for each session key, where its last
/// request was sent ([`Pinned`]). The pin follows the dispatch, as
/// a controller's own table does, and it stays behind the request's end:
/// a page lists a session that idles.
///
/// The keys stand in two generations. A dispatch writes the younger one.
/// Once that holds [`PIN_GENERATION`] keys and a key outside it is sent,
/// it becomes the older one, and the keys of the older one before it
/// leave: those no request was sent of while a whole generation of other
/// keys was. So the two hold 65,536 keys at the most, what a hello counts.
///
/// A dispatch pays one write of a map. At most one dispatch in 32,768
/// turns the generations, and that one pays two more things under the
/// same lock: a map of a generation's size is made, and the older
/// generation is freed whole. No pass walks the table.
///
/// The link applies no idle time of its own. It lists a key however long
/// the session idled, and the controller restores none past its rules'
/// idle time.
///
/// The pins stand in the link's state, under the lock a report takes
/// already, and leave with the link.
#[derive(Debug, Default)]
struct Pins {
    young: FxHashMap<u64, Pinned>,
    old: FxHashMap<u64, Pinned>,
}

impl Pins {
    /// A request of the session `key` was sent to `to` at `now`: a single,
    /// or one side of a pair under that side's own key.
    fn sent(&mut self, key: u64, to: (u64, u32), now: Instant) {
        if self.young.len() >= PIN_GENERATION && !self.young.contains_key(&key) {
            let next = FxHashMap::with_capacity_and_hasher(PIN_GENERATION, Default::default());
            self.old = mem::replace(&mut self.young, next);
        }
        let (worker, rank) = to;
        let pinned = Pinned {
            worker,
            rank,
            at: now,
        };
        self.young.insert(key, pinned);
    }

    /// What a hello's pages say of the pins at `now`: each key once, by
    /// its newest dispatch, with the time since it. A time longer than the
    /// page's field can say, 49.7 days, is stated at the field's most: a
    /// controller reads that as this long or longer. The model is stated
    /// empty: a session's key holds its model already.
    fn listed(&self, now: Instant) -> Vec<Pin> {
        let older = self.old.iter();
        let older = older.filter(|(key, _)| !self.young.contains_key(*key));
        let said = |(key, pinned): (&u64, &Pinned)| Pin {
            key: *key,
            worker_id: pinned.worker,
            dp_rank: pinned.rank,
            idle_ms: u32::try_from(now.saturating_duration_since(pinned.at).as_millis())
                .unwrap_or(u32::MAX),
            model: String::new(),
            // Stated where the hello is made, off the link's keys.
            worker_key: 0,
        };
        self.young.iter().chain(older).map(said).collect()
    }
}

/// The registration key of each worker a page can name, by the worker's
/// id: the key's fingerprint as the worker's row stated it, kept where the
/// link's keeper lays the row ([`Link::key_row`], [`Link::key_rows`]). A
/// hello's pages state it beside the worker of a side and of a pin. A
/// controller that lists no worker under the id finds the worker by it.
///
/// A row of the keeper's list of workers stands in `listed`. One that left
/// the list keeps its key in two generations, as the pins stand in theirs
/// ([`Pins`]): a side the link still holds and a session's pin can name a
/// worker that left. A leave writes the younger generation. Once that
/// holds [`KEYS_LEFT`] workers it becomes the older one, and the keys of
/// the older one before it are forgotten. So the link keeps the keys of at
/// least the [`KEYS_LEFT`] workers that left last, and of twice as many at
/// the most. A worker the keys do not hold is stated with no key: its side
/// or its pin is restored by its id alone.
///
/// The keys stand under a lock of their own. The keeper writes them behind
/// a lay of its watch and a hello reads them: no request's road takes that
/// lock. A link with no keeper holds none.
#[derive(Debug, Default)]
struct Keys {
    listed: FxHashMap<u64, u64>,
    left: [FxHashMap<u64, u64>; 2],
}

impl Keys {
    /// The key the row of `worker` stated, and 0 for a worker the keys do
    /// not hold.
    fn of(&self, worker: u64) -> u64 {
        let [young, old] = &self.left;
        let listed = self.listed.get(&worker);
        let held = listed.or_else(|| young.get(&worker).or_else(|| old.get(&worker)));
        held.copied().unwrap_or(0)
    }

    /// `worker` left the list, with the key its row stated.
    fn leaves(&mut self, worker: u64, key: u64) {
        let [young, old] = &mut self.left;
        if young.len() >= KEYS_LEFT {
            *old = mem::take(young);
        }
        young.insert(worker, key);
    }

    /// One event of the keeper's watch ([`Link::key_row`]): the worker
    /// `left` stands in the list no more, and the worker `laid` entered it
    /// with its key. A worker the list did not hold leaves no key behind.
    fn row(&mut self, left: Option<u64>, laid: Option<(u64, u64)>) {
        if let Some(left) = left {
            if let Some(key) = self.listed.remove(&left) {
                self.leaves(left, key);
            }
        }
        if let Some((laid, key)) = laid {
            self.listed.insert(laid, key);
        }
    }

    /// A snapshot of the keeper's watch ([`Link::key_rows`]): `listed` is
    /// its list of workers whole. Every worker the keys listed that it
    /// does not hold left the list.
    fn rows(&mut self, listed: FxHashMap<u64, u64>) {
        let before = mem::replace(&mut self.listed, listed);
        for (worker, key) in before {
            if !self.listed.contains_key(&worker) {
                self.leaves(worker, key);
            }
        }
    }
}

/// A request's id as the link keeps it: the key of its pending ask, its
/// asker's handle, and each side its answer books hold one. An id of
/// [`ID_KEPT`] bytes or fewer is kept in place, so the link allocates
/// nothing for it. A longer one is shared. Two ids are equal where their
/// bytes are, and an id hashes as its bytes do: a table keyed by ids is
/// read by an id's bytes.
#[derive(Clone, Debug)]
enum Id {
    Kept { length: u8, bytes: [u8; ID_KEPT] },
    Shared(Arc<[u8]>),
}

impl Id {
    fn of(id: &[u8]) -> Self {
        let mut bytes = [0; ID_KEPT];
        match (u8::try_from(id.len()), bytes.get_mut(..id.len())) {
            (Ok(length), Some(kept)) => {
                kept.copy_from_slice(id);
                Self::Kept { length, bytes }
            }
            _ => Self::Shared(Arc::from(id)),
        }
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Kept { length, bytes } => bytes.get(..usize::from(*length)).unwrap_or(bytes),
            Self::Shared(id) => id,
        }
    }
}

impl PartialEq for Id {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for Id {}

impl Hash for Id {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

impl Borrow<[u8]> for Id {
    fn borrow(&self) -> &[u8] {
        self.as_slice()
    }
}

/// One side of a lease the link holds for its host: what a page says of
/// it. A single's lease is one side. A pair's is two under one id, its
/// prefill and its decode ([`Decode`]).
#[derive(Clone, Debug)]
struct Held {
    lease: Lease,
    request: Id,
    // The side's targets in its pick, each by its worker and rank: a
    // dispatch names one by its index.
    targets: [(u64, u32); MAX_TARGETS],
    // The index its `Dispatched` named, once that report was made.
    sent: Option<u32>,
    // When its asker took the side's answer. A pair's decode no dispatch
    // was reported of is dated anew as its prefill leaves: the span it
    // lapses by counts from there. A dispatched side keeps its date.
    made: Instant,
    // A pair's decode that its first decision named and no call issued.
    chosen: bool,
}

/// A pair's decode side the link holds, beside the pair's prefill.
#[derive(Clone, Debug)]
struct Decode {
    side: Held,
    // The decodes the first decision named, where it issued none: the side
    // holds them again once an ask takes a call's issue back.
    named: Option<[(u64, u32); MAX_TARGETS]>,
}

impl Decode {
    /// A decode call asked again takes back the issue of an earlier call
    /// that no dispatch named (`DecideRequest.again`): the side stands
    /// chosen again, on the decodes the first decision named.
    fn taken_back(&mut self) {
        if let Some(named) = self.named {
            self.side.chosen_again(named);
        }
    }
}

impl Held {
    /// The sides `decision` books for the request `request`, by their
    /// lease's id: the lease's own side, then a pair's decode side. A
    /// single's lease is its own side alone. A pair's pick is its prefill
    /// and its decode: issued beside it, or chosen where the pick issues
    /// the prefill alone and names a decode beside its first target. A
    /// decode call's answer is the decode side alone. `None` for a
    /// decision a page lists nothing of: a shed, an encode's lease, and one
    /// whose pick holds no first target.
    fn of(decision: &Decision, request: &Id) -> Option<(u64, Option<Self>, Option<Self>)> {
        let Some(decision::Outcome::Pick(pick)) = &decision.outcome else {
            return None;
        };
        let (own, issued) = match decision.leases.as_slice() {
            [own] => (own, None),
            [own, decode] if decode.id == own.id && decode.side() == Side::Decode => {
                (own, Some(*decode))
            }
            _ => return None,
        };
        let made = Instant::now();
        // A decode side stands on the decode beside each target.
        let side = |lease: Lease, decode: bool| {
            let mut targets = [(0, 0); MAX_TARGETS];
            for (kept, target) in targets.iter_mut().zip(&pick.targets) {
                let beside = target.pair.as_ref();
                let beside = beside.map(|pair| (pair.decode_id, pair.decode_dp_rank));
                *kept = if decode {
                    beside.unwrap_or_default()
                } else {
                    (target.id, target.dp_rank)
                };
            }
            let held = Self {
                lease,
                request: request.clone(),
                targets,
                sent: None,
                made,
                chosen: false,
            };
            held.target(0).map(|_| held)
        };
        let sides = match (own.side(), issued) {
            (Side::Single, None) => (side(*own, false), None),
            (Side::Decode, None) => (None, side(*own, true)),
            (Side::Prefill, issued) => {
                // The side no lease was issued for is stated under the
                // prefill's, as its controller files it. The link knows no
                // session key of it.
                let named = Lease {
                    side: Side::Decode.into(),
                    session_key: 0,
                    ..*own
                };
                let mut decode = side(issued.unwrap_or(named), true);
                if let Some(decode) = &mut decode {
                    decode.chosen = issued.is_none();
                }
                (Some(side(*own, false)?), decode)
            }
            _ => return None,
        };
        let listed = own.id != 0 && (sides.0.is_some() || sides.1.is_some());
        listed.then_some((own.id, sides.0, sides.1))
    }

    /// The worker and the rank at `index` of the pick, where it holds a
    /// target there.
    fn target(&self, index: u32) -> Option<(u64, u32)> {
        let target = *self.targets.get(usize::try_from(index).ok()?)?;
        (target.0 != 0).then_some(target)
    }

    /// Whether a controller can file nothing of the lease at `now`: no
    /// dispatch of it was reported, and its dispatch deadline passed
    /// longer ago than a file remembers a lease behind that end
    /// ([`REMEMBERED_FOR`]). A `Dispatched` said later files nothing, at
    /// the leader that issued the lease or at one that restored it.
    fn lapsed(&self, now: Instant) -> bool {
        let span = Duration::from_millis(self.lease.dispatch_ttl_ms.into()) + REMEMBERED_FOR;
        self.sent.is_none() && now.saturating_duration_since(self.made) > span
    }

    /// What a page says of the side at `now`: dispatched on the worker
    /// its report named, or waiting on the first target of its pick. That
    /// is the one a `Dispatched` names by index 0, where a controller that
    /// did not issue the lease files it. A decode no call issued is stated
    /// chosen until its dispatch. The worker's key is stated where the
    /// hello is made, off the link's keys ([`Shared::hello`]).
    fn asserted(&self, now: Instant) -> LeaseAssertion {
        let index = self.sent.unwrap_or(0);
        let (worker_id, dp_rank) = self.target(index).unwrap_or_default();
        LeaseAssertion {
            lease: Some(self.lease),
            request_id: self.request.as_slice().to_vec(),
            worker_id,
            dp_rank,
            dispatched: self.sent.is_some(),
            age_ms: u32::try_from(now.duration_since(self.made).as_millis()).unwrap_or(u32::MAX),
            chosen: self.stands_chosen(),
            worker_key: 0,
        }
    }

    /// Whether the side still stands chosen: a pair's decode that its
    /// first decision named, that no call issued and no dispatch booked.
    fn stands_chosen(&self) -> bool {
        self.chosen && self.sent.is_none()
    }

    /// The decodes a chosen side stands on, as its first decision named
    /// them: `None` for a side that decision did not name so.
    fn named(&self) -> Option<[(u64, u32); MAX_TARGETS]> {
        self.chosen.then_some(self.targets)
    }

    /// The side stands chosen again on `named`, the decodes its first
    /// decision named ([`Decode::taken_back`]). A side a dispatch was
    /// reported of stays as it is.
    fn chosen_again(&mut self, named: [(u64, u32); MAX_TARGETS]) {
        if self.sent.is_none() {
            self.targets = named;
            self.chosen = true;
        }
    }

    /// Whether the side is a single's lease.
    fn single(&self) -> bool {
        self.lease.side() == Side::Single
    }

    /// A pair's prefill left ([`State::left`]): its decode counts its span
    /// from here, where no dispatch of it was reported. A dispatched side
    /// keeps its date.
    fn dated_anew(&mut self) {
        if self.sent.is_none() {
            self.made = Instant::now();
        }
    }

    /// A `Dispatched` names the target at `index` of the side's pick
    /// ([`Shared::report`]): the side is marked sent there. The answer is
    /// the session key its lease states, and that target. `None`, and no
    /// mark, where the pick holds no target at the index.
    fn dispatched(&mut self, index: u32) -> Option<(u64, (u64, u32))> {
        let target = self.target(index)?;
        self.sent = Some(index);
        Some((self.lease.session_key, target))
    }
}

/// The lease `frame` ends, and the side of it: a completion's, or a
/// release's that names a lease. A release that names no side ends both
/// sides of a pair.
fn ended(frame: &gateway_frame::Frame) -> Option<(u64, Side)> {
    match frame {
        gateway_frame::Frame::Completed(ended) => Some((ended.lease_id, ended.side())),
        gateway_frame::Frame::Released(
            released @ Released {
                what: Some(released::What::LeaseId(lease)),
                ..
            },
        ) => Some((*lease, released.side())),
        _ => None,
    }
}

impl State {
    /// The store's key of the subject the welcome echoes
    /// ([`Link::gateway`]): `None` where it echoes no principal, or one
    /// with no subject.
    fn gateway(&self) -> Option<GatewayId> {
        let by = self.welcome.principal.as_ref();
        let subject = by.map(|by| by.subject.as_str());
        subject
            .filter(|subject| !subject.is_empty())
            .map(gateway_id)
    }

    /// Whether the table holds a veto on `worker`, of any kind, whose end
    /// has not passed at `now` ([`VETO_KINDS`]).
    fn vetoed(&self, worker: WorkerId, now: Instant) -> bool {
        let stands = |kind: &gateway_veto::Kind| {
            let held = self.vetoes.get(&(worker, *kind));
            held.is_some_and(|end| *end > now)
        };
        VETO_KINDS.iter().any(stands)
    }

    fn observe(&mut self, term: u64) -> Option<&mut Open> {
        let open = self.open.as_mut()?;
        if term < self.floor {
            return None;
        }
        self.floor = term;
        Some(open)
    }

    /// The turn of the ticket of number `id` came, told at `now`: its
    /// waiter is told. With none on file the turn is kept for the one
    /// that files behind it ([`Link::holds`]): the answer that queued the
    /// request may still be on the other stream. A turn is kept for a
    /// lease's dispatch deadline, [`TURNS`] of them at most. Its
    /// controller ends a turn nobody takes up by then. The turn of a
    /// ticket the host let go is kept for nobody ([`Link::lets_go`]): the
    /// turns kept are those of answers still on their way.
    ///
    /// Where the waiter on file ended already, the turn is kept on the
    /// ticket's own entry, whatever the link keeps of other tickets. Its
    /// host asks again by then, and the answer of that ask files the next
    /// waiter behind this word.
    ///
    /// `false` where the link keeps [`TURNS`] turns already. The turn is
    /// not kept then, and the reader ends its session for it
    /// ([`Shared::read_session`]).
    fn turn(&mut self, id: u64, now: Instant) -> bool {
        if let Some(filed) = self.tickets.get_mut(&id) {
            filed.turned |= !filed.waiter.turned();
            return true;
        }
        if self.gone.contains(&id) {
            return true;
        }
        let fresh =
            |(_, told): &(u64, Instant)| now.saturating_duration_since(*told) < DISPATCH_TTL;
        self.turned.retain(fresh);
        let room = self.turned.len() < TURNS;
        if room {
            self.turned.push((id, now));
        }
        room
    }

    /// A session stands: the waiter of each ticket on file is told, as at
    /// a turn, the lowest number first. Its host asks again with the
    /// ticket, once a session. A controller that took the lead holds no
    /// such ticket until it is asked so, and would tell no turn of it. One
    /// that kept the ticket answers it as it stands there.
    ///
    /// Where the waiter on file ended already, its host is between two
    /// waits: the answer of its ask is not placed yet. The word is kept
    /// on the ticket's own entry, as a turn's is ([`Self::turn`]), and
    /// the waiter filed behind that answer is told it ([`Link::holds`]).
    /// So its host asks again on this session at once, whatever retry
    /// time a refusal named: the ask it made went out ahead of the
    /// session. One that went out on it is made once more.
    fn asks_again(&mut self) {
        let mut held: Vec<_> = self.tickets.iter_mut().collect();
        held.sort_unstable_by_key(|(id, _)| **id);
        for (_, filed) in held {
            filed.turned |= !filed.waiter.turned();
        }
    }

    /// Whether the session `session` is seated or stands.
    fn holds(&self, session: u64) -> bool {
        self.session == session && (self.open.is_some() || self.seated.is_some())
    }

    /// Takes the queues and waiters of the session that stands, and writes
    /// why it ended. The caller drops them outside the lock. The end is
    /// read as a hello's is ([`Self::refused`]): a controller that reads
    /// no page welcomes at the hello and refuses the first page behind
    /// it, by the page's name. An end that names no page refuses none,
    /// under any code.
    fn close(&mut self, why: Error) -> Option<Open> {
        let open = self.open.take()?;
        self.refused(&why);
        self.ended = Some(Arc::new(why));
        // An ask this session read no answer for: its asker reads the end,
        // or left ahead of the answer. An answer the link delivered, or
        // released as late, marked its record.
        for (id, waiting) in &open.pending {
            if !waiting.answered {
                self.unanswered.keep(id);
            }
        }
        Some(open)
    }

    /// A report with no session to take it joins the line for the next
    /// one. A line at its bound drops its oldest report for it. No report
    /// is dropped by its age: only the controller knows whether it still
    /// holds the report's lease. A dropped end takes its lease out of the
    /// table, so the next hello omits it. Where that hello sends a page,
    /// for another lease or for a pin, its controller frees the omitted
    /// one. A hello that lists no lease and no pin sends no page: where it
    /// states all the link holds it says so, and its controller frees
    /// each dispatched side it still holds of the gateway, the omitted
    /// one among them.
    fn wait(&mut self, frame: gateway_frame::Frame) {
        if self.line.len() == LINE {
            let dropped = self.line.pop_front();
            self.left(dropped.as_ref().and_then(|(_, frame)| ended(frame)));
            self.dropped += 1;
        }
        self.line.push_back((Instant::now(), frame));
    }

    /// Enters the sides that an answer its asker took books under `lease`
    /// ([`Held::of`]): the lease's own side, and a pair's decode beside
    /// it. A decode call's answer brings the decode alone. It takes the
    /// place of the pair's decode where that side stands chosen, and
    /// nothing is entered under a lease whose decode does not.
    fn enter(&mut self, lease: u64, own: Option<Held>, decode: Option<Held>) {
        let Some(own) = own else {
            let chosen = |held: &&mut Decode| held.side.stands_chosen();
            if let (Some(called), Some(held)) =
                (decode, self.decodes.get_mut(&lease).filter(chosen))
            {
                held.side = called;
            }
            return;
        };
        self.leases.insert(lease, own);
        if let Some(side) = decode {
            let named = side.named();
            self.decodes.insert(lease, Decode { side, named });
        }
    }

    /// The report of a side's end left the link: a session's queue took
    /// it, or the line dropped it. The side is listed no more: a single's
    /// lease, one side of a pair, or both where the report names no side.
    /// A single's lease ends under any side its host names: its end can
    /// state the side its request was served under. An encode's end of a
    /// pair's lease is of no side the table holds.
    ///
    /// A decode that still stands chosen leaves with its prefill. Its host
    /// says no word of its own for it, and its controller's file lets the
    /// pair go at that end: no later hello is waited for. A decode no
    /// dispatch was reported of counts its own span from its prefill's
    /// leaving: its controller held it while that prefill ran.
    fn left(&mut self, ended: Option<(u64, Side)>) {
        let Some((lease, side)) = ended else {
            return;
        };
        match side {
            Side::Single | Side::Prefill | Side::Unspecified => {
                self.leases.remove(&lease);
            }
            Side::Decode | Side::Encode => {
                if let Entry::Occupied(own) = self.leases.entry(lease) {
                    if own.get().single() {
                        own.remove();
                    }
                }
            }
        }
        // A link that holds no pair reads no decode's table at an end.
        if self.decodes.is_empty() {
            return;
        }
        match side {
            Side::Decode | Side::Unspecified => {
                self.decodes.remove(&lease);
            }
            Side::Prefill => {
                if let Entry::Occupied(mut decode) = self.decodes.entry(lease) {
                    let held = &mut decode.get_mut().side;
                    if held.stands_chosen() {
                        decode.remove();
                    } else {
                        held.dated_anew();
                    }
                }
            }
            Side::Single | Side::Encode => {}
        }
    }

    /// The session of the hello made last ended with `why`: ahead of its
    /// welcome, where the dial reads it, or behind it ([`Self::close`]).
    /// Where the hello sent pages and its controller refused them by
    /// name, the next hello sends none: the same pages would be refused
    /// again, and the link would keep no session. Such a status is
    /// `UNIMPLEMENTED` or `INVALID_ARGUMENT` in words that begin with the
    /// page's name ([`PAGE_NAMED`]). A controller that reads pages refuses
    /// one ahead of its welcome. One that reads none welcomes at the
    /// hello and refuses the first page behind it.
    ///
    /// Any other end leaves the next hello its pages. A controller reads
    /// the pages whole and can refuse the hello behind them: for a term
    /// floor above its term, or a presence table at its ceiling. A
    /// session that stood can end with a code a page is refused by: a
    /// veto past the controller's count ends one so. A replica that does
    /// not lead ends a session otherwise ([`Error::NotLeader`]), and so
    /// does a dial that fails. That next hello is often the one a new
    /// leader restores from.
    fn refused(&mut self, why: &Error) {
        let Error::Status(status) = why else {
            return;
        };
        let named = matches!(status.code(), Code::Unimplemented | Code::InvalidArgument)
            && status.message().starts_with(PAGE_NAMED);
        self.unpaged |= self.paged && named;
    }

    /// The sides and the pins the hello made at `now` lists, where its
    /// controller reads pages: `offered` is the newest protocol version
    /// the `Leader` answer of its replica offers. A side its controller
    /// can file nothing of leaves the table first ([`Held::lapsed`]): a
    /// pair's decode only once its prefill is listed no more. The table is
    /// pruned by age here alone: such an entry stays until the first hello
    /// past that age, however long the session between stands. A decode
    /// still chosen is no such entry: it left with its prefill
    /// ([`Self::left`]).
    ///
    /// Nothing is listed where the controller reads no page, where one
    /// refused the pages of the hello before, and where the table holds
    /// more sides than a hello counts leases: a list cut short would have
    /// the controller free the sides it left out, and so would pages that
    /// list pins alone.
    ///
    /// The last word says whether the list is whole: it states all the
    /// link holds, which may be nothing. The hello says that word
    /// (`Hello.resume`), and a controller that reads it on a hello which
    /// counts nothing releases what it holds of the gateway. A list cut
    /// short for one of the three reasons is not whole.
    fn listed(&mut self, offered: u32, now: Instant) -> (Vec<Held>, Vec<Pin>, bool) {
        self.leases.retain(|_, held| !held.lapsed(now));
        let own = &self.leases;
        self.decodes
            .retain(|lease, decode| own.contains_key(lease) || !decode.side.lapsed(now));
        let decodes = self.decodes.values().map(|decode| &decode.side);
        let held = u32::try_from(self.leases.len() + self.decodes.len()).unwrap_or(u32::MAX);
        let read = offered >= PAGED_FROM && !self.unpaged;
        if read && held > HELLO_LEASES {
            warn!(held, "a hello lists no lease: the link holds too many");
        }
        let whole = read && held <= HELLO_LEASES;
        let (mut leases, mut pins) = (Vec::new(), Vec::new());
        if whole {
            leases = self.leases.values().chain(decodes).cloned().collect();
            pins = self.pins.listed(now);
        }
        self.paged = !(leases.is_empty() && pins.is_empty());
        (leases, pins, whole)
    }
}

/// The ids of the asks a session's end left with no answer read, for the
/// word of an ask sent again (`DecideRequest.again`). It holds
/// [`UNANSWERED`] ids at most, and drops the one it kept first for a new
/// one. The ids of one end are kept in no order of their own.
#[derive(Debug, Default)]
struct Unanswered {
    ids: FxHashSet<Id>,
    // The same ids, the oldest first.
    oldest_first: VecDeque<Id>,
}

impl Unanswered {
    fn keep(&mut self, id: &Id) {
        if !self.ids.insert(id.clone()) {
            return;
        }
        if self.oldest_first.len() == UNANSWERED {
            if let Some(oldest) = self.oldest_first.pop_front() {
                self.ids.remove(&oldest);
            }
        }
        self.oldest_first.push_back(id.clone());
    }

    /// Lets the id go: an ask under it left with the word.
    fn said(&mut self, id: &[u8]) {
        if self.ids.remove(id) {
            self.oldest_first.retain(|kept| kept.as_slice() != id);
        }
    }

    /// Whether a session's end left an ask under `id` with no answer
    /// read: the next ask under it leaves with the word.
    fn holds(&self, id: &Id) -> bool {
        self.ids.contains(id)
    }
}

#[derive(Debug)]
struct Open {
    // The session's channel, kept for a watch opened on it. It leaves with
    // the queues, so an ended session holds no connection open.
    stub: Stub,
    reports: mpsc::Sender<gateway_frame::Frame>,
    // Every queued request has spent credit. A grant can exceed the
    // welcome's window, so the queue has no separate limit.
    requests: mpsc::UnboundedSender<DecideRequest>,
    credit: u32,
    pending: FxHashMap<Id, Waiting>,
    // Dropped with the queues and waiters to wake both stream readers.
    _stop: watch::Sender<()>,
}

/// A session's place until its start. Dropped ahead of that, by an open
/// that failed or by a caller that left, it lets the session go.
#[derive(Debug)]
struct SessionPlace<'a> {
    shared: &'a Shared,
    session: u64,
}

impl Drop for SessionPlace<'_> {
    fn drop(&mut self) {
        self.shared.unseat(self.session);
    }
}

/// A length in the microseconds a veto's field holds, and the field's most
/// where it is longer.
fn micros(length: Duration) -> u32 {
    u32::try_from(length.as_micros()).unwrap_or(u32::MAX)
}

/// A report as its session says it after a wait in the line. A completion
/// that waited past the grace period goes as an expired release: its lease
/// ends, and the controller reads no outcome as one of the instant it
/// arrives. Every other report goes as it was made.
fn waited(frame: gateway_frame::Frame, late: bool) -> gateway_frame::Frame {
    match frame {
        gateway_frame::Frame::Completed(completed) if late => {
            gateway_frame::Frame::Released(Released {
                what: Some(released::What::LeaseId(completed.lease_id)),
                reason: released::Reason::Expired.into(),
                side: completed.side,
            })
        }
        frame => frame,
    }
}

#[derive(Debug)]
struct Waiting {
    deadline: Option<Instant>,
    // `None` once the asker took the answer, or left ahead of it.
    answer: Option<oneshot::Sender<Answer>>,
    // Whether the answer arrived. The id stays in the table until it has
    // and the asker left: an asker that leaves first keeps the id taken,
    // so no later ask under it takes the answer still due.
    answered: bool,
}

impl Waiting {
    /// The asker's end for the answer that arrived, where the asker
    /// still waits inside its budget.
    fn take(&mut self) -> Option<oneshot::Sender<Answer>> {
        self.answered = true;
        if self.deadline.is_some_and(|at| Instant::now() >= at) {
            return None;
        }
        self.answer.take()
    }

    /// Whether the asker left ahead of its answer.
    fn left(&self) -> bool {
        !self.answered && self.answer.is_none()
    }
}

impl Shared {
    /// A link's state ahead of its first session.
    fn new() -> Arc<Self> {
        // No session is seated: who waits for one's end returns at once.
        let (_, stopped) = watch::channel(());
        Arc::new(Self {
            state: Mutex::new(State {
                floor: 0,
                open: None,
                seated: None,
                ended: None,
                cut: 0,
                session: 0,
                welcome: Arc::default(),
                stopped,
                line: VecDeque::new(),
                dropped: 0,
                generation: 0,
                vetoes: FxHashMap::default(),
                unanswered: Unanswered::default(),
                leases: FxHashMap::default(),
                decodes: FxHashMap::default(),
                pins: Pins::default(),
                paged: false,
                unpaged: false,
                tickets: FxHashMap::default(),
                turned: Vec::new(),
                gone: VecDeque::new(),
            }),
            dialing: AsyncMutex::new(()),
            spec: watch::Sender::new(None),
            says_breaker: AtomicBool::new(false),
            keys: Mutex::default(),
        })
    }

    /// Seats the link's next session and lets go the one before it. Answers
    /// the session's seat, and the floor its hello states: the link's
    /// floor never falls. The session stands once its welcome comes
    /// ([`Self::start`]).
    ///
    /// On a link that says its breaker's vetoes itself
    /// ([`Link::say_breaker_vetoes`]), the vetoes of the breaker's kind
    /// leave the table here. Each was counted by the welcome of a session
    /// that is let go, and the next welcome can name another gateway. So
    /// the next hello lists none of them, and the controller lifts each
    /// for the gateway it welcomes that session as.
    fn seat(
        &self,
        stub: Stub,
        floor: u64,
        reports: mpsc::Sender<gateway_frame::Frame>,
        requests: mpsc::UnboundedSender<DecideRequest>,
    ) -> (SessionPlace<'_>, u64) {
        let (stop, stopped) = watch::channel(());
        let mut state = self.state.lock();
        let before = (state.close(Error::Redialed), state.seated.take());
        if self.says_breaker.load(Ordering::Relaxed) {
            let breaker = gateway_veto::Kind::Breaker;
            state.vetoes.retain(|(_, kind), _| *kind != breaker);
        }
        state.floor = state.floor.max(floor);
        state.session += 1;
        state.stopped = stopped;
        state.seated = Some(Open {
            stub,
            reports,
            requests,
            credit: 0,
            pending: FxHashMap::default(),
            _stop: stop,
        });
        let (session, floor) = (state.session, state.floor);
        drop(state);
        drop(before);
        let seat = SessionPlace {
            shared: self,
            session,
        };
        (seat, floor)
    }

    /// Lets go the session `session` where it has not started. The line
    /// stands as it was.
    fn unseat(&self, session: u64) {
        let mut state = self.state.lock();
        let seated = if state.session == session {
            state.seated.take()
        } else {
            None
        };
        drop(state);
        drop(seated);
    }

    /// The frames of the session `session`: `first`, its hello with the
    /// pages behind it, then what its queue takes, numbered on from them.
    /// So no frame of the queue stands between two pages.
    fn session_frames(
        self: &Arc<Self>,
        session: u64,
        first: Vec<GatewayFrame>,
        queued: mpsc::Receiver<gateway_frame::Frame>,
    ) -> impl Stream<Item = GatewayFrame> + use<> {
        let shared = Arc::downgrade(self);
        let mut seq = first.last().map_or(0, |last| last.seq);
        iter(first).chain(ReceiverStream::new(queued).map_while(move |frame| {
            let shared = shared.upgrade()?;
            let state = shared.state.lock();
            state.holds(session).then_some(())?;
            seq += 1;
            Some(numbered(seq, state.floor, frame))
        }))
    }

    fn decide_requests(
        self: &Arc<Self>,
        session: u64,
        queued: mpsc::UnboundedReceiver<DecideRequest>,
    ) -> impl Stream<Item = DecideRequest> + use<> {
        let shared = Arc::downgrade(self);
        UnboundedReceiverStream::new(queued).map_while(move |request| {
            let held = shared.upgrade()?.state.lock().holds(session);
            held.then_some(request)
        })
    }

    /// The welcome of the session `session` came: the session stands from
    /// here with its credit, and its two readers start. The reports that
    /// waited are queued first, in their order. A queue whose stream is
    /// gone takes none of them: they keep their place for the session
    /// after. Each ticket the link holds a waiter for is asked again
    /// ([`State::asks_again`]). None where the session was let go
    /// meanwhile.
    fn start(
        self: &Arc<Self>,
        session: u64,
        welcome: Welcome,
        term: u64,
        controller: impl Stream<Item = Result<ControllerFrame, Status>> + Send + 'static,
        decisions: impl Stream<Item = Result<DecideAnswer, Status>> + Send + 'static,
    ) -> Option<[JoinHandle<()>; 2]> {
        let (stopped, line) = {
            let mut state = self.state.lock();
            if state.session != session {
                return None;
            }
            let mut open = state.seated.take()?;
            // The grace period the waiting reports' leases lived under.
            let grace = Duration::from_millis(u64::from(state.welcome.grace_period_ms));
            let mut line = mem::take(&mut state.line);
            while let Some((made, frame)) = line.pop_front() {
                let late = made.elapsed() >= grace;
                let lease = ended(&frame);
                // The line is no longer than half the session's queue, so
                // only a queue whose stream is gone refuses. What it
                // refuses waits for the next session with the rest, as a
                // report made on this one does.
                if let Err(refused) = open.reports.try_send(waited(frame, late)) {
                    line.push_front((made, refused.into_inner()));
                    state.line = mem::take(&mut line);
                    break;
                }
                state.left(lease);
            }
            if term >= state.floor {
                state.floor = term;
                open.credit = welcome.decide_window;
            }
            state.unpaged = false;
            state.welcome = Arc::new(welcome);
            state.open = Some(open);
            state.ended = None;
            state.asks_again();
            (state.stopped.clone(), line)
        };
        // The line's buffer is freed outside the lock.
        drop(line);
        Some([
            self.reader(
                session,
                stopped.clone(),
                controller,
                Self::read_session,
                SESSION_ENDED,
            ),
            self.reader(session, stopped, decisions, Self::read_decide, DECIDE_ENDED),
        ])
    }

    fn stands(&self) -> bool {
        self.state.lock().open.is_some()
    }

    /// Takes the queues and waiters of the session `session` together,
    /// then drops them outside the lock. Neither stream can send new
    /// frames past this point. The end that takes them writes why: a later
    /// end finds none, and its cause is dropped. So is the end of a
    /// session that is not the one seated last.
    fn end(mut state: MutexGuard<'_, State>, session: u64, why: Error) {
        let open = if state.session == session {
            state.close(why)
        } else {
            None
        };
        drop(state);
        drop(open);
    }

    /// The hello of the link's next session, and the pages behind it. The
    /// hello states the generation the holder took last, and lists the
    /// vetoes that stand with the time each has left. A veto whose end
    /// passed leaves the table here.
    ///
    /// Where the session's controller reads pages ([`State::listed`]) the
    /// hello counts the sides the link holds, a pair's lease as two, and
    /// the pages list them:
    /// [`PAGE_LEASES`] a page at most and a frame's bound as encoded. The
    /// table is copied under the lock, and the frames are made outside it.
    /// A side is listed dispatched where its `Dispatched` was reported, on
    /// the worker that report named, and waiting on the first target of
    /// its pick otherwise. A pair's decode that no call issued is listed
    /// chosen, on the decode its first decision named.
    ///
    /// The hello counts the link's pins too ([`Pins`]), and pages of their
    /// own list them behind the leases, [`PAGE_PINS`] a page at most. The
    /// last page of all says so.
    ///
    /// The hello says whether it and its pages state all the link holds
    /// (`Hello.resume`, the last word of [`State::listed`]). Behind one
    /// that says so and counts nothing, its controller releases each
    /// dispatched side it still holds of the gateway, those of an earlier
    /// process under the gateway's name among them.
    ///
    /// Each side and each pin states the key of its worker, where the
    /// link's keys hold it ([`Keys`]): read under the keys' own lock,
    /// behind the state's.
    fn hello(&self, gateway_id: &str, floor: u64, offered: u32) -> Vec<GatewayFrame> {
        let now = Instant::now();
        let (generation, vetoes, (held, mut pins, states_all)) = {
            let mut state = self.state.lock();
            state.vetoes.retain(|_, end| *end > now);
            let vetoes = state
                .vetoes
                .iter()
                .map(|(&(worker, kind), end)| VetoAssertion {
                    worker_id: worker.0,
                    kind: kind.into(),
                    remaining_micros: micros(end.duration_since(now)),
                })
                .collect();
            (state.generation, vetoes, state.listed(offered, now))
        };
        let mut first = hello(gateway_id, floor, generation, vetoes);
        if let Some(gateway_frame::Frame::Hello(said)) = &mut first.frame {
            said.lease_count = u32::try_from(held.len()).unwrap_or(u32::MAX);
            said.pin_count = u32::try_from(pins.len()).unwrap_or(u32::MAX);
            said.resume = states_all;
        }
        let mut pages = Vec::new();
        let (mut page, mut size) = (HelloPage::default(), 0);
        let keys = self.keys.lock();
        for (at, lease) in held.iter().enumerate() {
            let mut said = lease.asserted(now);
            said.worker_key = keys.of(said.worker_id);
            let body = said.encoded_len();
            // An entry of the page's list, with its tag and its length.
            size += 1 + length_delimiter_len(body) + body;
            page.leases.push(said);
            // The page leaves where one entry more could pass a bound.
            let whole = page.leases.len() == PAGE_LEASES || size + ENTRY_MAX > MAX_FRAME;
            if whole || at + 1 == held.len() {
                pages.push(mem::take(&mut page));
                size = 0;
            }
        }
        for pin in &mut pins {
            pin.worker_key = keys.of(pin.worker_id);
        }
        drop(keys);
        for listed in pins.chunks(PAGE_PINS) {
            pages.push(HelloPage {
                pins: listed.to_vec(),
                ..HelloPage::default()
            });
        }
        if let Some(last) = pages.last_mut() {
            last.last = true;
        }
        let mut seq = first.seq;
        let mut frames = vec![first];
        for page in pages {
            seq += 1;
            frames.push(numbered(seq, floor, gateway_frame::Frame::HelloPage(page)));
        }
        frames
    }

    /// A veto's write: the table first, then a frame ([`Link::veto`]).
    /// `window` is the crate's own saying of a breaker's open window, said
    /// once a window ([`Link::veto_window`]), with the workers it is said
    /// beside and the session they were found under. Nothing is written
    /// where that session no longer stands, or where the table holds that
    /// veto to the same end or a later one, or a veto of any kind on one
    /// of those workers.
    fn veto(
        &self,
        worker: WorkerId,
        kind: gateway_veto::Kind,
        standing: Duration,
        window: Option<(&[WorkerId], u64)>,
    ) -> Result<(), VetoRefused> {
        if kind == gateway_veto::Kind::Unspecified {
            return Err(VetoRefused::NoKind);
        }
        // Zero alone lifts: a shorter length than the field counts is said
        // as the least it counts.
        let for_micros = if standing.is_zero() {
            0
        } else {
            micros(standing).max(1)
        };
        let key = (worker, kind);
        let now = Instant::now();
        let mut state = self.state.lock();
        // A window's veto was counted by one session's welcome, and that
        // session takes it or none does. A session stands under the number
        // seated last, and this lock seats and starts each.
        if window.is_some_and(|(_, session)| state.open.is_none() || state.session != session) {
            return Ok(());
        }
        // The table first, a queue second. A hello built behind this lists
        // the veto, and a session seated ahead of it takes the frame: the
        // controller is told by one of them, or by both.
        if for_micros == 0 {
            state.vetoes.remove(&key);
        } else {
            let end = now + Duration::from_micros(for_micros.into());
            // One frame a window: the table holds this window's veto, to
            // an end inside the grain of this one, or a later veto.
            let stands = |held: &Instant| *held + WINDOW_GRAIN >= end;
            if window.is_some() && state.vetoes.get(&key).is_some_and(stands) {
                return Ok(());
            }
            // A window's veto is said beside workers that bear no veto of
            // any kind: read here, under the lock of the write.
            let vetoed = |row: &WorkerId| state.vetoed(*row, now);
            if window.is_some_and(|(beside, _)| beside.iter().any(vetoed)) {
                return Ok(());
            }
            if state.vetoes.len() >= VETOES_MAX && !state.vetoes.contains_key(&key) {
                state.vetoes.retain(|_, end| *end > now);
                if state.vetoes.len() >= VETOES_MAX {
                    return Err(VetoRefused::Full);
                }
            }
            state.vetoes.insert(key, end);
        }
        let frame = gateway_frame::Frame::Veto(GatewayVeto {
            worker_id: worker.0,
            kind: kind.into(),
            for_micros,
            clear: for_micros == 0,
        });
        // The seated session's queue leaves behind its hello, so a veto
        // said ahead of the welcome is lost by neither. That queue keeps
        // the line's room free: the session's start sends the reports that
        // waited first, and counts on that room. A veto waits for no
        // session: the next hello lists what stands.
        let (queue, spare) = match (state.open.as_ref(), state.seated.as_ref()) {
            (Some(open), _) => (&open.reports, 0),
            (None, Some(seated)) => (&seated.reports, LINE),
            (None, None) => return Ok(()),
        };
        let sent = if queue.capacity() > spare {
            queue.try_send(frame)
        } else {
            Err(mpsc::error::TrySendError::Full(frame))
        };
        if !matches!(sent, Err(mpsc::error::TrySendError::Full(_))) {
            return Ok(());
        }
        // A queue with no room to spare ends the session, as a full one
        // does under a report. One whose welcome has not come is let go.
        let gone = (state.close(Error::FrameQueueFull), state.seated.take());
        drop(state);
        drop(gone);
        Ok(())
    }

    /// Why the session `session` did not start: the link's next dial took
    /// its place, or a veto said ahead of its welcome met a queue with no
    /// room to spare and let it go.
    fn unstarted(&self, session: u64) -> Error {
        if self.state.lock().session == session {
            Error::FrameQueueFull
        } else {
            Error::Redialed
        }
    }

    fn spec_ack(&self, generation: u64, taken: Result<(), String>) {
        let mut state = self.state.lock();
        if taken.is_ok() {
            state.generation = generation;
        }
        let frame = gateway_frame::Frame::SpecAck(SpecAck {
            generation,
            accepted: taken.is_ok(),
            error: taken.err().unwrap_or_default(),
        });
        // An answer waits for no session: the next hello states what the
        // holder runs.
        let Some(open) = state.open.as_ref() else {
            return;
        };
        // A full queue ends the session, as it does under a report.
        if let Err(mpsc::error::TrySendError::Full(_)) = open.reports.try_send(frame) {
            let full = state.close(Error::FrameQueueFull);
            drop(state);
            drop(full);
        }
    }

    /// Queues `frame`, and keeps the table of the sides a hello lists by
    /// it. A dispatch marks its side with the target it names, in a queue
    /// or in the line: the request was sent, whenever the controller hears
    /// of it. Where the side's lease states a session key, that target is
    /// the key's pin from here on ([`Pins::sent`]). An end takes its side
    /// out of the table where a session's queue takes the report: one that
    /// waits in the line stays listed, so the next session's controller
    /// holds the side when its end comes.
    fn report(&self, frame: gateway_frame::Frame) {
        let mut state = self.state.lock();
        if let gateway_frame::Frame::Dispatched(sent) = &frame {
            let held = match sent.side() {
                Side::Decode => {
                    let decode = state.decodes.get_mut(&sent.lease_id);
                    decode.map(|decode| &mut decode.side)
                }
                // An encode's dispatch is of no side the table holds.
                Side::Encode => None,
                _ => state.leases.get_mut(&sent.lease_id),
            };
            let named = held.and_then(|held| held.dispatched(sent.target_index));
            if let Some((key, target)) = named.filter(|(key, _)| *key != 0) {
                state.pins.sent(key, target, Instant::now());
            }
        }
        let lease = ended(&frame);
        let Some(open) = state.open.as_ref() else {
            state.wait(frame);
            return;
        };
        match open.reports.try_send(frame) {
            Ok(()) => state.left(lease),
            // The session took no report for as long as its queue covers:
            // it ends, and this report waits for the next one.
            Err(mpsc::error::TrySendError::Full(frame)) => {
                let full = state.close(Error::FrameQueueFull);
                state.wait(frame);
                drop(state);
                drop(full);
            }
            // The session's stream is gone, and its reader has yet to say
            // so.
            Err(mpsc::error::TrySendError::Closed(frame)) => state.wait(frame),
        }
    }

    /// [`Link::tell`], under the one lock every report is queued under.
    fn tell(&self, frame: gateway_frame::Frame) {
        let state = self.state.lock();
        let Some(open) = state.open.as_ref() else {
            return;
        };
        // The reports keep half of the queue: a tell takes none of it.
        let queue = &open.reports;
        if queue.capacity() > queue.max_capacity() / 2 {
            // A queue whose stream is gone takes nothing.
            let _ = queue.try_send(frame);
        }
    }

    /// [`Self::queued`] for an ask that waits inside its call: its record
    /// borrows this state. In line: the call is the registration's alone.
    #[inline(always)]
    fn begin(
        &self,
        request: DecideRequest,
        deadline: Option<Instant>,
        cut: usize,
    ) -> Result<Pending<&Self>, DecisionUnavailable> {
        let (session, id, answer) = self.queued(request, deadline, cut)?;
        Ok(Pending {
            shared: self,
            session,
            id,
            deadline,
            answer,
        })
    }

    /// Registers the ask of `request` under `deadline` and queues its
    /// frame. It answers the session the ask went out on, its id and the
    /// end its answer comes to. An asker's record keeps the three under
    /// its own hold of this state ([`Pending`]): a borrow for an ask that
    /// waits inside its call, and a count of the state for one that
    /// outlives the call ([`Kept`]). So one body registers an ask under
    /// either hold.
    fn queued(
        &self,
        mut request: DecideRequest,
        deadline: Option<Instant>,
        mut cut: usize,
    ) -> Result<(u64, Id, oneshot::Receiver<Answer>), DecisionUnavailable> {
        let mut state = self.state.lock();
        let state = &mut *state;
        let protocol = state.welcome.protocol;
        let open = state.open.as_mut().ok_or(DecisionUnavailable::Ended)?;
        // A controller on a protocol that reads no demand would decide the
        // request among the workers its demand rules out: it is sent none.
        // Neither is one whose welcome chose a version the hello did not
        // offer. Read under the lock the ask is queued under, so the welcome
        // is the one of the session that takes the frame.
        if !reads_demands(protocol) && states_demand(&request) {
            return Err(DecisionUnavailable::Unsent(Error::OutOfRange("demands")));
        }
        // Such a controller may predate a decode call's word, and would
        // decide the frame that names a lease as a new pair's.
        if !reads_demands(protocol) && request.decode_of.is_some() {
            return Err(DecisionUnavailable::Unsent(Error::OutOfRange("decode_of")));
        }
        // A controller on a protocol that reads no named profile holds no
        // document that lets a request name one: it decides the request by
        // its binding's profile, as it would with the field unread. The
        // name leaves the frame, which only shrinks under its fitted size.
        if !reads_names(protocol) {
            request.named_profile.clear();
        }
        if open.pending.contains_key(request.request_id.as_slice()) {
            return Err(DecisionUnavailable::InFlight);
        }
        if open.credit == 0 {
            return Err(DecisionUnavailable::NoCredit);
        }
        let id = Id::of(request.request_id.as_slice());
        // The word of an ask sent again leaves with the frame queued under
        // its id, once. An ask refused above, or by a queue that is gone,
        // keeps the id for the next one.
        let again = state.unanswered.holds(&id);
        if again && !request.again {
            request.again = true;
            // The frame was fitted without the word. Its two bytes can take
            // a frame at the call's size over it, and a frame over the size
            // ends the stream: the frame is fitted again with them.
            cut += fit(&mut request).map_err(DecisionUnavailable::Unsent)?;
        }
        let back = request.decode_of.filter(|_| request.again);
        if open.requests.send(request).is_err() {
            return Err(DecisionUnavailable::Ended);
        }
        if again {
            state.unanswered.said(id.as_slice());
        }
        // The word beside a decode call takes that side's last issue back.
        if let Some(decode) = back.and_then(|lease| state.decodes.get_mut(&lease)) {
            decode.taken_back();
        }
        open.credit -= 1;
        // A reader takes this same lock before it can deliver an answer.
        let (sender, answer) = oneshot::channel();
        open.pending.insert(
            id.clone(),
            Waiting {
                deadline,
                answer: Some(sender),
                answered: false,
            },
        );
        // The cut of an ask is counted once the ask is queued.
        state.cut += cut;
        Ok((state.session, id, answer))
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "dropping the link closes its streams and wakes both readers"
    )]
    fn reader<T>(
        self: &Arc<Self>,
        session: u64,
        mut stopped: watch::Receiver<()>,
        frames: impl Stream<Item = Result<T, Status>> + Send + 'static,
        read: fn(&Self, u64, T),
        clean_end: &'static str,
    ) -> JoinHandle<()>
    where
        T: Send + 'static,
    {
        // The readers hold the link only while handling a frame. Dropping
        // the last handle drops the queues and wakes both readers.
        let shared = Arc::downgrade(self);
        tokio::spawn(async move {
            let mut frames = pin!(frames);
            loop {
                let next = tokio::select! {
                    biased;
                    _ = stopped.changed() => break,
                    next = frames.next() => next,
                };
                let Some(shared) = shared.upgrade() else {
                    break;
                };
                let status = match next {
                    Some(Ok(frame)) => {
                        read(&shared, session, frame);
                        continue;
                    }
                    Some(Err(status)) => status,
                    None => Status::ok(clean_end),
                };
                Self::end(shared.state.lock(), session, status.into());
                break;
            }
        })
    }

    fn read_session(&self, session: u64, frame: ControllerFrame) {
        let mut state = self.state.lock();
        // A frame its reader held across its session's end.
        if state.session != session {
            return;
        }
        let (term, floor) = (frame.term, state.floor);
        if state.observe(term).is_none() {
            Self::end(state, session, Error::BelowFloor { term, floor });
            return;
        }
        match frame.frame {
            Some(controller_frame::Frame::NotLeader(told)) => {
                Self::end(state, session, Error::NotLeader(told.leader_address));
            }
            // The holder reads the last push: a later one replaces it. The
            // one it replaced is freed outside the lock.
            Some(controller_frame::Frame::Spec(push)) => {
                let before = self.spec.send_replace(Some(Arc::new(push)));
                drop(state);
                drop(before);
            }
            // The turns of tickets this host holds. A turn the link has no
            // room to keep ends the session, as a full report queue does.
            // The next session is told every turn that stands again, so
            // the turns kept here go with this one.
            Some(controller_frame::Frame::Turns(turns)) => {
                let now = Instant::now();
                if !turns.tickets.into_iter().all(|id| state.turn(id, now)) {
                    state.turned.clear();
                    Self::end(state, session, Error::FrameQueueFull);
                }
            }
            _ => {}
        }
    }

    fn read_decide(&self, session: u64, frame: DecideAnswer) {
        let mut state = self.state.lock();
        // A frame its reader held across its session's end. The next
        // session's credit and asks are none of its.
        if state.session != session {
            return;
        }
        let (term, floor) = (frame.term, state.floor);
        let Some(open) = state.observe(term) else {
            Self::end(state, session, Error::BelowFloor { term, floor });
            return;
        };
        let answer = match frame.answer {
            Some(decide_answer::Answer::Credit(credit)) => {
                open.credit = open.credit.saturating_add(credit.window);
                return;
            }
            Some(decide_answer::Answer::Decision(decision)) => {
                Answer::Decision(decision, frame.encode)
            }
            Some(decide_answer::Answer::Busy(busy)) if busy.reason() != busy::Reason::NotLeader => {
                Answer::Busy(busy)
            }
            Some(decide_answer::Answer::Busy(_)) => {
                Self::end(state, session, Error::NotLeader(String::new()));
                return;
            }
            None => {
                let nothing = "an answer of the decide stream carries nothing";
                Self::end(state, session, Error::NoDecision(nothing.to_owned()));
                return;
            }
        };
        let id = frame.request_id.as_slice();
        // A lease its asker takes is held from here, for the next hello's
        // pages: read ahead of the hand-over, entered behind it. An asker
        // that leaves with no handle gives the lease back by a report,
        // which takes the entry out.
        let held = match &answer {
            Answer::Decision(decision, _) => {
                let asked = open.pending.get_key_value(id);
                asked.and_then(|(request, _)| Held::of(decision, request))
            }
            Answer::Busy(_) => None,
        };
        let waiting = open.pending.get_mut(id);
        // An asker that left ahead of this answer kept its id for it.
        let left = waiting.as_ref().is_some_and(|waiting| waiting.left());
        let undelivered = match waiting.and_then(Waiting::take) {
            Some(sender) => sender.send(answer).err(),
            None => Some(answer),
        };
        if left {
            open.pending.remove(id);
        }
        if let (Some((lease, own, decode)), None) = (held, &undelivered) {
            state.enter(lease, own, decode);
        }
        drop(state);
        if let Some(Answer::Decision(decision, _)) = undelivered {
            self.release(decision);
        }
    }

    fn release(&self, decision: Decision) {
        let mut leases = decision.leases.iter().peekable();
        while let Some(lease) = leases.next() {
            // A pair's two sides come under one id. One frame that names no
            // side gives back both bookings, whatever label each came
            // under.
            let pair = leases.next_if(|next| next.id == lease.id).is_some();
            let side = if pair {
                Side::Unspecified
            } else {
                lease.side()
            };
            let frame = gateway_frame::Frame::Released(Released {
                what: Some(released::What::LeaseId(lease.id)),
                reason: released::Reason::LateDecision.into(),
                // An unknown side gives back the whole lease.
                side: side.into(),
            });
            self.report(frame);
        }
        // A queue bears no lease: its ticket is given up by name where no
        // request of this host waits on it ([`Link::waited_on`]). A ticket
        // on file here is its request's still, which asks again with it.
        // The link lets the ticket go, as where its host gives one up: a
        // turn that crosses the word takes no place among the turns kept.
        if let Some(decision::Outcome::Queue(queue)) = &decision.outcome {
            let ticket = queue.ticket;
            if ticket != 0 && !self.waited_on(ticket) {
                self.lets_go(ticket);
                self.report(gateway_frame::Frame::Released(Released {
                    what: Some(released::What::Ticket(ticket)),
                    reason: released::Reason::LateDecision.into(),
                    side: Side::Unspecified.into(),
                }));
            }
        }
    }

    fn waited_on(&self, id: u64) -> bool {
        self.state.lock().tickets.contains_key(&id)
    }

    /// [`Link::lets_go`], for the link's own reader too: it gives up the
    /// ticket of a late queue ([`Self::release`]).
    fn lets_go(&self, id: u64) {
        let mut state = self.state.lock();
        state.tickets.remove(&id);
        state.turned.retain(|(told, _)| *told != id);
        state.gone.push_front(id);
        state.gone.truncate(TURNS);
    }
}

/// An asker's record of one ask that is out. `S` is its hold of the
/// link's state: a borrow for an ask that waits inside its call, and a
/// count of the state for one that outlives the call ([`Kept`]).
#[derive(Debug)]
struct Pending<S: Deref<Target = Shared>> {
    shared: S,
    // The session the ask went out on.
    session: u64,
    id: Id,
    // The deadline the ask was registered under, or the earlier one the
    // asker of a kept ask held its wait to.
    deadline: Option<Instant>,
    answer: oneshot::Receiver<Answer>,
}

impl<S: Deref<Target = Shared>> Pending<S> {
    /// Waits for the ask's answer, to the deadline it was registered
    /// under. No answer by then is [`DecisionUnavailable::Late`]. A
    /// session's end that the wait sees first is
    /// [`DecisionUnavailable::Ended`].
    ///
    /// The wait takes the record by value. So the asker leaves at every
    /// end of the wait: with its answer, at its deadline, at its session's
    /// end, or where its caller drops the wait. An id it leaves ahead of
    /// its answer stays taken until that answer arrives.
    async fn wait(mut self) -> Result<Answer, DecisionUnavailable> {
        let answer = match self.deadline {
            Some(at) => timeout_at(at, &mut self.answer)
                .await
                .map_err(|_| DecisionUnavailable::Late)?,
            None => (&mut self.answer).await,
        };
        answer.map_err(|_| DecisionUnavailable::Ended)
    }
}

impl<S: Deref<Target = Shared>> Drop for Pending<S> {
    fn drop(&mut self) {
        self.answer.close();
        let mut state = self.shared.state.lock();
        // A later session's table holds nothing of this ask.
        let own = state.session == self.session;
        if let Some(open) = state.open.as_mut().filter(|_| own) {
            match open.pending.get_mut(self.id.as_slice()) {
                // The asker leaves ahead of its answer. The id stays taken
                // until that answer arrives: an ask under it in between
                // would take an answer made for this one.
                Some(waiting) if !waiting.answered => waiting.answer = None,
                _ => {
                    open.pending.remove(self.id.as_slice());
                }
            }
        }
        drop(state);
        // A send that won the race with close may still be in the channel.
        if let Ok(Answer::Decision(decision, _)) = self.answer.try_recv() {
            self.shared.release(decision);
        }
    }
}

/// An asker's record of an ask that outlived the wait its asker gave it
/// ([`Link::ask_keeping`]): the ask is out still, its id is taken, and
/// its answer comes to this record. It holds the link's state by count
/// and borrows nothing, so a request keeps it between two calls. Dropped
/// ahead of its answer, the asker leaves as at any ask's end: the id
/// stays taken until the answer arrives, and the link gives that answer
/// back as late.
#[derive(Debug)]
pub(crate) struct Kept(Pending<Arc<Shared>>);

impl Kept {
    /// Holds the kept ask to `left` from this call, where the deadline it
    /// was registered under comes later: its asker has no longer. The
    /// wait ends there, and the link takes no answer for the asker behind
    /// it: one that comes later is given back as late, as behind any
    /// ask's time. The id stays taken until that answer arrives.
    pub(crate) fn held_to(&mut self, left: Duration) {
        let Some(by) = Instant::now().checked_add(left) else {
            return;
        };
        let held = self.0.deadline.map_or(by, |at| at.min(by));
        self.0.deadline = Some(held);
        let mut state = self.0.shared.state.lock();
        // A later session's table holds nothing of this ask.
        let own = state.session == self.0.session;
        let open = state.open.as_mut().filter(|_| own);
        let waiting = open.and_then(|open| open.pending.get_mut(self.0.id.as_slice()));
        if let Some(waiting) = waiting {
            waiting.deadline = Some(held);
        }
    }

    /// Waits for the kept ask's answer, to the deadline the ask was
    /// registered under: the time its frame states, or the wait its
    /// asker held it to ([`Self::held_to`]). No answer by then is
    /// [`DecisionUnavailable::Late`], and a session's end that the wait
    /// sees first is [`DecisionUnavailable::Ended`]. The asker leaves at
    /// every end of the wait ([`Pending::wait`]).
    pub(crate) async fn wait(
        self,
    ) -> Result<(Decision, Option<EncodePlaced>), DecisionUnavailable> {
        match self.0.wait().await? {
            Answer::Decision(decision, encode) => Ok((decision, encode)),
            Answer::Busy(busy) => Err(DecisionUnavailable::Busy(busy)),
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/client/link/tests.rs"]
pub(super) mod tests;
