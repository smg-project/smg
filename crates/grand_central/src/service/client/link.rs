//! A host's link to its controller. The session takes lifecycle reports and
//! one decide stream carries the host's concurrent asks. A watch opens on
//! the same channel in a stream of its own.

use std::{
    collections::{hash_map::Entry, BTreeSet, VecDeque},
    sync::Arc,
    time::Duration,
};

use rustc_hash::FxHashMap;
use tokio::{
    sync::{mpsc, oneshot, watch},
    time::Instant,
};
use tonic::{transport::Endpoint, Code};
use tracing::warn;

use self::{
    records::{ended, Decode, Held, Id, Pins, Unanswered},
    session::{Pending, Shared},
};
use super::{
    dial_leader, fit, kept_alive, reads_demands, Answer, Decide, Error, Session, Stub, VetoRefused,
    Watch, ANSWER_WAIT,
};
use crate::{
    engine::{
        framework::admission::put_out::Mark,
        in_process::Waiter,
        view::{Phase, WorkerId},
    },
    service::{
        proto::{
            gateway_frame, gateway_veto, Busy, DecideRequest, Decision, Demands, EncodePlaced, Pin,
            Side, SpecPush, WatchWorkersRequest, Welcome,
        },
        protocol::{
            frame_ranges::{self, Refusal, HELLO_LEASES, MAX_REQUEST_ID},
            gateway_id, PAGED_FROM, PAGE_NAMED,
        },
    },
    store::GatewayId,
    tracking::lease::DISPATCH_TTL,
};

mod records;
mod session;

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
///
/// [`MAX_FRAME`]: crate::service::protocol::frame_ranges::MAX_FRAME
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
/// ([`Link::lets_go`]). As many tickets it names that their askers were
/// handed and no waiter is filed under yet ([`State::answered`]).
const TURNS: usize = 1_024;

/// How long behind a ticket's longest wait a link counts a ticket that no
/// waiter is filed under ([`State::answered`]): as long as its controller
/// can hold it. A controller ends a ticket that nobody takes up one
/// dispatch deadline behind that wait, and a turn told by then one more
/// behind the turn, each at a pass a second. Three cover both and the
/// passes.
const TICKET_KEPT: Duration = Duration::from_secs(3 * DISPATCH_TTL.as_secs());

/// The workers one generation of the keys of those that left holds at most
/// ([`Keys`]): as many keys as a store files as gone.
///
/// [`Keys`]: records::Keys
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
        let _turn = shared.turn().await;
        let endpoint = kept_alive(endpoint);
        let (mut stub, floor, offered) =
            dial_leader(endpoint.connect(), gateway_id, ANSWER_WAIT).await?;
        let (report, reports) = mpsc::channel(FRAME_QUEUE);
        let (request, requests) = mpsc::unbounded_channel();
        // Dropped ahead of the session's start, by an open that failed or
        // by a caller that left, the seat lets its session go.
        let (seat, floor) = shared.seat(stub.clone(), floor, report, request);
        let session = seat.session();
        let first = shared.hello(gateway_id, floor, offered);
        let frames = shared.session_frames(session, first, reports);
        // A controller that refuses the pages ahead of its welcome is sent
        // none by the next hello.
        let (controller, welcome, term, gateways) =
            Session::welcomed(&mut stub, frames, floor, ANSWER_WAIT)
                .await
                .inspect_err(|why| shared.state().refused(why))?;
        // The welcome stated its controller's count: kept here, since a
        // decide stream that fails to open starts no session.
        shared.welcomed(session, term, gateways);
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
        Arc::clone(&self.shared.state().welcome)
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
        later && reads_demands(self.shared.state().welcome.protocol)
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
        self.shared.state().ended.clone()
    }

    /// Waits for the end of the session that stands, or of one whose
    /// welcome has not come. Returns at once where there is neither.
    pub async fn closed(&self) {
        let mut stopped = self.shared.state().stopped.clone();
        let _ = stopped.changed().await;
    }

    /// The reports the line dropped at its bound, each the oldest of a
    /// full line ([`Self::queue_frame`]).
    pub fn frames_dropped(&self) -> usize {
        self.shared.state().dropped
    }

    /// The documents the controller pushes over this link, for its holder.
    /// The reader's first read answers the last push the link read, where
    /// one came ahead of it. The welcome states the generation that stands
    /// at the controller ([`Self::welcome`]).
    pub fn spec_pushes(&self) -> SpecPushes {
        let mut last = self.shared.spec_pushes();
        if last.borrow().is_some() {
            last.mark_changed();
        }
        SpecPushes { last }
    }

    /// The count of gateways that the controller stated last over this
    /// link (`ControllerFrame.gateways`), for the reader of its pushes
    /// ([`apply_pushes`](super::apply_pushes)): 0 until a frame states
    /// one. The link reads it off every frame of a session, the welcome
    /// first, where the frame's term stands at or above the floor. A
    /// welcome's count is kept though the decide stream behind it fails
    /// to open, and no session starts. A frame that states 0, or none,
    /// leaves the count before standing, and so does the end of a
    /// session. The answer has seen the count that stands: its holder
    /// reads that one first, and wakes at each count that differs from
    /// the one before.
    ///
    /// A controller that states its count writes the field on every
    /// frame, 0 where it holds none yet: a link that holds no count awaits
    /// one while such a session stands. A welcome that states no count at
    /// all is of a build before the field, whose controller states none
    /// ever. There the count reads one at once, whatever the link held:
    /// the gateway is one host alone, and the link says so in one line.
    /// It reads one too where the link holds no count and no session
    /// stood for one grace period, the one that its last welcome stated.
    /// A count that a later frame states takes that one's place.
    pub(crate) fn gateways(&self) -> watch::Receiver<u32> {
        self.shared.gateways()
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
            .state()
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
        self.shared.state().floor
    }

    /// The block hashes the link cut from the tails of the asks it queued,
    /// each cut to fit its ask in a frame: the count the contract has a
    /// sender keep on its own side.
    pub fn hashes_cut(&self) -> usize {
        self.shared.state().cut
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
        // The asker does not leave at `budget`: its record holds the
        // link's state by count and outlives this wait, which reads the
        // record's end by reference.
        let mut pending = self.shared.begin_kept(request, registered, cut)?;
        let answer = pending.answered_by(now.checked_add(budget)).await;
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

    /// The wait of the request that the lease of number `lease` was
    /// issued for, for a host that takes it: the mark that its
    /// controller's `Preempt` takes where the frame names the lease. The
    /// link keeps the mark beside the lease, until the report of the
    /// lease's end leaves it, and ends the mark there: a frame read beside
    /// that end takes nothing. A pair and an encode request are one request
    /// under one lease of two sides: both sides bear the one mark, and the
    /// frame finds it while either stands.
    ///
    /// `None` for a lease the link holds no more, and for one a hello
    /// lists nothing of: a lease whose own side is an encoder's, which no
    /// controller of this crate issues. The wait is handed out whatever
    /// version the link's session speaks: under a controller of a build
    /// that sends no such frame it never ends.
    pub(crate) fn waits_put_out(&self, lease: u64) -> Option<Arc<Mark>> {
        self.shared.waits_put_out(lease)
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
        self.shared.say_breaker();
    }

    /// Whether the host turned the saying of its breaker vetoes on
    /// ([`Self::say_breaker_vetoes`]): one relaxed load, and no lock.
    pub(crate) fn says_breaker_vetoes(&self) -> bool {
        self.shared.says_breaker()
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
        self.shared.state().vetoed(worker, Instant::now())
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
        self.shared.state().gateway()
    }

    /// The session that stands, by its number, beside the key of the
    /// gateway this link is under it ([`Self::gateway`]): one lock reads
    /// both. A veto the crate says is counted by that key and said under
    /// that session ([`Self::veto_window`]). `None` while no session
    /// stands. From a session's end to the next one's welcome the link
    /// keeps the welcome of the last one, and nothing is counted by it.
    pub(crate) fn standing_session(&self) -> Option<(u64, Option<GatewayId>)> {
        let state = self.shared.state();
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
        let state = self.shared.state();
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
    ///
    /// The link has counted the ticket since it read the answer
    /// ([`State::answered`]). The waiter stands for it from here.
    pub(crate) fn holds(&self, id: u64, waiter: &Arc<Waiter>) {
        let mut state = self.shared.state();
        state.unfiled.retain(|(read, _)| *read != id);
        state.files(id, waiter);
        state.roomless.remove(&id);
    }

    /// [`Self::holds`] for a ticket its host minted itself, whose ask
    /// found the stream with no credit: the waiter is told to ask again
    /// as soon as the link has room, at the credit its controller grants
    /// ([`State::has_room`]). Where the stream holds credit by now, its
    /// grant came between that ask and this call, and the waiter is told
    /// here. No answer named such a ticket, so the link counted none to
    /// clear here ([`State::answered`]).
    pub(crate) fn holds_for_room(&self, id: u64, waiter: &Arc<Waiter>) {
        let mut state = self.shared.state();
        state.files(id, waiter);
        if state.open.as_ref().is_some_and(|open| open.credit > 0) {
            state.roomless.remove(&id);
            waiter.turned();
        } else {
            state.roomless.insert(id);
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
        let mut state = self.shared.state();
        state.tickets.remove(&id);
        state.roomless.remove(&id);
    }

    /// The keeper's word of one event its watch laid ([`Keys`]): the row
    /// `left` stands in its list of workers no more, and the row `laid`
    /// entered it, with the fingerprint of the registration key that row
    /// states. A replacement says both, a removal the first and a
    /// registration the second. One lock of the keys.
    ///
    /// [`Keys`]: records::Keys
    pub(crate) fn key_row(&self, left: Option<WorkerId>, laid: Option<(WorkerId, u64)>) {
        let left = left.map(|left| left.0);
        let laid = laid.map(|(laid, key)| (laid.0, key));
        self.shared.key_row(left, laid);
    }

    /// The keeper's word of a snapshot its watch laid ([`Keys`]): `rows`
    /// are its list of workers whole, each with the fingerprint of the
    /// registration key it states. Every worker the keys listed that
    /// `rows` do not hold left the list. The table is made ahead of the
    /// lock.
    ///
    /// [`Keys`]: records::Keys
    pub(crate) fn key_rows(&self, rows: Vec<(WorkerId, u64)>) {
        let listed = rows.into_iter().map(|(row, key)| (row.0, key)).collect();
        self.shared.key_rows(listed);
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
    // The tickets of the queues that askers of this host were handed and
    // that no waiter is filed under yet, in the order their answers were
    // read, each with the instant behind which its controller holds it
    // no more ([`State::answered`]): [`TURNS`] of them at most.
    unfiled: VecDeque<(u64, Instant)>,
    // The latest of those instants of the tickets that left that list
    // for a newer one, while it is ahead.
    unfiled_until: Option<Instant>,
    // The turns told of tickets nobody waits on yet, each with the
    // instant it was told.
    turned: Vec<(u64, Instant)>,
    // The tickets the host let go last, the newest first.
    gone: VecDeque<u64>,
    // The tickets whose waiters wait for the link's room, by number: the
    // ask of each found the stream with no credit.
    roomless: BTreeSet<u64>,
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
        // A waiter that waited for room is told with the rest.
        self.roomless.clear();
    }

    /// Files `waiter` for the ticket of number `id` ([`Link::holds`]). A
    /// turn kept for the ticket is told it, and so is a word told of the
    /// ticket behind the end of the waiter before.
    fn files(&mut self, id: u64, waiter: &Arc<Waiter>) {
        let early = self.turned.iter().position(|(told, _)| *told == id);
        if let Some(early) = early {
            self.turned.swap_remove(early);
        }
        let filed = Filed {
            waiter: Arc::clone(waiter),
            turned: false,
        };
        let before = self.tickets.insert(id, filed);
        if early.is_some() || before.is_some_and(|before| before.turned) {
            waiter.turned();
        }
    }

    /// The stream holds credit again: the waiters that wait for the
    /// link's room are told to ask again, the lowest number first, one
    /// for each credit the stream holds ([`Link::holds_for_room`]). A
    /// waiter told so whose ask finds no credit after all waits for room
    /// again. One that ended already takes no word and no room: its host
    /// asks by itself. A waiter past the stream's credit waits for the
    /// next grant, and asks at its own pause's end at the latest.
    fn has_room(&mut self) {
        let mut room = self.open.as_ref().map_or(0, |open| open.credit);
        while room > 0 {
            let Some(id) = self.roomless.pop_first() else {
                return;
            };
            let told = |filed: &Filed| filed.waiter.turned();
            room -= u32::from(self.tickets.get(&id).is_some_and(told));
        }
    }

    /// An asker of this host was handed a queue under the ticket of number
    /// `id`: a request of the host has that ticket from here, though no
    /// waiter is filed under it yet. A hello made while the entry stands
    /// does not say that it states all the link holds ([`Self::listed`]):
    /// said there, the word would have its controller drop the ticket.
    ///
    /// The entry leaves where the asker files a waiter under the ticket
    /// ([`Link::holds`]) or lets it go ([`Link::lets_go`]). It stands no
    /// longer than `until`, which its reader sets [`TICKET_KEPT`] behind
    /// the end of the ticket's longest wait as the answer stated it. A
    /// turn told inside that wait stands at the controller behind it, so
    /// no entry ends while its controller can hold the ticket. A host
    /// that reads its answers off the link itself says neither word, and
    /// its entry ends there. An entry whose time has ended leaves at the
    /// next queue read so, the oldest first, and at the next hello. A
    /// ticket that a waiter is filed under is its request's already,
    /// which asked again with it, and gets no entry.
    ///
    /// The list names [`TURNS`] tickets at most. Past that the oldest
    /// leaves for the new one, and its `until` stays: a hello says no
    /// word until then, as that ticket may be its request's still.
    fn answered(&mut self, id: u64, until: Instant, now: Instant) {
        while self.unfiled.front().is_some_and(|(_, end)| *end <= now) {
            self.unfiled.pop_front();
        }
        if self.tickets.contains_key(&id) {
            return;
        }
        if self.unfiled.len() == TURNS {
            let oldest = self.unfiled.pop_front().map(|(_, end)| end);
            self.unfiled_until = self.unfiled_until.max(oldest);
        }
        self.unfiled.push_back((id, until));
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
    ///
    /// An end that joins the line leaves its side listed, and ends the
    /// wait that its lease's host took all the same ([`Self::waits`]): a
    /// frame read behind that end takes no mark. The end of one side of a
    /// pair ends the pair's wait here too: the pair runs on, and a later
    /// session names it in vain.
    fn wait(&mut self, frame: gateway_frame::Frame) {
        if self.line.len() == LINE {
            let dropped = self.line.pop_front();
            self.left(dropped.as_ref().and_then(|(_, frame)| ended(frame)));
            self.dropped += 1;
        }
        if let Some(wait) = ended(&frame).and_then(|(lease, _)| self.wait_of(lease)) {
            wait.ended();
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
            if let (Some(called), Some(held)) = (decode, self.decodes.get_mut(&lease)) {
                held.called(called);
            }
            return;
        };
        self.leases.insert(lease, own);
        if let Some(side) = decode {
            self.decodes.insert(lease, Decode::of(side));
        }
    }

    /// The host of the request under `lease` takes the wait for that
    /// request being put out ([`Link::waits_put_out`]): the mark of that
    /// wait, which each side of the lease keeps until it leaves the link.
    /// A single's lease is one side. A pair's is two under one id, and
    /// both bear the one mark: the prefill may leave first, and the
    /// controller names the lease while either side stands. The link ends
    /// the mark with the last side that bears it ([`Self::left`]), and at
    /// an end that waits in the line ([`Self::wait`]). `None` for a lease
    /// the link holds no side of.
    fn waits(&mut self, lease: u64) -> Option<Arc<Mark>> {
        let own = self.leases.get_mut(&lease).map(Held::waits);
        // A link that holds no pair reads no decode's table.
        if self.decodes.is_empty() {
            return own;
        }
        match self.decodes.get_mut(&lease) {
            Some(decode) => Some(decode.side.waits_as(own)),
            None => own,
        }
    }

    /// The mark of the wait that the host of the request under `lease`
    /// took, where it took one ([`Self::waits`]): off whichever side of the
    /// lease still stands.
    fn wait_of(&self, lease: u64) -> Option<Arc<Mark>> {
        let own = self.leases.get(&lease).and_then(Held::wait);
        own.or_else(|| {
            let decode = self.decodes.get(&lease)?;
            decode.side.wait()
        })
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
    ///
    /// The wait that the lease's host took ends with the last side that
    /// bore its mark ([`Self::waits`]): the request's placement ended. A
    /// frame's reader takes a mark outside the link's lock, so it can read
    /// the mark ahead of that end and swap behind it. That swap takes
    /// nothing: a host that asks for its first byte behind the end of its
    /// placement reads that the byte may go. A pair's mark stands while
    /// either side does.
    fn left(&mut self, ended: Option<(u64, Side)>) {
        let Some((lease, side)) = ended else {
            return;
        };
        // The mark that a side which leaves here bore.
        let mut wait = None;
        match side {
            Side::Single | Side::Prefill | Side::Unspecified => {
                wait = self.leases.remove(&lease).as_ref().and_then(Held::wait);
            }
            Side::Decode | Side::Encode => {
                if let Entry::Occupied(own) = self.leases.entry(lease) {
                    if own.get().single() {
                        wait = own.remove().wait();
                    }
                }
            }
        }
        // A link that holds no pair reads no decode's table at an end.
        if !self.decodes.is_empty() {
            wait = self.decode_left(lease, side).or(wait);
        }
        // No side of the lease bears the mark from here: no frame finds it.
        if let Some(wait) = wait.filter(|_| self.wait_of(lease).is_none()) {
            wait.ended();
        }
    }

    /// The decode's part of [`Self::left`], on a link that holds a pair:
    /// the mark that the decode bore, where its own end took it out. A
    /// decode that leaves with its prefill bore that prefill's mark.
    fn decode_left(&mut self, lease: u64, side: Side) -> Option<Arc<Mark>> {
        match side {
            Side::Decode | Side::Unspecified => {
                let decode = self.decodes.remove(&lease)?;
                decode.side.wait()
            }
            Side::Prefill => {
                if let Entry::Occupied(mut decode) = self.decodes.entry(lease) {
                    if !decode.get_mut().stays_behind_its_prefill() {
                        decode.remove();
                    }
                }
                None
            }
            Side::Single | Side::Encode => None,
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
    /// The last word says whether the hello states all the link holds,
    /// which may be nothing: its list is whole, and no request of the
    /// host has a ticket. A request has one from the read of the queue
    /// that names it ([`Self::answered`]), and waits on it once its
    /// waiter is filed ([`Link::holds`]). The hello says that word
    /// (`Hello.resume`), and a controller that reads it on a hello which
    /// counts nothing lets go what it holds of the gateway: its
    /// dispatched sides and its tickets. A list cut short for one of the
    /// three reasons is not whole. A hello counts no ticket, so a link
    /// that holds one says no word, whatever it lists: its controller
    /// then keeps the gateway's tickets, as a live request's place asks.
    fn listed(&mut self, offered: u32, now: Instant) -> (Vec<Held>, Vec<Pin>, bool) {
        self.leases.retain(|_, held| !held.lapsed(now));
        let own = &self.leases;
        self.decodes
            .retain(|lease, decode| own.contains_key(lease) || !decode.lapsed(now));
        let held = u32::try_from(self.leases.len() + self.decodes.len()).unwrap_or(u32::MAX);
        let read = offered >= PAGED_FROM && !self.unpaged;
        if read && held > HELLO_LEASES {
            warn!(held, "a hello lists no lease: the link holds too many");
        }
        let whole = read && held <= HELLO_LEASES;
        let (mut leases, mut pins) = (Vec::new(), Vec::new());
        if whole {
            let decodes = self.decodes.values().map(Decode::listed);
            leases = self.leases.values().cloned().chain(decodes).collect();
            pins = self.pins.listed(now);
        }
        self.paged = !(leases.is_empty() && pins.is_empty());
        self.unfiled.retain(|(_, end)| *end > now);
        self.unfiled_until = self.unfiled_until.filter(|end| *end > now);
        let none_unfiled = self.unfiled.is_empty() && self.unfiled_until.is_none();
        let no_ticket = self.tickets.is_empty() && none_unfiled;
        (leases, pins, whole && no_ticket)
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
        self.0.held_to(left);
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
