//! The `Session` call (design 5.2 and 5.3): one stream a gateway. `Hello`
//! comes first and `Welcome` answers it; from the `Welcome` the gateway is
//! present ([`Gateways`]) and stays so for the
//! grace period after the stream's end, one period more at most while a
//! session a newer one replaced still runs.
//!
//! A stream says `Hello` within [`HELLO_DEADLINE`] of its open or is ended,
//! and while it waits it reads the election's steps: a replica that stops
//! leading ends a stream that said nothing as it ends a `Hello`. The wait
//! looks for a frame first, then at its deadline, and for a step last: a
//! `Hello` that stands at the poll that finds the deadline ended is read,
//! whenever it came, and with no frame there the stream is ended for its
//! silence, whatever step stands beside the deadline's end.
//!
//! The fence judges the `Hello` and every frame after it. One read of the
//! fence gives the verdict and the term together, and a frame out carries
//! the term that read showed: an answer made under one term never leaves
//! under a later one.
//!
//! A session lives under one term, its `Welcome`'s. A fence that closed
//! ends it with a `NotLeader` naming the leader `Leader` names; a fence
//! open under a later term ends it too, so the gateway says `Hello` again
//! under the term that stands. An open session with no frame in flight
//! learns either at the election's next step, as readiness does. The
//! `NotLeader` rides the stream ahead of the status that ends it: on a
//! stream the frame is the status's detail.
//!
//! A frame the stream cannot read ends the session with a status, before
//! the `Welcome` and after it: only the gateway's own close ends a stream
//! with none.
//!
//! One arm a kind of frame. `Hello`, `GatewayVeto` and `SpecAck` are served
//! here, and the lifecycle's three frames in
//! [`lifecycle`](super::lifecycle).
//!
//! A `Hello` that counts a lease or a pin on a session of protocol 3 is
//! followed by its pages, ahead of the `Welcome`
//! ([`hello_pages`](super::hello_pages)). Each page is waited for as the
//! `Hello` is, under the same deadline and the election's steps, and any
//! other frame there ends the session by name. The pages come within
//! [`PAGES_DEADLINES`] such deadlines of their `Hello` in all: the wait
//! for a page ends there at the latest. The fence is read once the
//! last page came, so the `Welcome` carries the term the restore ran
//! under. The gateway's leases are restored behind its seat and its
//! vetoes, and the `Welcome` counts them. A lease that a decide stream of
//! the gateway is issued meanwhile stands: the restore ends none that
//! waits for its dispatch. A page behind a `Welcome` is refused by name.
//!
//! A gateway's vetoes ride its `Hello`, whole, and are held before the
//! `Welcome` leaves: a new leader masks for the gateway from its first
//! decision. After it a `GatewayVeto` sets or lifts one kind's veto.
//!
//! The policy document is pushed on the session, for the gateway's own
//! engine: a gateway decides by itself where no answer comes in time, and
//! it decides under the document its controller runs. A request that
//! states its controller's ticket is not decided so: it keeps the ticket
//! and asks again. Nor is a first ask of a band that the document holds
//! under `enforce`: it waits on a ticket of the gateway's own, which keeps
//! an ask still out, and asks again where none is. The `Welcome` tells
//! the number of the generation that stands. Behind it the session pushes
//! that generation's document, whatever number the `Hello` states: a
//! controller that starts again counts its generations anew, so a number
//! names no document across two starts. From there the session pushes each
//! generation that enters while it stands, once, under the fence's verdict
//! at that instant ([`push`]). A generation whose document the door does
//! not hold is pushed once the door holds it: the session is told then.
//! A store that runs none pushes nothing. The gateway answers a push with
//! a `SpecAck`, which the session keeps with its seat and which ends
//! nothing ([`acked`]). The controller waits for no answer: a gateway that
//! reads no push is pushed all the same.
//!
//! The turns of the tickets a gateway holds are told on its session too,
//! as `Turns`. The engine lists each ticket whose turn came for the
//! gateway that holds it, and the session takes the list where the engine
//! says so ([`tell_turns`]). Only a session of protocol 3 or later is
//! told: over an older one no ticket is issued. A session that starts is
//! told every turn that stands for its gateway: a session before it may
//! have taken a turn that its stream never carried. A session that a
//! newer one replaced tells none.
//!
//! The leases of a gateway's requests that an arrival named to be put out
//! are told on its session too, as `Preempt`: behind the turns, and off
//! the same list ([`tell_named`]).
//!
//! Each frame states how many gateways are present here, on its envelope
//! (`ControllerFrame.gateways`, [`Gateways::stated`]): the `Welcome`
//! first, with its own gateway among them. A gateway's own engine parts by
//! that count what a document's `share: auto` leaves to the gateways. A
//! count that moved is told at the sweep's next pass, in a frame with no
//! member, where the session's last frame stated another
//! ([`Answers::alone`]). That frame goes to a session whose gateway
//! answers pushes alone: its `Hello` stated a generation, or its `SpecAck`
//! came, and that answer is told the count that moved ahead of it. Such a
//! gateway reads its frames, and its engine is the one that parts by the
//! count. A client that reads no frame behind its `Welcome` answers no
//! push, in any build: no frame of a count fills its stream's window. A
//! session of any version is stated the count: a build that knows no such
//! field reads past it, and reads the term alone of a frame with no
//! member. Every frame writes the field, 0 where the table
//! states no count and on a `NotLeader`: so a gateway reads off its
//! `Welcome` that this controller states its count, and awaits it.
//!
//! The session's loop is polled with the stream it answers on, so no task
//! outlives its stream: a gateway that stops reading its stream stops its
//! own frames, and a stream that is dropped ends its session.

use std::{
    future::{self, Future},
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::{Duration, Instant},
};

use tokio::{sync::mpsc, time};
use tonic::{codegen::tokio_stream::Stream, Code, Status, Streaming};
use tracing::{debug, info, warn};

use super::{
    decide,
    floor::{unbelieved, Told, FLOORS_SPENT_MAX, FLOOR_REACH},
    gateways::{
        over_kinds, Gateways, Refused, SessionPlace, SpecAnswer, Vetoed, ANSWER_ERROR_MAX,
        KINDS_MAX,
    },
    hello_pages::{holds_nothing, KeysRead, Pages},
    principal::Principal,
    service::{LeaseHand, Shared},
    wire::{millis, spec_push},
    PROTOCOL_FLOOR, PROTOCOL_VERSION,
};
use crate::{
    engine::{in_process::Turned, view::WorkerId},
    service::{
        proto::{self, controller_frame, gateway_frame::Frame},
        protocol::{frame_ranges::VETOES_MAX, SESSION_REPLACED, TAKES_TICKETS},
    },
    tracking::lease::DISPATCH_TTL,
};

/// The stream rule's grace period (design 4.3): how long a gateway stays
/// present after its session ended with no new `Hello`. A session a newer
/// one replaced that still runs holds it one period more at most.
pub(crate) const GRACE_PERIOD: Duration = Duration::from_secs(10);

/// How many gateways are present at most, each with a standing session or
/// inside its grace period: a `Hello` that would add one past it is refused.
pub(crate) const PRESENT_MAX: usize = 4_096;

/// The longest release string of a peer that the log reads.
const RELEASE_MAX: usize = 64;

/// How long a stream may stand with no `Hello`: one that says none is
/// ended, so a silent stream holds no listener past it.
pub(crate) const HELLO_DEADLINE: Duration = Duration::from_secs(5);

/// How long the pages of a `Hello` may take in all, in that deadline's
/// lengths: each page has the deadline whole, so a stream that drips them
/// would else hold its listener with no end.
const PAGES_DEADLINES: u32 = 6;

/// The refusal of a `Hello` on a replica that does not lead.
const NOT_LEADING: &str = "this controller does not lead: find the leader through Leader";

/// How many vetoes a `Hello` lists at most: what a gateway holds.
const LISTED_MAX: usize = VETOES_MAX;

/// How often a gateway polls `Leader` for its term floor (design 5.3).
const LEADER_POLL: Duration = Duration::from_secs(1);

/// The frames a session sends before its loop reads again: a `Welcome` and
/// the document behind it, or a `NotLeader`, and the status the stream ends
/// with. A frame past them waits for room.
const OUT_QUEUE: usize = 4;

/// The tickets one `Turns` frame names at most: eight thousand bytes of
/// them.
const TURNS_MAX: usize = 1_024;

type Out = Result<proto::ControllerFrame, Status>;

/// The stream a `Session` call answers on: the session's frames, and the
/// session's loop polled with them.
pub(crate) struct Frames {
    /// `None` once the session ended.
    session: Option<Pin<Box<dyn Future<Output = ()> + Send>>>,
    out: mpsc::Receiver<Out>,
}

impl Stream for Frames {
    type Item = Out;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Out>> {
        let this = self.get_mut();
        if let Some(session) = this.session.as_mut() {
            if session.as_mut().poll(cx).is_ready() {
                // Its sender goes with it: the queue drains, then ends.
                this.session = None;
            }
        }
        this.out.poll_recv(cx)
    }
}

/// Serves one `Session` stream of `principal`.
pub(crate) fn serve(
    shared: Arc<Shared>,
    principal: Principal,
    inbound: Streaming<proto::GatewayFrame>,
) -> Frames {
    let (sender, out) = mpsc::channel(OUT_QUEUE);
    Frames {
        session: Some(Box::pin(async move {
            let mut answers = Answers::over(sender, &shared.gateways);
            if let Some(status) = session(&shared, &principal, inbound, &mut answers).await {
                answers.end(status).await;
            }
        })),
        out,
    }
}

/// The session's side of its stream. A frame is numbered here and carries
/// the term its caller read from the fence, and the count of gateways that
/// the presence table states where the frame is made
/// ([`Gateways::stated`]).
struct Answers {
    sender: mpsc::Sender<Out>,
    seq: u64,
    /// The table whose count each frame states.
    gateways: Arc<Gateways>,
    /// The count that the session's last frame stated, and 0 before its
    /// first: the session states the count anew where a pass of the sweep
    /// left the table at another ([`Self::moved`]).
    told: u32,
    /// Whether the session's gateway answers pushes: its `Hello` stated
    /// the generation of a document that its holder took, or a `SpecAck`
    /// of it came. Such a gateway reads its frames, and its engine parts
    /// by the count. The count's own frame goes to no other session
    /// ([`Self::moved`]): a client that reads no frame behind its
    /// `Welcome` would keep each one in its stream's window.
    reads: bool,
}

impl Answers {
    /// The side of a session whose stream `sender` feeds, ahead of its
    /// first frame: each frame states the count of `gateways`.
    fn over(sender: mpsc::Sender<Out>, gateways: &Arc<Gateways>) -> Self {
        Self {
            sender,
            seq: 0,
            gateways: Arc::clone(gateways),
            told: 0,
            reads: false,
        }
    }

    /// Sends one frame under `term`. A stream that is gone takes nothing:
    /// the loop then ends by its reader.
    async fn frame(&mut self, term: u64, frame: controller_frame::Frame) {
        let gateways = self.gateways.stated();
        self.envelope(term, gateways, Some(frame)).await;
    }

    /// The count that the table states, where it is another than the
    /// session's last frame stated and the session's gateway answers
    /// pushes ([`Self::reads`]): the count a frame with no member is owed
    /// for ([`Self::alone`]). One load.
    fn moved(&self) -> Option<u32> {
        let gateways = self.gateways.stated();
        (self.reads && gateways != self.told).then_some(gateways)
    }

    /// Sends one frame with no member under `term`: its envelope tells
    /// `gateways`, a count that moved ([`Self::moved`]). A reader of any
    /// build takes such a frame: it reads the term, and nothing of a
    /// member. Its caller sends it behind the session's `Welcome` alone,
    /// which is every session's first frame.
    async fn alone(&mut self, term: u64, gateways: u32) {
        self.envelope(term, gateways, None).await;
    }

    /// Numbers and sends one frame of `frame`, or of no member, that states
    /// `gateways`. The field is written whatever the count, a 0 too: a
    /// frame of a build before the field alone lacks it.
    async fn envelope(&mut self, term: u64, gateways: u32, frame: Option<controller_frame::Frame>) {
        self.seq += 1;
        self.told = gateways;
        let frame = proto::ControllerFrame {
            seq: self.seq,
            term,
            gateways: Some(gateways),
            frame,
        };
        let _ = self.sender.send(Ok(frame)).await;
    }

    /// The `NotLeader` of a replica whose fence read closed: the leader
    /// `Leader` names, under the highest term this replica knows. It states
    /// a count of 0: only a leader holds one.
    async fn not_leader(&mut self, shared: &Shared) {
        let leader = shared.leader_elsewhere();
        let frame = controller_frame::Frame::NotLeader(proto::NotLeader {
            leader_address: leader.address,
            successor_id: String::new(),
        });
        self.envelope(leader.term, 0, Some(frame)).await;
    }

    async fn end(&mut self, status: Status) {
        let _ = self.sender.send(Err(status)).await;
    }
}

/// What a `Welcome` tells of the applied spec: the number of the generation
/// the store runs, `0` where it runs none. No needs and no hashing rule are
/// told yet.
fn applied(shared: &Shared) -> (u64, Option<proto::NeedsSummary>, Vec<proto::ModelHashing>) {
    (shared.generations.generation(), None, Vec::new())
}

/// Pushes the standing generation's document where it is not the generation
/// `pushed`, the one this session pushed last, and answers the generation
/// pushed last from here. The frame leaves under `term`, the session's
/// own: its caller read the fence.
///
/// The document is the door's, as its source wrote it, under the door's
/// number and digest. The door shows the number and the bytes together, so
/// no push names one generation over another's bytes. Where the store runs
/// no generation, or the door does not hold the document of the one it
/// runs, nothing is pushed.
async fn push(shared: &Shared, term: u64, pushed: u64, answers: &mut Answers) -> u64 {
    match shared.generations.document(0) {
        Ok(document) if document.generation != pushed => {
            let generation = document.generation;
            let push = controller_frame::Frame::Spec(spec_push(document));
            answers.frame(term, push).await;
            generation
        }
        _ => pushed,
    }
}

/// The `SpecAck` arm: the gateway's answer to a pushed document, kept with
/// the session's seat ([`SessionPlace::answered`]): the generation it names,
/// whether the gateway took the document, and its reason, the first
/// [`ANSWER_ERROR_MAX`] bytes of it, ended on a character's boundary. The
/// spec read call lists it. One the gateway refused is logged too: the
/// gateway's own engine keeps the document it ran before, and decides
/// under that one where it decides by itself. The line is written only
/// where the refusal changed the row's answer: a gateway chooses how many
/// frames it sends, so a refusal said again writes nothing, and neither
/// does one of a session that no longer stands. The reason is the
/// gateway's own text: the line carries it as a field, escaped, and never
/// as its words. The session stands behind either answer: a refusal is an
/// answer in the stream, and no status.
fn acked(subject: &str, seat: &SessionPlace, ack: &proto::SpecAck) {
    let mut cut = ack.error.len().min(ANSWER_ERROR_MAX);
    while !ack.error.is_char_boundary(cut) {
        cut -= 1;
    }
    let reason = &ack.error[..cut];
    let changed = seat.answered(SpecAnswer {
        generation: ack.generation,
        accepted: ack.accepted,
        error: reason.to_owned(),
    });
    if changed && !ack.accepted {
        warn!(
            gateway = %subject,
            generation = ack.generation,
            reason = ?reason,
            "a gateway refused a pushed policy spec: its own engine keeps the spec it ran before"
        );
    }
}

/// The status of a `Hello` the presence table refused.
fn refusal(refused: Refused) -> Status {
    match refused {
        Refused::AnotherSubject => Status::already_exists(
            "Hello's gateway id collides with another present gateway's in the controller's key: use another id",
        ),
        Refused::Exhausted => {
            Status::resource_exhausted("the controller cannot start another session")
        }
        Refused::Full { ceiling } => Status::resource_exhausted(format!(
            "the controller holds its ceiling of {ceiling} present gateways: say Hello again later"
        )),
        // The election stepped between the session's read of the fence and
        // the table's: the answer is a fenced session's.
        Refused::Stepped { shown: None, .. } => Status::failed_precondition(NOT_LEADING),
        Refused::Stepped {
            read,
            shown: Some(later),
        } => Status::aborted(format!(
            "this controller leads under term {later} now and read this Hello under term {read}: say Hello again"
        )),
    }
}

/// The status of a frame a stream could not read, `frame` naming the
/// stream's kind of frame. The transport's own stands, but for a message
/// over the transport's limit: the contract never raises the transport's
/// code for that one, and the code alone tells the case.
pub(crate) fn unread(frame: &str, status: Status) -> Status {
    if status.code() == Code::OutOfRange {
        Status::resource_exhausted(format!(
            "{frame} is over the transport's limit: {}",
            status.message()
        ))
    } else {
        status
    }
}

/// The answer to a `Hello` on a replica that does not lead: the
/// `NotLeader` goes out, and the status follows it.
async fn not_leading(shared: &Shared, answers: &mut Answers) -> Status {
    answers.not_leader(shared).await;
    Status::failed_precondition(NOT_LEADING)
}

/// A peer's release string as the log reads it: at most [`RELEASE_MAX`]
/// bytes of visible ASCII, else a fixed word. A peer writes no line of its
/// own making into the controller's log.
fn release(version: &str) -> &str {
    if version.len() <= RELEASE_MAX && version.bytes().all(|byte| byte.is_ascii_graphic()) {
        version
    } else {
        "(unreadable)"
    }
}

/// A frame's kind as the contract names it.
const fn kind(frame: &Frame) -> &'static str {
    match frame {
        Frame::Hello(_) => "Hello",
        Frame::HelloPage(_) => "HelloPage",
        Frame::Dispatched(_) => "Dispatched",
        Frame::Completed(_) => "Completed",
        Frame::Released(_) => "Released",
        Frame::Veto(_) => "GatewayVeto",
        Frame::SpecAck(_) => "SpecAck",
    }
}

/// One session, from its first frame to its end. `Some` is the status the
/// stream ends with; `None` is a stream the gateway closed.
async fn session(
    shared: &Shared,
    principal: &Principal,
    mut inbound: Streaming<proto::GatewayFrame>,
    answers: &mut Answers,
) -> Option<Status> {
    // The election's steps from the stream's open on: the receiver is
    // marked seen here, so the wait for the Hello hears the steps after
    // the open and the loop after the Welcome hears on. Every mark of it
    // is made before the session's read of the fence, so no step after
    // that read is missed.
    let mut steps = shared.steps();
    steps.mark_unchanged();
    let mut election = true;
    // The next frame of a stream that holds no Welcome yet: its Hello, or a
    // page behind it, which is `frame` with what its deadline counts from.
    // `Err` ends the session: with `None` the gateway closed the stream.
    let mut awaited = async |frame: &'static str, since: &'static str, left: Duration| {
        // The deadline's timer lives as long as the wait: each wait has the
        // stream's deadline whole, or `left`, the rest of the pages' wait.
        let deadline = time::sleep(shared.hello_deadline.min(left));
        tokio::pin!(deadline);
        loop {
            tokio::select! {
                // The branches are polled in their order: the frame, the
                // deadline, the step. A poll that comes late can find the
                // deadline ended beside a frame or a step. The frame is
                // read: a stream that said its Hello is not a silent one.
                // With no frame the deadline's word is said whatever step
                // stands there, so steps that keep coming hold no silent
                // stream open. A frame ends the wait, so the branches behind
                // it wait on no second frame.
                biased;
                first = inbound.message() => match first {
                    Ok(Some(first)) => break Ok(first),
                    Ok(None) => break Err(None),
                    Err(status) => break Err(Some(unread("a Session frame", status))),
                },
                () = &mut deadline => {
                    break Err(Some(Status::deadline_exceeded(format!(
                        "no {frame} came within {:?} of {since}",
                        shared.hello_deadline
                    ))));
                }
                stepped = steps.changed(), if election => {
                    if stepped.is_err() {
                        // The election is gone with the run loop: the deadline
                        // bounds the wait.
                        election = false;
                    } else if shared.leading(Instant::now()).is_none() {
                        break Err(Some(not_leading(shared, answers).await));
                    }
                }
            }
        }
    };
    let first = match awaited("Hello", "the stream's open", shared.hello_deadline).await {
        Ok(first) => first,
        Err(ended) => return ended,
    };
    let hello = match first.frame {
        Some(Frame::Hello(hello)) => hello,
        other => {
            let came = other.as_ref().map_or("a frame of no kind", kind);
            return Some(Status::failed_precondition(format!(
                "no session stands on this stream: Hello is the first frame, {came} came first"
            )));
        }
    };
    if hello.gateway_id != principal.subject {
        return Some(Status::unauthenticated(
            "Hello names a gateway id that is not its call's principal",
        ));
    }
    let Some(protocol) = spoken(hello.protocol_min, hello.protocol_max) else {
        return Some(Status::failed_precondition(format!(
            "no protocol version in common: the gateway speaks {} to {}, this controller {PROTOCOL_FLOOR} to {PROTOCOL_VERSION}",
            hello.protocol_min, hello.protocol_max
        )));
    };
    if let Some(status) = listed(&hello) {
        return Some(status);
    }
    // The pages of a Hello that counts a lease or a pin, read whole ahead
    // of the fence's read, each by a replica that leads as it waits for
    // it. The floor judged is the highest a frame said.
    let mut pages = match Pages::counted(&hello, protocol) {
        Ok(pages) => pages,
        Err(status) => return Some(status),
    };
    let mut said_floor = first.term_floor;
    // Each page's wait ends with its own deadline, or with the pages' wait
    // in all where that is sooner: no wait for a page begins behind it.
    let pages_end = time::Instant::now() + shared.hello_deadline * PAGES_DEADLINES;
    let since = "the frame before it, or within six times that of its Hello";
    while let Some(open) = pages.as_mut().filter(|pages| !pages.whole()) {
        // A page is awaited by a replica that leads: one that does not
        // sends its gateway on at once, and holds no page of a stream it
        // refuses.
        if shared.leading(Instant::now()).is_none() {
            return Some(not_leading(shared, answers).await);
        }
        let left = pages_end.saturating_duration_since(time::Instant::now());
        let frame = match awaited("HelloPage", since, left).await {
            Ok(frame) => frame,
            Err(ended) => return ended,
        };
        said_floor = said_floor.max(frame.term_floor);
        let read = match &frame.frame {
            Some(Frame::HelloPage(page)) => open.page(page),
            other => Err(Status::failed_precondition(format!(
                "a Hello that counts a lease or a pin is followed by its pages: {} came",
                other.as_ref().map_or("a frame of no kind", kind)
            ))),
        };
        if let Err(status) = read {
            return Some(status);
        }
    }
    // One read: the verdict and the term the Welcome carries.
    let now = Instant::now();
    let Some(term) = shared.leading(now) else {
        return Some(not_leading(shared, answers).await);
    };
    if let Some(status) = floor(shared, &principal.subject, said_floor, term) {
        return Some(status);
    }
    let gateway = principal.gateway();
    let seat = match shared.welcome_hello(
        gateway,
        &principal.subject,
        (protocol, hello.locality.as_ref()),
        term,
        now,
    ) {
        Ok(seat) => seat,
        // The fence closed between this session's read and the table's.
        Err(Refused::Stepped { shown: None, .. }) => {
            return Some(not_leading(shared, answers).await);
        }
        Err(refused) => return Some(refusal(refused)),
    };
    // The gateway's vetoes, whole, held before the Welcome leaves.
    let vetoes: Vec<(WorkerId, i32, Instant)> = hello
        .vetoes
        .iter()
        .map(|veto| {
            let remaining = Duration::from_micros(veto.remaining_micros.into());
            (WorkerId(veto.worker_id), veto.kind, now + remaining)
        })
        .collect();
    let vetoes_restored = seat.restore(&vetoes, now);
    // The session's hand-over at the leases' file: what its pages and its
    // frames say of a lease is handed there, and applied before the
    // session leaves. The pages' leases are restored through it before
    // the Welcome leaves, a step at a time: the thread is let go between
    // two. A session a newer one replaced restores nothing from there on:
    // it is asked ahead of each step. The pages' pins follow the leases,
    // a step at a time too. Ahead of the first step a worker this replica
    // lists under no id of a page is read by the key its page states, in
    // steps of its own. The inverse rule comes first, and such a session
    // releases nothing by it either: it is asked again behind the file's
    // read and ahead of each release, so no lease that the newer session
    // dispatched is ended here.
    let mut hand = shared.hand(gateway);
    let (mut leases_restored, mut pins_restored) = (0_u32, 0_u32);
    // A `Hello` that says it states all its gateway holds, and counts
    // neither a lease nor a pin: the gateway holds nothing, so each
    // dispatched side it left on file is released. A `Hello` that counts
    // nothing and does not say so releases nothing: its gateway may have
    // cut its list short, or be of a build that never says the word. A
    // session a newer one replaced releases nothing: it is asked again
    // behind the file's read and ahead of each release, so no lease that
    // the newer session dispatched is ended here.
    if holds_nothing(&hello, protocol) && !seat.replaced() {
        hand.release_held(|| seat.replaced());
    }
    // Behind pages the same word lets their silence on pairs read as none:
    // a build that says it lists each pair its gateway holds.
    if let Some(pages) = pages.as_mut().filter(|_| !seat.replaced()) {
        hand.release_unlisted(pages, hello.resume, || seat.replaced());
        let mut keys = KeysRead::default();
        while !seat.replaced() && hand.follow_keys(pages, &mut keys) {
            tokio::task::yield_now().await;
        }
        for step in pages.steps().take_while(|_| !seat.replaced()) {
            leases_restored += hand.restored(step, now);
            tokio::task::yield_now().await;
        }
        for step in pages.pin_steps().take_while(|_| !seat.replaced()) {
            pins_restored += hand.pinned(step, now);
            tokio::task::yield_now().await;
        }
    }
    // The generations that enter from here on, taken ahead of the read of
    // the one that stands: one that enters between the two is shown by the
    // read or told by the wake.
    let mut entries = shared.generations.entries();
    let mut entering = true;
    // The passes of the sweep that find the count of gateways moved, taken
    // ahead of the Welcome, which states the count first: a pass between
    // the two is told by the wake.
    let mut counts = shared.gateways.counts();
    let mut counting = true;
    // A gateway whose holder took a pushed document before states its
    // generation: it reads its frames, and is told each count that moves
    // from here. Any other is told them from its first `SpecAck`.
    answers.reads = hello.generation != 0;
    let (generation, needs, hashing) = applied(shared);
    let welcome = proto::Welcome {
        protocol,
        generation,
        controller_id: shared.controller_id.clone(),
        principal: Some(proto::Principal {
            subject: principal.subject.clone(),
            scope: proto::principal::Scope::Gateway.into(),
            method: principal.method.into(),
            role: String::new(),
        }),
        needs,
        hashing,
        // A decide stream's credit at its open, the streams a gateway holds
        // at most, and the time it has to name the dispatch of a lease.
        decide_window: decide::WINDOW,
        max_decide_streams: decide::MAX_STREAMS,
        dispatch_ttl_ms: millis(DISPATCH_TTL),
        grace_period_ms: millis(seat.grace()),
        leader_poll_ms: millis(LEADER_POLL),
        leases_restored,
        pins_restored,
        vetoes_restored: u32::try_from(vetoes_restored).unwrap_or(u32::MAX),
    };
    answers
        .frame(term, controller_frame::Frame::Welcome(welcome))
        .await;
    info!(
        gateway = %principal.subject,
        version = %release(&hello.version),
        term,
        generation,
        gateway_generation = hello.generation,
        vetoes = hello.vetoes.len(),
        vetoes_restored,
        leases = pages.as_ref().map_or(0, Pages::leases),
        leases_restored,
        pins = pages.as_ref().map_or(0, Pages::pins),
        pins_restored,
        "a gateway is welcomed"
    );
    // The pages' lists leave here, the leases' and the pins': the restore
    // read them last, and the session lives on while its gateway stays.
    drop(pages);
    // The document the gateway's own engine decides under, behind the
    // Welcome and under its read of the fence, whatever number the Hello
    // states: no generation was pushed on this session yet.
    let mut pushed = push(shared, term, 0, answers).await;

    // The turns of the tickets the gateway holds, on a session that takes
    // tickets: over an older one no ticket is issued.
    let turns = (protocol >= TAKES_TICKETS).then(|| shared.turned_of(gateway));

    let status = loop {
        tokio::select! {
            frame = inbound.message() => {
                let frame = match frame {
                    Ok(Some(frame)) => frame,
                    Ok(None) => break None,
                    Err(status) => break Some(unread("a Session frame", status)),
                };
                if let Some(status) = judge(shared, &principal.subject, &mut hand, term, &seat, &frame, answers).await {
                    break Some(status);
                }
            }
            stepped = steps.changed(), if election => {
                if stepped.is_err() {
                    // The election is gone with the run loop: the drain
                    // closes the stream.
                    election = false;
                } else if let Some(status) = fenced(shared, term, Instant::now(), answers).await {
                    break Some(status);
                }
            }
            entered = entries.changed(), if entering => {
                if entered.is_err() {
                    // The door is gone with the serve: nothing enters.
                    entering = false;
                } else if let Some(status) = fenced(shared, term, Instant::now(), answers).await {
                    // A replica that leads no more under the session's term
                    // pushes nothing: the session ends as at a step.
                    break Some(status);
                } else {
                    pushed = push(shared, term, pushed, answers).await;
                }
            }
            counted = counts.changed(), if counting => {
                if counted.is_err() {
                    // The table is gone with the serve: no count moves.
                    counting = false;
                } else if let Some(gateways) = answers.moved() {
                    // The count as the sweep's pass left it, where the
                    // session's last frame stated another and its gateway
                    // answers pushes: on a session of any version, in a
                    // frame with no member. A replica that leads no more
                    // under the session's term states none: the session
                    // ends as at a step.
                    if let Some(status) = fenced(shared, term, Instant::now(), answers).await {
                        break Some(status);
                    }
                    answers.alone(term, gateways).await;
                }
            }
            () = told(turns.as_deref()), if turns.is_some() => {
                if handed_on(turns.as_deref(), seat.replaced()) {
                    break Some(replaced());
                }
                if let Some(status) = fenced(shared, term, Instant::now(), answers).await {
                    // A replica that leads no more under the session's term
                    // tells no turn: the session ends as at a step.
                    break Some(status);
                }
                // The seat is asked once more where the list is taken,
                // under the list's lock: a newer session may have taken
                // the seat since the question above.
                if !tell_turns(turns.as_deref(), || seat.replaced(), term, answers).await {
                    break Some(replaced());
                }
                // The leases that an arrival named to be put out, behind
                // the turns and under the seat's word of that take.
                tell_named(shared, turns.as_deref(), term, answers).await;
            }
            () = seat.superseded() => break Some(replaced()),
        }
    };
    debug!(gateway = %principal.subject, term, ended = ?status.as_ref().map(Status::code), "a gateway's session ended");
    hand.back();
    // The seat's drop starts the gateway's grace period.
    drop(seat);
    status
}

/// Ends where a turn was listed for the session's gateway ([`Turned`]),
/// and never on a session that takes no ticket.
async fn told(turns: Option<&Turned>) {
    match turns {
        Some(turns) => turns.told().await,
        None => future::pending().await,
    }
}

/// Whether a session that its gateway's list woke leaves the list to the
/// session in its place: a newer session `replaced` it. It tells no turn
/// then, since a frame on its stream may reach no reader. The list's word
/// is said again, and the newer session tells the list.
fn handed_on(turns: Option<&Turned>, replaced: bool) -> bool {
    if let (Some(turns), true) = (turns, replaced) {
        turns.again();
    }
    replaced
}

/// Tells the turns listed for the session's gateway, [`TURNS_MAX`] tickets
/// a frame, in the order the turns came. The frames leave under `term`,
/// the session's own: its caller read the fence. A list that holds no
/// ticket tells nothing. A frame that the stream never carries is told
/// again: the gateway's next session is told every turn that still
/// stands.
///
/// `replaced` is the seat's word, asked where the list is taken and
/// under the list's lock ([`Turned::take_unless`]). `false` where a newer
/// session took the seat by then: this one takes nothing and writes no
/// frame, says the list's word again for the newer session, and ends.
/// So no order of a replacement and a wake leaves a turn on a stream
/// that may reach no reader while the newer session finds its list
/// empty.
async fn tell_turns(
    turns: Option<&Turned>,
    replaced: impl FnOnce() -> bool,
    term: u64,
    answers: &mut Answers,
) -> bool {
    let Some(turns) = turns else {
        return true;
    };
    let Some(taken) = turns.take_unless(replaced) else {
        turns.again();
        return false;
    };
    for tickets in taken.chunks(TURNS_MAX) {
        let tickets = tickets.to_vec();
        let frame = controller_frame::Frame::Turns(proto::Turns { tickets });
        answers.frame(term, frame).await;
    }
    true
}

/// Tells the leases of the session's gateway that an arrival named to be
/// put out ([`Turned::take_named`]): one `Preempt` frame a lease, in the
/// order they were named, under `term`. The frame states the lease and no
/// reason. The gateway's host decides: it puts the request out where no
/// byte of its answer went, and the lease's end says which it was.
///
/// The list is the turns' own, so the frames go where the turns go: on a
/// session of protocol 3 or later. A session older than that is of a build
/// that reads no such frame.
///
/// Its caller told the turns first, under the seat's word
/// ([`tell_turns`]). A session that a newer one replaces behind that word
/// may write a frame that reaches no reader. That try is lost: the request
/// runs on, and nothing names its lease again.
///
/// Each frame written counts as a try sent, in the engine's log alone
/// ([`Shared::named_sent`]).
async fn tell_named(shared: &Shared, turns: Option<&Turned>, term: u64, answers: &mut Answers) {
    let Some(turns) = turns else {
        return;
    };
    let named = turns.take_named();
    if named.is_empty() {
        return;
    }
    let sent = named.len();
    for lease_id in named {
        let reason = String::new();
        let frame = controller_frame::Frame::Preempt(proto::Preempt { lease_id, reason });
        answers.frame(term, frame).await;
    }
    shared.named_sent(sent);
}

/// The fence's verdict at `now` on a session welcomed under `term`:
/// `None` while the fence shows that term.
async fn fenced(shared: &Shared, term: u64, now: Instant, answers: &mut Answers) -> Option<Status> {
    match shared.leading(now) {
        Some(shown) if shown == term => None,
        Some(later) => Some(Status::aborted(format!(
            "this controller leads under term {later} now and welcomed the session under term {term}: say Hello again"
        ))),
        None => {
            answers.not_leader(shared).await;
            Some(Status::aborted(
                "this controller no longer leads: find the leader through Leader",
            ))
        }
    }
}

/// A floor above the term this replica leads under: it has not noticed it
/// lost, or its lease was wiped beside a gateway that remembers. The frame
/// is refused, and the floor is said to the election once a rising floor
/// (the shared state's `floors`): the leader gives the lease up and the
/// next take is above the floor. A floor that is not believed
/// ([`unbelieved`]) is refused by its field's name and says nothing. Past
/// the budget of terms one process moves on such floors the frame is
/// refused in the same words and nothing is said, and so is a floor whose
/// take would land past the reach of every process's floors.
fn floor(shared: &Shared, subject: &str, floor: u64, term: u64) -> Option<Status> {
    if floor <= term {
        return None;
    }
    if let Some(why) = unbelieved(floor, term) {
        return Some(Status::invalid_argument(why));
    }
    match shared.floors.say(floor, term) {
        Told::Said => warn!(
            gateway = %subject,
            floor,
            term,
            "a gateway's term floor is above this controller's term; the election is told to leave the lease"
        ),
        Told::Spent { first: true } => warn!(
            gateway = %subject,
            floor,
            term,
            budget = FLOORS_SPENT_MAX,
            "this process has too few terms left for a gateway's floor; a floor past what is left is refused and moves nothing until the process starts again"
        ),
        Told::Past { first: true } => warn!(
            gateway = %subject,
            floor,
            term,
            reach = FLOOR_REACH,
            "a gateway's term floor is past the terms a floor may move the lease to; it is refused and moves nothing, also after a restart"
        ),
        Told::Kept | Told::Spent { first: false } | Told::Past { first: false } => {}
    }
    Some(Status::failed_precondition(format!(
        "the gateway's term floor {floor} is above this controller's term {term}"
    )))
}

/// The end of a session a newer one of its gateway replaced.
fn replaced() -> Status {
    Status::aborted(SESSION_REPLACED)
}

/// The protocol version a session speaks: the newest that a `Hello`'s range
/// from `min` to `max` and this build's own have in common, and `None`
/// where they share none.
const fn spoken(min: u32, max: u32) -> Option<u32> {
    let newest = if max < PROTOCOL_VERSION {
        max
    } else {
        PROTOCOL_VERSION
    };
    if newest >= PROTOCOL_FLOOR && newest >= min {
        Some(newest)
    } else {
        None
    }
}

/// The form of a `Hello`'s veto list, judged before anything is applied and
/// before a presence is made: its count is the list's length, it holds
/// [`LISTED_MAX`] vetoes at most, no entry is a veto of no kind, and no
/// worker holds more than [`KINDS_MAX`] kinds in it.
fn listed(hello: &proto::Hello) -> Option<Status> {
    if usize::try_from(hello.veto_count).ok() != Some(hello.vetoes.len()) {
        return Some(Status::invalid_argument(format!(
            "Hello counts {} vetoes and lists {}",
            hello.veto_count,
            hello.vetoes.len()
        )));
    }
    if hello.vetoes.len() > LISTED_MAX {
        return Some(Status::resource_exhausted(format!(
            "Hello lists {} vetoes: a list holds {LISTED_MAX} at most",
            hello.vetoes.len()
        )));
    }
    if hello.vetoes.iter().any(|veto| veto.kind == 0) {
        return Some(Status::invalid_argument(
            "Hello lists a veto of no kind: KIND_UNSPECIFIED is not a veto",
        ));
    }
    // An entry with nothing remaining is no veto: it takes no place among
    // a worker's kinds.
    let kinds = hello
        .vetoes
        .iter()
        .filter(|veto| veto.remaining_micros > 0)
        .map(|veto| (WorkerId(veto.worker_id), veto.kind));
    over_kinds(kinds).then(|| {
        Status::resource_exhausted(format!(
            "Hello lists more than {KINDS_MAX} kinds of veto on one worker"
        ))
    })
}

/// The `GatewayVeto` arm: one kind's veto set from the frame's instant, or
/// lifted by `clear`. A duration of zero ends at that instant, which the
/// table reads as no veto: it lifts as `clear` does. `Some` ends the
/// session: a veto of no kind is neither kept nor dropped in silence.
fn vetoed(seat: &SessionPlace, veto: &proto::GatewayVeto, now: Instant) -> Option<Status> {
    if veto.kind == 0 {
        return Some(Status::invalid_argument(
            "GatewayVeto names no kind: KIND_UNSPECIFIED is not a veto",
        ));
    }
    let until = (!veto.clear).then(|| now + Duration::from_micros(veto.for_micros.into()));
    match seat.veto(WorkerId(veto.worker_id), veto.kind, until, now) {
        Vetoed::Shown => None,
        // The table's lock asked the seat's question again and a newer
        // session stands: the same end.
        Vetoed::Replaced => Some(replaced()),
        Vetoed::NoWorker => {
            debug!(
                worker = veto.worker_id,
                kind = veto.kind,
                "a veto on a worker with no row is dropped"
            );
            None
        }
        // A veto frame has no answer in the stream, and one dropped in
        // silence would leave the gateway believing a veto stands that the
        // store does not hold: the session ends by name.
        Vetoed::Full => Some(Status::resource_exhausted(format!(
            "GatewayVeto would stand one kind more than the {KINDS_MAX} a worker holds for one gateway"
        ))),
        Vetoed::Over => Some(Status::resource_exhausted(format!(
            "GatewayVeto would stand one veto more than the {VETOES_MAX} a gateway holds"
        ))),
    }
}

/// The `Completed` arm: the frame goes to the session's hand
/// ([`LeaseHand::completed`]). One line is written the first time a failed
/// end of a request the gateway placed itself meets the session's bound,
/// with the gateway and the worker: a bound that bites in silence would
/// hide the fault it bounds. Such an end has no answer in the stream, and
/// each later one writes a `debug!` line alone.
fn completed(subject: &str, hand: &mut LeaseHand, frame: &proto::Completed) -> Option<Status> {
    match hand.completed(frame) {
        Ok(None) => None,
        Ok(Some(worker)) => {
            warn!(
                gateway = %subject,
                worker = worker.0,
                "a gateway's failed ends under its own ids met their bound for a worker: the next are not recorded"
            );
            None
        }
        Err(status) => Some(status),
    }
}

/// One frame after the `Welcome`: the seat, the fence, the floor, then its
/// kind's arm. `Some` ends the session; the frame is then not applied.
async fn judge(
    shared: &Shared,
    subject: &str,
    hand: &mut LeaseHand,
    term: u64,
    seat: &SessionPlace,
    frame: &proto::GatewayFrame,
    answers: &mut Answers,
) -> Option<Status> {
    // A session that was replaced applies no frame: the gateway's frames
    // are the newer session's from the instant this one is told.
    if seat.replaced() {
        return Some(replaced());
    }
    // One read of the clock a frame: the fence's verdict and the instant
    // an arm writes under are the same.
    let now = Instant::now();
    if let Some(status) = fenced(shared, term, now, answers).await {
        return Some(status);
    }
    if let Some(status) = floor(shared, subject, frame.term_floor, term) {
        return Some(status);
    }
    match &frame.frame {
        // A frame of no known kind tells its floor and nothing else.
        None => None,
        Some(Frame::Hello(_)) => Some(Status::failed_precondition(
            "a session stands on this stream: a second Hello needs a new stream",
        )),
        Some(Frame::Dispatched(dispatched)) => hand.dispatched(dispatched, now).err(),
        Some(Frame::Completed(ended)) => completed(subject, hand, ended),
        Some(Frame::Released(released)) => hand.released(released).err(),
        Some(Frame::Veto(veto)) => vetoed(seat, veto, now),
        Some(Frame::SpecAck(ack)) => {
            acked(subject, seat, ack);
            // A gateway that answers a push reads its frames: its session
            // is told the counts from here, and first the one that moved
            // ahead of this answer. The fence was asked above.
            answers.reads = true;
            if let Some(gateways) = answers.moved() {
                answers.alone(term, gateways).await;
            }
            None
        }
        Some(Frame::HelloPage(_)) => Some(Status::unimplemented(
            "HelloPage is not served behind a Welcome: a gateway's pages follow a Hello that counts them, on protocol 3",
        )),
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/session/tests.rs"]
mod tests;
