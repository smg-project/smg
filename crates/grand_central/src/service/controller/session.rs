//! The `Session` call (`docs/design-controller.md`, "On main, call by call"): one stream a
//! gateway. `Hello` comes first and `Welcome` answers it; from the `Welcome` the gateway is present
//! ([`Gateways`]) and stays so for [`GRACE_PERIOD`] after the stream's end.
//!
//! Before the `Welcome`, a stream is ended if it says no `Hello` within [`HELLO_DEADLINE`] of its
//! open, or if the replica stops leading while it waits. A `Hello` that counts a lease or a pin on
//! protocol 3 is followed by its pages ([`hello_pages`](super::hello_pages)), each awaited as the
//! `Hello` is and all within [`PAGES_DEADLINES`] deadlines of it; any other frame there ends the
//! session by name. Each page and restore batch must stay in the term that read the `Hello`.
//! After seating the gateway and restoring its vetoes, the controller restores its leases.
//! It ends no lease awaiting dispatch, since a decision may still be on its way to the gateway.
//!
//! The vetoes on the `Hello` are held whole before the `Welcome` leaves, so a new leader masks for
//! the gateway from its first decision; after it a `GatewayVeto` sets or lifts one kind's veto.
//!
//! The `Welcome` names the generation that stands, and the session then pushes that generation's
//! spec, for the gateway's own engine, whatever number the `Hello` states (a controller that starts
//! again counts generations anew). From there it pushes each generation that enters while it
//! stands, once, under the fence's verdict at that instant ([`push`]); one whose spec the door does
//! not hold yet is pushed once it does. A `SpecAck` is kept with the seat and ends nothing
//! ([`acked`]); no push waits for one. Turns, preempts and moved block sizes go out as `Turns`,
//! `Preempt` and `HashingPush` ([`tell_turns`], [`tell_named`]); each frame states the count
//! ([`Answers`]). The lifecycle's three frames are served in [`lifecycle`](super::lifecycle).
//!
//! # Invariants
//!
//! - One read of the fence gives the verdict and the term, and a frame carries the term its read
//!   showed: an answer made under one term never leaves under a later one.
//! - A session lives under its `Welcome`'s term. A closed fence ends it with a `NotLeader` (naming
//!   the leader `Leader` names) ahead of the status; one open under a later term ends it too.
//! - An open session with no frame in flight learns of either at the election's next step.
//! - Only the gateway's own close ends a stream with no status; a frame the stream cannot read
//!   ends it with one, before the `Welcome` and after it.
//! - The loop is polled with its stream ([`Frames`]): no task outlives the stream, a gateway that
//!   stops reading stops its own frames, and a dropped stream ends its session.

use std::{
    future::{self, Future},
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::{Duration, Instant},
};

use prost::{encoding, Message as _};
use tokio::{sync::mpsc, time};
use tonic::{codegen::tokio_stream::Stream, Code, Status, Streaming};
use tracing::{debug, info, warn};

use super::{
    decide,
    floor::{unbelieved, Told, FLOORS_SPENT_MAX, FLOOR_REACH},
    gateways::{
        check_hello_term, over_kinds, Gateways, Refused, SessionPlace, SpecAnswer, Vetoed,
        ANSWER_ERROR_MAX, KINDS_MAX,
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
    worker_host::KvTables,
};

/// How long a gateway stays present after its session ended with no new `Hello`; a session a
/// newer one replaced that still runs holds it one period more at most.
pub(crate) const GRACE_PERIOD: Duration = Duration::from_secs(10);

/// How many gateways are present at most, each with a standing session or
/// inside its grace period: a `Hello` that would add one past it is refused.
pub(crate) const PRESENT_MAX: usize = 4_096;

/// The longest release string of a peer that the log reads.
const RELEASE_MAX: usize = 64;

/// How long a stream may stand with no `Hello`: one that says none is
/// ended, so a silent stream holds no listener past it.
pub(crate) const HELLO_DEADLINE: Duration = Duration::from_secs(5);

/// How long a `Hello`'s pages may take in all, in [`HELLO_DEADLINE`]s: each page has that
/// deadline whole, so a stream that drips them would else hold its listener with no end.
const PAGES_DEADLINES: u32 = 6;

/// The refusal of a `Hello` on a replica that does not lead.
const NOT_LEADING: &str = "this controller does not lead: find the leader through Leader";

/// How many vetoes a `Hello` lists at most: what a gateway holds.
const LISTED_MAX: usize = VETOES_MAX;

/// How often a gateway polls `Leader` for its term floor.
const LEADER_POLL: Duration = Duration::from_secs(1);

/// The frames a session sends before its loop reads again: a `Welcome` and the spec behind it, or
/// a `NotLeader`, then the status the stream ends with. A frame past them waits for room.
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

/// The session's side of its stream. Each frame is numbered here, carries the term its caller read
/// from the fence, and states in `ControllerFrame.gateways` the count of present gateways
/// ([`Gateways::stated`]), its own among them. The field is always written, 0 where the table
/// states no count and on a `NotLeader`, so a gateway reads off its `Welcome` that this controller
/// states counts; a build that predates the field reads past it. A count other than the last frame
/// stated goes at the sweep's next pass in a frame with no member ([`Self::alone`]), only on a
/// session whose `Hello` sets `reads_counts`: a client that reads no frame behind its `Welcome`
/// never sets it, so no such frame fills its stream's window.
struct Answers {
    sender: mpsc::Sender<Out>,
    seq: u64,
    /// The table whose count each frame states.
    gateways: Arc<Gateways>,
    /// The count the session's last frame stated, 0 before its first
    /// ([`Self::moved`]).
    told: u32,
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
        }
    }

    /// Sends one frame under `term`. A stream that is gone takes nothing:
    /// the loop then ends by its reader.
    async fn frame(&mut self, term: u64, frame: controller_frame::Frame) {
        let gateways = self.gateways.stated();
        self.envelope(term, gateways, Some(frame)).await;
    }

    /// The first frame fits without yielding while the seat is locked.
    fn welcome(&mut self, term: u64, gateways: u32, welcome: proto::Welcome) {
        let frame = controller_frame::Frame::Welcome(welcome);
        let answer = self.numbered(term, gateways, Some(frame));
        let _ = self.sender.try_send(Ok(answer));
    }

    /// The count that the table states, where it is another than the
    /// session's last frame stated: the count a frame with no member is
    /// owed for ([`Self::alone`]), on a session whose gateway reads its
    /// counts. One load.
    fn moved(&self) -> Option<u32> {
        let gateways = self.gateways.stated();
        (gateways != self.told).then_some(gateways)
    }

    /// Sends one frame with no member under `term`, stating `gateways`, a
    /// count that moved ([`Self::moved`]). A reader of any build takes it.
    /// Its caller sends it only behind the session's `Welcome`.
    async fn alone(&mut self, term: u64, gateways: u32) {
        self.envelope(term, gateways, None).await;
    }

    /// Numbers and sends one frame of `frame`, or of no member, that states
    /// `gateways`, a 0 too.
    async fn envelope(&mut self, term: u64, gateways: u32, frame: Option<controller_frame::Frame>) {
        let answer = self.numbered(term, gateways, frame);
        let _ = self.sender.send(Ok(answer)).await;
    }

    fn numbered(
        &mut self,
        term: u64,
        gateways: u32,
        frame: Option<controller_frame::Frame>,
    ) -> proto::ControllerFrame {
        self.seq += 1;
        self.told = gateways;
        proto::ControllerFrame {
            seq: self.seq,
            term,
            gateways: Some(gateways),
            frame,
        }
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

/// Pushes the door's spec of the standing generation, under `term` (its caller read the fence),
/// unless that is `pushed`, the generation this session pushed last; returns the one pushed last.
/// The door shows the number and the bytes together, so no push names one generation over
/// another's bytes. Nothing is pushed where the store runs no generation or the door does not hold
/// the spec of the one it runs.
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

type Hashing = Vec<proto::ModelHashing>;

/// A sweep pass's shared `HashingPush`: `(epoch, total, encoded_bytes, models)`.
#[derive(Clone, Default)]
pub(crate) struct HashingSnapshot(pub(crate) u32, usize, usize, Arc<[proto::ModelHashing]>);

pub(crate) fn newer(epoch: u32, told: u32) -> bool {
    epoch.wrapping_sub(told).cast_signed() > 0
}

fn max_member(seq: u64, term: u64, gw: u32) -> usize {
    let v = encoding::encoded_len_varint;
    // Tags 1, 2, 8 and 3/9 take 1 byte each; a 4 MiB member length varint takes 4 bytes.
    4 * 1024 * 1024 - 8 - v(seq) - v(term) - v(u64::from(gw))
}

fn warn_cut(gateway: &str, told: usize, total: usize) {
    if let Some(left_out) = total.checked_sub(told).filter(|&n| n > 0) {
        warn!(gateway, told, left_out, "Session frame hit 4 MiB");
    }
}

fn hashing_of(mut sizes: Vec<(String, u32)>, mut used: usize, cap: usize) -> (Hashing, usize) {
    sizes.sort_unstable();
    let mut models = Vec::with_capacity(sizes.len());
    for (model, block_size) in sizes {
        let entry = proto::ModelHashing {
            model,
            block_size,
            kind: proto::HashKind::Token.into(),
            seed_rule: String::new(),
        };
        // Tags 6 (`Welcome.hashing`) and 1 (`HashingPush.models`) both use a 1-byte key.
        let next = used.saturating_add(encoding::message::encoded_len(1, &entry));
        if next > cap {
            break;
        }
        used = next;
        models.push(entry);
    }
    (models, used)
}

fn trim_hashing(models: &mut Hashing, mut used: usize, cap: usize) {
    while used > cap {
        let Some(dropped) = models.pop() else { break };
        used = used.saturating_sub(encoding::message::encoded_len(1, &dropped));
    }
}

pub(crate) fn hashing_snapshot(tables: &KvTables, term: u64, gw: u32) -> HashingSnapshot {
    let (epoch, sizes) = tables.block_sizes();
    let total = sizes.len();
    let (models, bytes) = hashing_of(sizes, 0, max_member(1, term, gw));
    warn_cut("", models.len(), total);
    HashingSnapshot(epoch, total, bytes, Arc::from(models))
}

/// The `SpecAck` arm: keeps the answer with the seat ([`SessionPlace::answered`]), its reason cut
/// to at most [`ANSWER_ERROR_MAX`] bytes on a character boundary; the spec read call lists it. A
/// refusal is logged only where it changed the row's answer (a gateway chooses how many frames it
/// sends): one said again, or of a session that no longer stands, writes nothing. The reason is
/// the gateway's text, logged as an escaped field. Either answer leaves the session standing.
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

/// The status for a refused `Hello`.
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
        Refused::Replaced => replaced(),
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

async fn refused_hello(shared: &Shared, answers: &mut Answers, why: Refused) -> Status {
    match why {
        Refused::Stepped { shown: None, .. } => not_leading(shared, answers).await,
        other => refusal(other),
    }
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
    // The election's steps, marked seen at the stream's open: the waits before the Welcome and
    // the loop after it hear each later step. Every mark is made before the session's read of
    // the fence, so no step after that read is missed.
    let mut steps = shared.steps();
    steps.mark_unchanged();
    let mut election = true;
    // Only a page already has a term. Err(None) means the gateway closed the stream.
    let mut awaited = async |term: Option<u64>, since: &'static str, left: Duration| {
        // The deadline's timer lives as long as the wait: each wait has the
        // stream's deadline whole, or `left`, the rest of the pages' wait.
        let deadline = time::sleep(shared.hello_deadline.min(left));
        tokio::pin!(deadline);
        loop {
            tokio::select! {
                // Polled in order: frame, deadline, step. A late poll that finds the deadline
                // ended beside a frame reads the frame; with no frame the deadline ends the
                // stream whatever step stands, so steps that keep coming hold no silent stream.
                biased;
                first = inbound.message() => match first {
                    Ok(Some(first)) => break Ok(first),
                    Ok(None) => break Err(None),
                    Err(status) => break Err(Some(unread("a Session frame", status))),
                },
                () = &mut deadline => {
                    let frame = if term.is_some() { "HelloPage" } else { "Hello" };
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
                        continue;
                    }
                    let shown = shared.leading(Instant::now());
                    if let Some(read) = term {
                        if let Err(why) = check_hello_term(read, shown) {
                            break Err(Some(refused_hello(shared, answers, why).await));
                        }
                    } else if shown.is_none() {
                        break Err(Some(not_leading(shared, answers).await));
                    }
                }
            }
        }
    };
    let first = match awaited(None, "the stream's open", shared.hello_deadline).await {
        Ok(first) => first,
        Err(ended) => return ended,
    };
    let mut hello = match first.frame {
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
    let mut pages = match Pages::counted(&hello, protocol) {
        Ok(pages) => pages,
        Err(status) => return Some(status),
    };
    let mut now = Instant::now();
    let Some(term) = shared.leading(now) else {
        return Some(not_leading(shared, answers).await);
    };
    let mut said_floor = first.term_floor;
    // Each page's wait ends with its own deadline, or with the pages' wait
    // in all where that is sooner: no wait for a page begins behind it.
    let pages_end = time::Instant::now() + shared.hello_deadline * PAGES_DEADLINES;
    let since = "the frame before it, or within six times that of its Hello";
    while let Some(open) = pages.as_mut().filter(|pages| !pages.whole()) {
        let left = pages_end.saturating_duration_since(time::Instant::now());
        let frame = match awaited(Some(term), since, left).await {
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
        now = Instant::now();
        if let Err(why) = check_hello_term(term, shared.leading(now)) {
            return Some(refused_hello(shared, answers, why).await);
        }
    }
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
        Err(why) => return Some(refused_hello(shared, answers, why).await),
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
    let mut hand = shared.hand(gateway);
    let restored = restore_hello(&seat, &hand, term, now, &hello, protocol, pages.as_mut()).await;
    let (leases_restored, pins_restored) = match restored {
        Ok(counts) => counts,
        Err(why) => {
            hand.back();
            return Some(refused_hello(shared, answers, why).await);
        }
    };
    // The generations that enter from here on, taken ahead of the read of
    // the one that stands: one that enters between the two is shown by the
    // read or told by the wake.
    let mut entries = shared.generations.entries();
    let mut entering = true;
    // The passes of the sweep that find the count of gateways moved, taken
    // ahead of the Welcome, which states the count first: a pass between
    // the two is told by the wake.
    let mut counts = shared.gateways.counts();
    // So are the passes that find a block size of record moved: the Welcome states the sizes.
    let mut resized = shared.gateways.resized();
    // Only a session whose `Hello` says it reads counts waits on the passes, pushed a spec or
    // not: a client that reads no frame would keep each one in its stream's window.
    let mut counting = hello.reads_counts;
    let (generation, _mismatch) = shared.compare_gateway(&hello);
    // The hello stands for the whole session; its digest is not read again.
    hello.settings_digest = Vec::new();
    let mut welcome = proto::Welcome {
        protocol,
        generation,
        controller_id: shared.controller_id.clone(),
        principal: Some(proto::Principal {
            subject: principal.subject.clone(),
            scope: proto::principal::Scope::Gateway.into(),
            method: principal.method.into(),
            role: String::new(),
        }),
        needs: None,
        hashing: Vec::new(),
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
    let (mut sizes_told, mut total, mut bytes) = (0, 0, welcome.encoded_len());
    if let Some(tables) = shared.objects.kv_tables() {
        let (moves, sizes) = tables.block_sizes();
        let cap = max_member(1, term, shared.gateways.stated());
        (sizes_told, total) = (moves, sizes.len());
        (welcome.hashing, bytes) = hashing_of(sizes, bytes, cap);
    }
    let mut kept = 0;
    if let Err(why) = seat.send_welcome(term, |gateways| {
        trim_hashing(&mut welcome.hashing, bytes, max_member(1, term, gateways));
        kept = welcome.hashing.len();
        answers.welcome(term, gateways, welcome);
    }) {
        hand.back();
        return Some(refused_hello(shared, answers, why).await);
    }
    warn_cut(&principal.subject, kept, total);
    let leases = pages.as_ref().map_or(0, Pages::leases);
    let pins = pages.as_ref().map_or(0, Pages::pins);
    shared
        .restores
        .welcomed([leases, pins], [leases_restored, pins_restored]);
    info!(
        gateway = %principal.subject,
        version = %release(&hello.version),
        term,
        generation,
        gateway_generation = hello.generation,
        vetoes = hello.vetoes.len(),
        vetoes_restored,
        leases,
        leases_restored,
        pins,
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
                    // The moved count goes on a session of any version, in a frame with no
                    // member. A replica that leads no more under the session's term states none:
                    // the session ends as at a step.
                    if let Some(status) = fenced(shared, term, Instant::now(), answers).await {
                        break Some(status);
                    }
                    answers.alone(term, gateways).await;
                }
            }
            moved = resized.changed(), if counting => {
                let HashingSnapshot(epoch, total, bytes, shared_models) = resized.borrow().clone();
                if moved.is_err() {
                    counting = false;
                } else if newer(epoch, sizes_told) {
                    if let Some(status) = fenced(shared, term, Instant::now(), answers).await {
                        break Some(status);
                    }
                    sizes_told = epoch;
                    let (gw, mut models) = (answers.gateways.stated(), shared_models.to_vec());
                    trim_hashing(&mut models, bytes, max_member(answers.seq + 1, term, gw));
                    if models.len() < shared_models.len() {
                        warn_cut(&principal.subject, models.len(), total);
                    }
                    let push = controller_frame::Frame::Hashing(proto::HashingPush { models });
                    answers.envelope(term, gw, Some(push)).await;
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

async fn restore_hello(
    seat: &SessionPlace,
    hand: &LeaseHand,
    term: u64,
    now: Instant,
    hello: &proto::Hello,
    protocol: u32,
    pages: Option<&mut Pages>,
) -> Result<(u32, u32), Refused> {
    seat.wait_for_reports(term).await?;
    let (mut leases, mut pins) = (0, 0);
    if let Some(pages) = pages {
        seat.restore_step(term, || {
            hand.release_unlisted(pages, hello.resume, || seat.replaced());
        })
        .await?;
        let mut keys = KeysRead::default();
        while seat
            .restore_step(term, || hand.follow_keys(pages, &mut keys))
            .await?
        {
            tokio::task::yield_now().await;
        }
        for step in pages.steps() {
            leases += seat.restore_step(term, || hand.restored(step, now)).await?;
            tokio::task::yield_now().await;
        }
        for step in pages.pin_steps() {
            pins += seat.restore_step(term, || hand.pinned(step, now)).await?;
            tokio::task::yield_now().await;
        }
    } else if holds_nothing(hello, protocol) {
        seat.restore_step(term, || hand.release_held(|| seat.replaced()))
            .await?;
    } else {
        return Ok((0, 0));
    }
    seat.wait_for_reports(term).await?;
    Ok((leases, pins))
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

/// Tells the gateway's listed turns, [`TURNS_MAX`] tickets a frame in order, under `term` (its
/// caller read the fence). `replaced` is asked under the list's lock ([`Turned::take_unless`]): if
/// a newer session took the seat, this one takes and writes nothing, wakes the list and returns
/// `false`, so no turn is left on a dead stream while the newer session finds its list empty. An
/// uncarried frame's turn is told again to a next session while it stands.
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

/// Tells the leases an arrival named to be put out ([`Turned::take_named`]) under `term`: the
/// gateway puts a request out only where no byte of its answer went, and the lease's end says which
/// it was. Off the turns' list, so only on protocol 3 or later. A session replaced after
/// [`tell_turns`] asked may write a frame no one reads: the request runs on and nothing names its
/// lease again. Each frame counts as a try sent in the engine's log alone ([`Shared::named_sent`]).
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

/// A higher floor can reveal a missed loss or a wiped lease. An [`unbelieved`]
/// floor names the bad field. Floors beyond the budget or reach leave the lease
/// alone. If the clock blocks a floor, the gateway learns when to retry.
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
        Told::Ahead {
            first,
            retry_second,
        } => {
            if first {
                warn!(
                    gateway = %subject,
                    floor,
                    term,
                    retry_second,
                    "the controller's clock has not passed the gateway's term floor"
                );
            }
            return Some(Status::failed_precondition(format!(
                "the gateway's term floor {floor} is above this controller's term {term}. \
                 Retry when the controller's clock reaches second {retry_second} since 2026-01-01 UTC"
            )));
        }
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

/// The `Completed` arm ([`LeaseHand::completed`]). The first failed end of a request the gateway
/// placed itself that meets the session's bound writes one line with the gateway and the worker:
/// such an end has no answer in the stream, and a bound that bites in silence would hide the fault
/// it bounds. Each later one writes a `debug!` line alone.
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
        Some(Frame::Dispatched(dispatched)) => {
            unless_replaced(seat, || hand.dispatched(dispatched, now).err()).await
        }
        Some(Frame::Completed(ended)) => {
            unless_replaced(seat, || completed(subject, hand, ended)).await
        }
        Some(Frame::Released(released)) => {
            unless_replaced(seat, || hand.released(released).err()).await
        }
        Some(Frame::Veto(veto)) => vetoed(seat, veto, now),
        Some(Frame::SpecAck(ack)) => {
            acked(subject, seat, ack);
            None
        }
        Some(Frame::HelloPage(_)) => Some(Status::unimplemented(
            "HelloPage is not served behind a Welcome: a gateway's pages follow a Hello that counts them, on protocol 3",
        )),
    }
}

/// A frame's change to the gateway's leases, refused once a newer session took the seat.
async fn unless_replaced(
    seat: &SessionPlace,
    write: impl FnOnce() -> Option<Status>,
) -> Option<Status> {
    seat.if_seated(write)
        .await
        .unwrap_or_else(|| Some(replaced()))
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/session/tests.rs"]
mod tests;
