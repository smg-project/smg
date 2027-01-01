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
use tokio::{
    sync::{mpsc, Notify},
    time,
};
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
    settings::Mismatch,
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

pub(crate) const GRACE_PERIOD: Duration = Duration::from_secs(10);

pub(crate) const PRESENT_MAX: usize = 4_096;

const RELEASE_MAX: usize = 64;

pub(crate) const HELLO_DEADLINE: Duration = Duration::from_secs(5);

/// How long a `Hello`'s pages may take in all, in [`HELLO_DEADLINE`]s: each page has that
/// deadline whole, so a stream that drips them would else hold its listener with no end.
const PAGES_DEADLINES: u32 = 6;

const NOT_LEADING: &str = "this controller does not lead: find the leader through Leader";

const LISTED_MAX: usize = VETOES_MAX;

const LEADER_POLL: Duration = Duration::from_secs(1);

/// The frames a session sends before its loop reads again: a `Welcome` and the spec behind it, or
/// a `NotLeader`, then the status the stream ends with. A frame past them waits for room.
const OUT_QUEUE: usize = 4;

const TURNS_MAX: usize = 1_024;

type Out = Result<proto::ControllerFrame, Status>;

pub(crate) struct Frames {
    session: Option<Pin<Box<dyn Future<Output = ()> + Send>>>,
    out: mpsc::Receiver<Out>,
}

impl Stream for Frames {
    type Item = Out;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Out>> {
        let this = self.get_mut();
        if let Some(session) = this.session.as_mut() {
            if session.as_mut().poll(cx).is_ready() {
                this.session = None;
            }
        }
        this.out.poll_recv(cx)
    }
}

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

/// `ControllerFrame.gateways` is always written, 0 where the table states no count and on a
/// `NotLeader`, so a gateway reads off its `Welcome` that this controller states counts.
struct Answers {
    sender: mpsc::Sender<Out>,
    seq: u64,
    gateways: Arc<Gateways>,
    told: u32,
    told_window: u64,
}

impl Answers {
    fn over(sender: mpsc::Sender<Out>, gateways: &Arc<Gateways>) -> Self {
        Self {
            sender,
            seq: 0,
            gateways: Arc::clone(gateways),
            told: 0,
            told_window: 0,
        }
    }

    async fn frame(&mut self, term: u64, frame: controller_frame::Frame) {
        let gateways = self.gateways.stated();
        self.envelope(term, gateways, Some(frame)).await;
    }

    /// The first frame fits without yielding while the seat is locked.
    fn welcome(&mut self, term: u64, gateways: u32, window: u64, welcome: proto::Welcome) {
        let frame = controller_frame::Frame::Welcome(welcome);
        let answer = self.numbered(term, gateways, Some(window), Some(frame));
        let _ = self.sender.try_send(Ok(answer));
    }

    fn moved(&self) -> Option<u32> {
        let (gateways, window) = (self.gateways.stated(), self.gateways.current_window());
        (gateways != self.told || window != self.told_window).then_some(gateways)
    }

    async fn alone(&mut self, term: u64, gateways: u32) {
        self.envelope(term, gateways, None).await;
    }

    async fn envelope(&mut self, term: u64, gateways: u32, frame: Option<controller_frame::Frame>) {
        let win = (!matches!(frame, Some(controller_frame::Frame::NotLeader(_))))
            .then(|| self.gateways.current_window());
        let answer = self.numbered(term, gateways, win, frame);
        let _ = self.sender.send(Ok(answer)).await;
    }

    fn numbered(
        &mut self,
        term: u64,
        gateways: u32,
        serving_window: Option<u64>,
        frame: Option<controller_frame::Frame>,
    ) -> proto::ControllerFrame {
        self.seq += 1;
        self.told = gateways;
        self.told_window = serving_window.unwrap_or(self.told_window);
        proto::ControllerFrame {
            seq: self.seq,
            term,
            gateways: Some(gateways),
            serving_window,
            frame,
        }
    }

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

/// Returns the generation pushed last; the door shows the number and the bytes together, so no push
/// names one generation over another's bytes.
async fn push(shared: &Shared, term: u64, pushed: u64, answers: &mut Answers) -> u64 {
    if shared.generations.generation() == pushed {
        return pushed;
    }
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

/// Shared `HashingPush` built once per sweep against the minimum envelope (`seq = 1`, `gw = 0`,
/// `window = 0`) so each session can only trim, never grow, the list.
#[derive(Clone, Default)]
pub(crate) struct HashingSnapshot {
    pub(crate) epoch: u32,
    total: usize,
    bytes: usize,
    models: Arc<[proto::ModelHashing]>,
}

/// True when `epoch` is ahead of `told` in wrapping `u32` order.
pub(crate) fn newer(epoch: u32, told: u32) -> bool {
    epoch.wrapping_sub(told).cast_signed() > 0
}

fn max_member(seq: u64, term: u64, gw: u32, window: u64) -> usize {
    let v = encoding::encoded_len_varint;
    // Tags 1, 2, 8, 10 and 3/9 take 1 byte each; a 4 MiB member length varint takes 4 bytes.
    4 * 1024 * 1024 - 9 - v(seq) - v(term) - v(u64::from(gw)) - v(window)
}

fn warn_cut(gateway: &str, told: usize, total: usize) {
    if let Some(left_out) = total.checked_sub(told).filter(|&n| n > 0) {
        warn!(
            %gateway,
            told,
            left_out,
            "the block sizes of record pass a Session frame's 4 MiB: the gateway is told no size for the models left out"
        );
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

pub(crate) fn hashing_snapshot(tables: &KvTables, term: u64) -> HashingSnapshot {
    let (epoch, sizes) = tables.block_sizes();
    let total = sizes.len();
    let (models, bytes) = hashing_of(sizes, 0, max_member(1, term, 0, 0));
    if let Some(left_out) = total.checked_sub(models.len()).filter(|&n| n > 0) {
        warn!(
            told = models.len(),
            left_out,
            "the block sizes of record pass a HashingPush's 4 MiB: no reading gateway is told a size for the models left out"
        );
    }
    HashingSnapshot {
        epoch,
        total,
        bytes,
        models: Arc::from(models),
    }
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

/// A message over the transport's limit becomes `resource_exhausted`: the contract never raises the
/// transport's code for that one.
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

fn release(version: &str) -> &str {
    if version.len() <= RELEASE_MAX && version.bytes().all(|byte| byte.is_ascii_graphic()) {
        version
    } else {
        "(unreadable)"
    }
}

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

/// `Some` is the status the stream ends with; `None` is a stream the gateway closed.
async fn session(
    shared: &Shared,
    principal: &Principal,
    mut inbound: Streaming<proto::GatewayFrame>,
    answers: &mut Answers,
) -> Option<Status> {
    // Steps are marked seen here, before the session's read of the fence, so no step after that
    // read is missed.
    let mut steps = shared.steps();
    steps.mark_unchanged();
    let mut election = true;
    // Only a page already has a term. Err(None) means the gateway closed the stream.
    let mut awaited = async |term: Option<u64>, since: &'static str, left: Duration| {
        let deadline = time::sleep(shared.hello_deadline.min(left));
        tokio::pin!(deadline);
        loop {
            tokio::select! {
                // Polled in order: frame, deadline, step; with no frame the deadline ends the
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
    // Taken ahead of the read of the standing generation: one that enters between the two is shown
    // by the read or told by the wake.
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
    let (generation, mut mismatch) = shared.compare_gateway(&hello);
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
        decide_window: decide::WINDOW,
        max_decide_streams: decide::MAX_STREAMS,
        dispatch_ttl_ms: millis(DISPATCH_TTL),
        grace_period_ms: millis(seat.grace()),
        leader_poll_ms: millis(LEADER_POLL),
        leases_restored,
        pins_restored,
        vetoes_restored: u32::try_from(vetoes_restored).unwrap_or(u32::MAX),
        supports_tried_engines: false,
    };
    let (mut sizes_told, mut total, mut bytes) = (0, 0, welcome.encoded_len());
    if let Some(tables) = shared.objects.kv_tables() {
        let (moves, sizes) = tables.block_sizes();
        (sizes_told, total) = (moves, sizes.len());
        (welcome.hashing, bytes) = hashing_of(sizes, bytes, max_member(1, term, 0, 0));
    }
    answers.gateways.refresh_window_for_term(term);
    let mut kept = 0;
    if let Err(why) = seat.send_welcome(term, |gateways| {
        let win = answers.gateways.current_window();
        trim_hashing(
            &mut welcome.hashing,
            bytes,
            max_member(1, term, gateways, win),
        );
        kept = welcome.hashing.len();
        answers.welcome(term, gateways, win, welcome);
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
    drop(pages);
    // Pushed behind the Welcome from generation 0, whatever number the Hello states: no generation
    // was pushed on this session yet.
    let mut pushed = push(shared, term, 0, answers).await;

    let turns = if protocol >= TAKES_TICKETS {
        let Some((list, wake)) =
            shared.turned_for_session_unless(gateway, seat.session(), || seat.replaced())
        else {
            hand.back();
            return Some(replaced());
        };
        Some((list, wake))
    } else {
        None
    };

    let status = loop {
        let attached = turns.as_ref().map(|(list, wake)| (&**list, wake));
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
                if let Some(Frame::SpecAck(ack)) = &frame.frame {
                    if ack.accepted
                        && pushed != 0
                        && ack.generation == pushed
                        && shared.generations.generation() == pushed
                    {
                        Mismatch::clear_on_convergence(&mut mismatch);
                    }
                }
            }
            stepped = steps.changed(), if election => {
                if stepped.is_err() {
                    election = false;
                } else if let Some(status) = fenced(shared, term, Instant::now(), answers).await {
                    break Some(status);
                }
            }
            entered = entries.changed(), if entering => {
                if entered.is_err() {
                    entering = false;
                } else if let Some(status) = fenced(shared, term, Instant::now(), answers).await {
                    break Some(status);
                } else {
                    pushed = push(shared, term, pushed, answers).await;
                }
            }
            counted = counts.changed(), if counting => {
                if counted.is_err() {
                    counting = false;
                } else if let Some(gateways) = answers.moved() {
                    if let Some(status) = fenced(shared, term, Instant::now(), answers).await {
                        break Some(status);
                    }
                    let last = answers.seq;
                    if !tell_turns(attached, || seat.replaced(), term, answers).await {
                        break Some(replaced());
                    }
                    if let Some(status) =
                        tell_named(shared, attached, || seat.replaced(), term, last, answers).await
                    {
                        break Some(status);
                    }
                    // The count goes alone only where no other frame is due. One that went states
                    // it, and may have waited past the lead: what else is due has its own wake.
                    let sizes_due = newer(resized.borrow().epoch, sizes_told);
                    if answers.seq == last && !sizes_due {
                        pushed = push(shared, term, pushed, answers).await;
                        if answers.seq == last {
                            answers.alone(term, gateways).await;
                        }
                    }
                }
            }
            moved = resized.changed(), if counting => {
                let snap = resized.borrow().clone();
                if moved.is_err() {
                    counting = false;
                } else if newer(snap.epoch, sizes_told) {
                    if let Some(status) = fenced(shared, term, Instant::now(), answers).await {
                        break Some(status);
                    }
                    sizes_told = snap.epoch;
                    let (gw, win) = (answers.gateways.stated(), answers.gateways.current_window());
                    let mut models = snap.models.to_vec();
                    trim_hashing(&mut models, snap.bytes, max_member(answers.seq + 1, term, gw, win));
                    if models.len() < snap.models.len() {
                        warn_cut(&principal.subject, models.len(), snap.total);
                    }
                    let push = controller_frame::Frame::Hashing(proto::HashingPush { models });
                    let answer = answers.numbered(term, gw, Some(win), Some(push));
                    let _ = answers.sender.send(Ok(answer)).await;
                }
            }
            () = told(attached.map(|(_, wake)| &**wake)), if attached.is_some() => {
                if handed_on(attached, seat.replaced()) {
                    break Some(replaced());
                }
                if let Some(status) = fenced(shared, term, Instant::now(), answers).await {
                    break Some(status);
                }
                // The seat is asked again under the list's lock: a newer session may have taken the
                // seat since the question above.
                let last = answers.seq;
                if !tell_turns(attached, || seat.replaced(), term, answers).await {
                    break Some(replaced());
                }
                if let Some(status) =
                    tell_named(shared, attached, || seat.replaced(), term, last, answers).await
                {
                    break Some(status);
                }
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
        let mismatched = seat
            .restore_step(term, || {
                hand.release_unlisted(pages, hello.resume, || seat.replaced())
            })
            .await?;
        if mismatched != 0 {
            warn!(gateway = %hello.gateway_id, mismatched, "a gateway's pages list dispatched leases as the other kind, copy or live: each is released as expired");
        }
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

async fn told(wake: Option<&Notify>) {
    match wake {
        Some(wake) => wake.notified().await,
        None => future::pending().await,
    }
}

fn handed_on(turns: Option<(&Turned, &Arc<Notify>)>, replaced: bool) -> bool {
    if let (Some((turns, wake)), true) = (turns, replaced) {
        turns.again_for(wake);
    }
    replaced
}

/// If a newer session took the seat, this one writes nothing and returns `false` so no turn goes
/// to a dead stream; the successor's own `turned_for_session` attach wakes it for standing turns.
async fn tell_turns(
    turns: Option<(&Turned, &Arc<Notify>)>,
    replaced: impl FnOnce() -> bool,
    term: u64,
    answers: &mut Answers,
) -> bool {
    let Some((turns, wake)) = turns else {
        return true;
    };
    let Some(taken) = turns.take_unless(replaced) else {
        turns.again_for(wake);
        return false;
    };
    for tickets in taken.chunks(TURNS_MAX) {
        let tickets = tickets.to_vec();
        let frame = controller_frame::Frame::Turns(proto::Turns { tickets });
        answers.frame(term, frame).await;
    }
    true
}

/// One by one, up to `named_now()`, rechecking the fence behind any send since `last`. Leaves
/// untold leases on replacement; a dropped stream leaves them too (`Tickets::turned_for_session`).
async fn tell_named(
    shared: &Shared,
    turns: Option<(&Turned, &Arc<Notify>)>,
    gone: impl Fn() -> bool,
    term: u64,
    last: u64,
    answers: &mut Answers,
) -> Option<Status> {
    let list = turns.map(|(list, _)| list);
    for _ in 0..list.map_or(0, Turned::named_now) {
        if answers.seq != last {
            if let Some(status) = fenced(shared, term, Instant::now(), answers).await {
                return Some(status);
            }
        }
        let Some(lease_id) = list.and_then(|turns| turns.next_named_unless(&gone)) else {
            break;
        };
        let reason = String::new();
        let frame = controller_frame::Frame::Preempt(proto::Preempt { lease_id, reason });
        answers.frame(term, frame).await;
        shared.named_sent(1);
    }
    handed_on(turns, gone()).then(replaced)
}

/// `None` while the fence shows `term`.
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

fn replaced() -> Status {
    Status::aborted(SESSION_REPLACED)
}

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
    // An entry with nothing remaining is no veto: it takes no place among a worker's kinds.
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

/// A duration of zero ends at the frame's instant, which the table reads as no veto: it lifts as
/// `clear` does.
fn vetoed(seat: &SessionPlace, veto: &proto::GatewayVeto, now: Instant) -> Option<Status> {
    if veto.kind == 0 {
        return Some(Status::invalid_argument(
            "GatewayVeto names no kind: KIND_UNSPECIFIED is not a veto",
        ));
    }
    let until = (!veto.clear).then(|| now + Duration::from_micros(veto.for_micros.into()));
    match seat.veto(WorkerId(veto.worker_id), veto.kind, until, now) {
        Vetoed::Shown => None,
        Vetoed::Replaced => Some(replaced()),
        Vetoed::NoWorker => {
            debug!(
                worker = veto.worker_id,
                kind = veto.kind,
                "a veto on a worker with no row is dropped"
            );
            None
        }
        // A veto dropped in silence would leave the gateway believing a veto stands that the store
        // does not hold, so the session ends by name.
        Vetoed::Full => Some(Status::resource_exhausted(format!(
            "GatewayVeto would stand one kind more than the {KINDS_MAX} a worker holds for one gateway"
        ))),
        Vetoed::Over => Some(Status::resource_exhausted(format!(
            "GatewayVeto would stand one veto more than the {VETOES_MAX} a gateway holds"
        ))),
    }
}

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

/// `Some` ends the session; the frame is then not applied.
async fn judge(
    shared: &Shared,
    subject: &str,
    hand: &mut LeaseHand,
    term: u64,
    seat: &SessionPlace,
    frame: &proto::GatewayFrame,
    answers: &mut Answers,
) -> Option<Status> {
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
