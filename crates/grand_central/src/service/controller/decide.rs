use std::{
    future::{self, Future},
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        Arc,
    },
    task::{self, Context, Poll, Waker},
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use tokio::{
    sync::{mpsc, watch},
    task::coop::{has_budget_remaining, unconstrained},
};
use tonic::{codegen::tokio_stream::Stream, Status, Streaming};

use super::{
    decision_slots::{Job, Refused},
    gateways::Presence,
    principal::Principal,
    service::{LeaseHand, Shared},
    session,
    wire::{self, Checked, Refusal},
};
use crate::{
    service::{
        proto::{self, busy::Reason},
        protocol::TAKES_TICKETS,
    },
    store::GatewayId,
    tracking::lease::ReleaseReason,
};

pub(crate) const WINDOW: u32 = 128;

/// Per-gateway stream cap advertised as `Welcome.max_decide_streams`.
pub(crate) const MAX_STREAMS: u32 = 256;

/// Minimum open decide streams before native requests run inline on Tokio workers.
/// Inline streams run serially per task, so the active threshold is `deciders.max(this)` to keep
/// sharded OS fan-out when fewer streams than deciders are open (including single-stream gateways).
pub(crate) const INLINE_STREAM_THRESHOLD: u32 = 4;

pub(crate) const NO_SESSION: &str = "no session of this gateway stands on this controller: a decide stream is a present gateway's (say Hello on a Session stream first)";

pub(crate) const CLOSING: &str =
    "this controller closes its listeners: open the decide stream on the leader (ask Leader)";

type Out = Result<proto::DecideAnswer, Status>;

/// Poll presence loss and shutdown outside the runtime budget, or a task that spent its budget
/// could get `Pending` without registering its waker and sleep through either event.
type Wake = Pin<Box<dyn Future<Output = ()> + Send>>;

fn ended(mut presence: Presence) -> Wake {
    Box::pin(unconstrained(async move { presence.ended().await }))
}

pub(crate) struct Streams {
    cap: u32,
    open: Mutex<FxHashMap<GatewayId, u32>>,
    open_streams: AtomicU32,
}

impl Streams {
    pub(crate) fn new(cap: u32) -> Self {
        Self {
            cap,
            open: Mutex::default(),
            open_streams: AtomicU32::new(0),
        }
    }

    fn place(self: &Arc<Self>, gateway: GatewayId) -> Option<Place> {
        let mut open = self.open.lock();
        let held = open.get(&gateway).copied().unwrap_or(0);
        if held >= self.cap {
            return None;
        }
        open.insert(gateway, held + 1);
        self.open_streams.fetch_add(1, Ordering::Relaxed);
        Some(Place {
            streams: Arc::clone(self),
            gateway,
        })
    }

    #[inline]
    pub(crate) fn open_streams(&self) -> u32 {
        self.open_streams.load(Ordering::Relaxed)
    }

    /// Opening and dropping streams can block on the copy; decisions never take this lock.
    pub(crate) fn held(&self) -> FxHashMap<GatewayId, u32> {
        self.open.lock().clone()
    }
}

struct Place {
    streams: Arc<Streams>,
    gateway: GatewayId,
}

impl Drop for Place {
    fn drop(&mut self) {
        let mut open = self.streams.open.lock();
        match open.get_mut(&self.gateway) {
            Some(held) if *held > 1 => *held -= 1,
            _ => {
                open.remove(&self.gateway);
            }
        }
        self.streams.open_streams.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Default)]
struct Polling(Mutex<Option<Waker>>);

struct Side {
    woken: AtomicBool,
    task: Arc<Polling>,
}

impl task::Wake for Side {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        // Set the mark before waking the task that reads it. Clone under lock and wake outside.
        self.woken.store(true, Ordering::Release);
        let task = self.task.0.lock().clone();
        if let Some(task) = task {
            task.wake();
        }
    }
}

struct Asked {
    side: Arc<Side>,
    waker: Waker,
    slept: bool,
}

impl Asked {
    fn of(task: &Arc<Polling>) -> Self {
        let side = Arc::new(Side {
            woken: AtomicBool::new(false),
            task: Arc::clone(task),
        });
        Self {
            waker: Waker::from(Arc::clone(&side)),
            side,
            slept: false,
        }
    }

    /// Clear the mark before polling even if already due. This poll serves the old wake,
    /// and a wake racing the poll must trigger another.
    fn due(&mut self) -> bool {
        let woken = self.side.woken.swap(false, Ordering::AcqRel);
        !self.slept || woken
    }

    /// With budget left, the side holds the waker. Budget exhaustion can return `Pending`
    /// before registration, so retry on the next poll even before the runtime wakes it.
    fn left_pending(&mut self) {
        self.slept = has_budget_remaining();
    }

    #[inline(always)]
    fn not_pending(&mut self) {
        self.slept = false;
    }

    #[inline(always)]
    fn context(&self) -> Context<'_> {
        Context::from_waker(&self.waker)
    }
}

pub(crate) struct Answers<S = Streaming<proto::DecideRequest>> {
    shared: Arc<Shared>,
    gateway: GatewayId,
    hand: LeaseHand,
    inbound: Option<S>,
    decided: mpsc::Receiver<wire::Decided>,
    sender: mpsc::Sender<wire::Decided>,
    /// The stream's fence term at its last presence check, or `None` before the first.
    /// The table can read a different term under its lock.
    placed: Option<u64>,
    presence: Option<Presence>,
    /// Only the drain sends on this, once: a stream ends at any change, not only at `true`.
    stop: watch::Receiver<bool>,
    gone: Wake,
    closing: Wake,
    armed: Option<Waker>,
    polling: Arc<Polling>,
    polled: Option<Waker>,
    frames: Asked,
    answers: Asked,
    credit: u32,
    left: u32,
    deciding: u32,
    own: Option<(proto::DecideAnswer, bool)>,
    ended: bool,
    _place: Place,
}

pub(crate) fn serve<S>(
    shared: Arc<Shared>,
    principal: &Principal,
    inbound: S,
) -> Result<Answers<S>, Status> {
    let gateway = principal.gateway();
    let stop = shared.stop.clone();
    if *stop.borrow() {
        return Err(Status::unavailable(CLOSING));
    }
    let now = shared.deciders.now();
    let (placed, presence) = match shared.leading(now) {
        Some(term) => {
            let presence = shared.present(gateway, now)?;
            (Some(term), Some(presence))
        }
        None => (None, None),
    };
    let gone = presence
        .clone()
        .map_or_else(|| Box::pin(future::pending()) as Wake, ended);
    let place = shared.streams.place(gateway).ok_or_else(|| {
        Status::resource_exhausted(format!(
            "the gateway holds its cap of {} decide streams on this controller",
            shared.streams.cap
        ))
    })?;
    let mut word = stop.clone();
    let closing = Box::pin(unconstrained(async move {
        let _ = word.wait_for(|stop| *stop).await;
    }));
    let (sender, decided) = mpsc::channel(WINDOW as usize);
    let hand = shared.hand(gateway);
    let polling = Arc::new(Polling::default());
    Ok(Answers {
        shared,
        gateway,
        hand,
        inbound: Some(inbound),
        decided,
        sender,
        placed,
        presence,
        stop,
        gone,
        closing,
        armed: None,
        frames: Asked::of(&polling),
        answers: Asked::of(&polling),
        polling,
        polled: None,
        credit: WINDOW,
        left: 0,
        deciding: 0,
        own: None,
        ended: false,
        _place: place,
    })
}

fn refused(refusal: Refusal) -> Status {
    Status::invalid_argument(refusal.to_string())
}

impl<S> Answers<S> {
    fn end(&mut self, status: Status) -> Poll<Option<Out>> {
        self.ended = true;
        Poll::Ready(Some(Err(status)))
    }

    fn leave(&mut self, answer: proto::DecideAnswer, spent: bool) -> Poll<Option<Out>> {
        self.left += u32::from(spent);
        Poll::Ready(Some(Ok(answer)))
    }

    /// Recheck the fence and dispatch span at one instant; loss of the deciding term takes
    /// precedence over a lease with less than 1 ms left.
    fn fenced(&self, decided: wire::Decided) -> proto::DecideAnswer {
        let (id, term, decision, lease, encode, minted, would_refuse) = match decided {
            wire::Decided::Decision {
                id,
                term,
                decision,
                lease,
                encode,
                minted,
                would_refuse,
            } => (id, term, decision, lease, encode, minted, would_refuse),
            wire::Decided::Frame(frame) => return frame,
        };
        let deciders = &self.shared.deciders;
        let now = deciders.now();
        let lease = lease.map(|leased| leased.sent_at(now));
        let stopped = if self.shared.leading(now) != Some(term) {
            Some((Reason::NotLeader, ReleaseReason::Abandoned))
        } else if lease.as_ref().is_some_and(wire::Leased::spent) {
            Some((Reason::BudgetGoneOnArrival, ReleaseReason::LateDecision))
        } else {
            None
        };
        let Some((reason, release)) = stopped else {
            return wire::decided(id, term, &decision, lease.as_ref(), encode, would_refuse);
        };
        if let Some(leased) = lease {
            self.hand.given_up(&leased, release);
        }
        // A ticket the answer minted goes with it: `Busy` names no number.
        if let Some(ticket) = minted {
            self.hand.unheard(ticket);
        }
        deciders.busy(id, reason)
    }

    fn stream_ended(&self) -> Option<Status> {
        if self.presence.as_ref().is_some_and(Presence::is_ended) {
            return Some(Status::failed_precondition(NO_SESSION));
        }
        if self.stop.has_changed().unwrap_or(true) {
            return Some(Status::unavailable(CLOSING));
        }
        None
    }

    fn abandon(&mut self, decided: wire::Decided) {
        self.shared.deciders.counts().record_stream_drops(1);
        if let wire::Decided::Decision { lease, minted, .. } = decided {
            if let Some(leased) = lease {
                self.hand.given_up(&leased, ReleaseReason::Abandoned);
            }
            if let Some(ticket) = minted {
                self.hand.unheard(ticket);
            }
            self.hand.back();
        }
    }

    #[inline]
    fn inline_threshold(&self) -> u32 {
        self.shared.deciders.slots().max(INLINE_STREAM_THRESHOLD)
    }

    fn take(&mut self, frame: proto::DecideRequest, allow_inline: bool) -> Result<(), Status> {
        let deciders = &self.shared.deciders;
        let received = deciders.now();
        // Even `Busy` echoes the id, so check `wire::MAX_REQUEST_ID` before replying.
        let mut request = Checked::new(frame).map_err(refused)?;
        if self.credit == 0 {
            let busy = deciders.busy(request.into_id(), Reason::NoCredit);
            self.own = Some((busy, false));
            return Ok(());
        }
        self.credit -= 1;
        let Some(term) = self.shared.leading(received) else {
            let busy = deciders.busy(request.into_id(), Reason::NotLeader);
            self.own = Some((busy, true));
            return Ok(());
        };
        if self.placed != Some(term) {
            let presence = self.shared.present(self.gateway, received)?;
            self.gone = ended(presence.clone());
            self.presence = Some(presence);
            self.armed = None;
            self.placed = Some(term);
        }
        // Read the shared session version once at receipt without locking. Issue tickets only
        // if that version supports them. A replacement's version is zero until its `Hello`.
        let speaks = self.presence.as_ref().map_or(0, Presence::speaks);
        if speaks < TAKES_TICKETS {
            request.say_no_ticket();
        }
        if request.budget().is_zero() {
            let busy = deciders.busy(request.into_id(), Reason::BudgetGoneOnArrival);
            self.own = Some((busy, true));
            return Ok(());
        }
        let request = if allow_inline {
            match deciders.try_decide_inline(request, self.gateway, received) {
                Ok(decided) => {
                    if let Some(status) = self.stream_ended() {
                        self.abandon(decided);
                        return Err(status);
                    }
                    self.own = Some((self.fenced(decided), true));
                    return Ok(());
                }
                Err(request) => request,
            }
        } else {
            request
        };
        let job = Job {
            request,
            gateway: self.gateway,
            received,
            answers: self.sender.clone(),
        };
        match deciders.submit(job) {
            None => self.deciding += 1,
            Some((Refused::Full, job)) => {
                let busy = deciders.busy(job.request.into_id(), Reason::QueueDepth);
                self.own = Some((busy, true));
            }
            Some((Refused::Gone, job)) => {
                deciders.counts().record_decider_gone();
                let busy = deciders.busy(job.request.into_id(), Reason::Unspecified);
                self.own = Some((busy, true));
            }
        }
        Ok(())
    }
}

impl<S> Drop for Answers<S> {
    /// Close the queue first so deciders release leases on failed sends; call [`LeaseHand::back`]
    /// last: it applies pending releases at idle files and leaves the rest to the thread at work.
    fn drop(&mut self) {
        self.decided.close();
        let abandoned = ReleaseReason::Abandoned;
        let mut dropped = 0;
        while let Ok(decided) = self.decided.try_recv() {
            dropped += 1;
            if let wire::Decided::Decision { lease, minted, .. } = decided {
                if let Some(leased) = lease {
                    self.hand.given_up(&leased, abandoned);
                }
                if let Some(ticket) = minted {
                    self.hand.unheard(ticket);
                }
            }
        }
        if dropped != 0 {
            self.shared.deciders.counts().record_stream_drops(dropped);
        }
        self.hand.back();
    }
}

impl<S> Stream for Answers<S>
where
    S: Stream<Item = Result<proto::DecideRequest, Status>> + Unpin,
{
    type Item = Out;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Out>> {
        let this = self.get_mut();
        if this.ended {
            return Poll::Ready(None);
        }
        if let Some(status) = this.stream_ended() {
            return this.end(status);
        }
        let half = (WINDOW / 2).max(1);
        if this.left >= half {
            let grant = this.left;
            this.left = 0;
            this.credit += grant;
            let term = this.shared.deciders.known_term();
            return Poll::Ready(Some(Ok(wire::credit(term, grant))));
        }
        if this.deciding == 0
            && this.own.is_none()
            && this.shared.streams.open_streams() >= this.inline_threshold()
            && !this.shared.deciders.has_plugins()
        {
            let Some(inbound) = this.inbound.as_mut() else {
                this.ended = true;
                return Poll::Ready(None);
            };
            this.frames.not_pending();
            match Pin::new(inbound).poll_next(cx) {
                Poll::Ready(Some(Ok(frame))) => {
                    if let Err(status) = this.take(frame, true) {
                        return this.end(status);
                    }
                    if let Some((answer, spent)) = this.own.take() {
                        return this.leave(answer, spent);
                    }
                }
                Poll::Ready(Some(Err(status))) => {
                    return this.end(session::unread("a DecideRequest", status));
                }
                Poll::Ready(None) => {
                    this.inbound = None;
                    this.ended = true;
                    return Poll::Ready(None);
                }
                Poll::Pending => {
                    let armed = this.armed.as_ref();
                    if !armed.is_some_and(|armed| armed.will_wake(cx.waker())) {
                        if this.gone.as_mut().poll(cx).is_ready() {
                            return this.end(Status::failed_precondition(NO_SESSION));
                        }
                        if this.closing.as_mut().poll(cx).is_ready() {
                            return this.end(Status::unavailable(CLOSING));
                        }
                        this.armed = Some(cx.waker().clone());
                    }
                    return Poll::Pending;
                }
            }
        }
        let polled = this.polled.as_ref();
        if !polled.is_some_and(|polled| polled.will_wake(cx.waker())) {
            *this.polling.0.lock() = Some(cx.waker().clone());
            this.polled = Some(cx.waker().clone());
        }
        if this.inbound.is_some() && this.frames.due() {
            this.frames.not_pending();
            while this.own.is_none() {
                let Some(inbound) = this.inbound.as_mut() else {
                    break;
                };
                let mut side = this.frames.context();
                match Pin::new(inbound).poll_next(&mut side) {
                    Poll::Pending => {
                        this.frames.left_pending();
                        break;
                    }
                    Poll::Ready(None) => this.inbound = None,
                    Poll::Ready(Some(Err(status))) => {
                        return this.end(session::unread("a DecideRequest", status));
                    }
                    Poll::Ready(Some(Ok(frame))) => {
                        if let Err(status) = this.take(frame, false) {
                            return this.end(status);
                        }
                    }
                }
            }
        }
        // Ready decisions precede the local reply. They're older and their budgets are running.
        // Hold at most one local reply and pause reads so refusals can't starve decisions.
        if this.answers.due() {
            let mut side = this.answers.context();
            match this.decided.poll_recv(&mut side) {
                Poll::Ready(Some(decided)) => {
                    this.answers.not_pending();
                    this.deciding -= 1;
                    let answer = this.fenced(decided);
                    return this.leave(answer, true);
                }
                // The stream holds a sender of its own: the queue has no end.
                Poll::Ready(None) => this.answers.not_pending(),
                Poll::Pending => this.answers.left_pending(),
            }
        }
        if let Some((answer, spent)) = this.own.take() {
            return this.leave(answer, spent);
        }
        if this.inbound.is_none() && this.deciding == 0 {
            this.ended = true;
            return Poll::Ready(None);
        }
        // The fast checks above need one load each. Register both waits before sleeping,
        // including while a decider holds a request. Re-arm on a new waker or presence.
        let armed = this.armed.as_ref();
        if !armed.is_some_and(|armed| armed.will_wake(cx.waker())) {
            if this.gone.as_mut().poll(cx).is_ready() {
                return this.end(Status::failed_precondition(NO_SESSION));
            }
            if this.closing.as_mut().poll(cx).is_ready() {
                return this.end(Status::unavailable(CLOSING));
            }
            this.armed = Some(cx.waker().clone());
        }
        Poll::Pending
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/decide/tests.rs"]
mod tests;
