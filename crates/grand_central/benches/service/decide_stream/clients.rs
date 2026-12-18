//! Gateway clients share one session. Only gateway rows report picks through it.

use std::{
    mem,
    net::SocketAddr,
    sync::{atomic::Ordering, mpsc as std_mpsc, Arc},
    thread,
    time::{Duration, Instant},
};

use smg_grand_central::{
    engine::WorkerId,
    service::proto::{
        completed::Class, controller_frame, decide_answer::Answer, decision::Outcome,
        gateway_frame::Frame, grand_central_client::GrandCentralClient, identity, Completed,
        ControllerFrame, DecideAnswer, DecideRequest, Decision, Dispatched, EncodeItems,
        GatewayFrame, HashKind, Hello, Identity, Phase as WirePhase, RequestFacts as WireFacts,
        Side,
    },
    store::{GatewayId, Hand, MemoryStore},
    tracking::{self, Dispatch, LeaseId, ReleaseReason, Said, Side as LeaseSide, TransportClass},
};
use tokio::{runtime, sync::mpsc};
use tonic::{
    codegen::tokio_stream::wrappers::ReceiverStream, metadata::AsciiMetadataValue,
    transport::Channel, Request, Streaming,
};

use super::{
    allocator::{counting, CALLS, COUNTING},
    kernel, model,
    threads::{Spent, SESSION},
    Road, Shape,
};

const GATEWAY: &str = "bench-gateway";

/// Size above every row's in-flight count. A later request can still reuse a slow
/// request's slot, so check the ID before timing its answer.
const RING: u64 = 1_024;
const BUDGET_MICROS: u32 = 5_000_000;
/// Cycle through prompts at the default decision depth in blocks of 16 tokens.
const PROMPTS: u64 = 64;
const BLOCKS: u64 = 4_096;
const BLOCK_TOKENS: u64 = 16;
/// For token limits, match TOKENS_IN to BODY so each true-up adds the output tokens.
const BODY: u32 = 64;
const TOKENS_IN: u32 = 64;
const TOKENS_OUT: u32 = 16;
/// The load limit's admission must cover this priority.
const HELD_BAND: i32 = -100;
/// A stream's window of credit, as the `Welcome` states it.
const WINDOW: u64 = 128;
/// Only measured open-loop handoffs with lag above this threshold count as late.
const LATE: Duration = Duration::from_micros(100);

/// Batch reports to avoid measuring a session thread wake per request.
pub(super) const REPORTS: usize = 16;

/// The gateway listener accepts the stated identity.
fn stated<T>(message: T) -> Request<T> {
    let mut request = Request::new(message);
    request
        .metadata_mut()
        .insert("x-smg-principal", AsciiMetadataValue::from_static(GATEWAY));
    request
}

async fn connect(addr: SocketAddr) -> GrandCentralClient<Channel> {
    GrandCentralClient::connect(format!("http://{addr}"))
        .await
        .expect("the listener accepts")
}

/// Hold both ends to keep the welcomed session open.
async fn hello(addr: SocketAddr) -> (mpsc::Sender<GatewayFrame>, Streaming<ControllerFrame>) {
    let mut client = connect(addr).await;
    // Room for the frames of one hand-over of reports: they leave together.
    let (frames, sent) = mpsc::channel(2 * REPORTS);
    let mut answers = client
        .session(stated(ReceiverStream::new(sent)))
        .await
        .expect("the stream opens")
        .into_inner();
    let mut hello = Hello::default();
    GATEWAY.clone_into(&mut hello.gateway_id);
    hello.protocol_min = 2;
    hello.protocol_max = 2;
    frames
        .send({
            let mut gateway_frame = GatewayFrame::default();
            gateway_frame.seq = 0;
            gateway_frame.term_floor = 0;
            gateway_frame.frame = Some(Frame::Hello(hello));
            gateway_frame
        })
        .await
        .expect("the stream takes the Hello");
    let answer = answers
        .message()
        .await
        .expect("a frame, not a status")
        .expect("a frame, not the stream's end");
    let window = match &answer.frame {
        Some(controller_frame::Frame::Welcome(welcome)) => u64::from(welcome.decide_window),
        _ => 0,
    };
    assert_eq!(
        window, WINDOW,
        "a Welcome answers a Hello, with the window the open loop counts by: {answer:?}"
    );
    (frames, answers)
}

/// One stream's measured results. Busy answers include warmup.
pub(super) struct Tally {
    /// Round trips in nanoseconds, omitted for count runs.
    pub(super) nanos: Vec<u64>,
    /// The measured answers, whether their round trips were kept.
    pub(super) answered: u64,
    pub(super) busy: u64,
    /// First measured receipt and end of the answer loop, before flushing reports.
    pub(super) opened: Instant,
    pub(super) closed: Instant,
    /// The allocator's calls over the measured decisions, where it counted.
    pub(super) calls: u64,
    /// The measured requests an open loop handed over late.
    pub(super) late: u64,
    /// Due without credit in the open loop.
    pub(super) local: u64,
    /// Closed-loop answers whose send times were overwritten in the ring.
    pub(super) overtaken: u64,
    /// Measured picks grouped by the top three scores. The counts are for all distinct,
    /// last two tied, first two tied and all tied, in that order.
    pub(super) ties: [u64; 4],
    /// The measured picks whose trace held fewer than three rows.
    pub(super) short: u64,
    /// The measured picks whose answer carried a lease.
    pub(super) leases: u64,
}

impl Tally {
    fn count(&mut self, pick: Option<&Answered>) {
        let Some(pick) = pick else {
            return;
        };
        if let Some(count) = self.ties.get_mut(pick.place) {
            *count += 1;
        }
        self.short += u64::from(pick.short);
        self.leases += u64::from(pick.lease.is_some());
    }
}

/// Must match the store's lease key for the stated subject.
fn gateway() -> GatewayId {
    GatewayId(smg_grand_central::engine::fingerprint(GATEWAY.as_bytes()))
}

struct Answered {
    /// Its place in the stream's tally of ties ([`Tally::ties`]).
    place: usize,
    /// Its trace held fewer than the three rows a place reads.
    short: bool,
    lease: Option<u64>,
    /// The pick's first target: the member a gateway dispatches to.
    served: u64,
    decode: Option<u64>,
}

/// A session accepts an unknown lease. Use zero for picks without one.
#[derive(Clone, Copy)]
pub(super) struct Over {
    lease: u64,
    served: u64,
}

/// How a stream reports an answered request as over.
pub(super) enum Ends {
    /// Each stream creates its own hand on its first lease report.
    Door(Arc<MemoryStore>, Option<Hand>),
    /// Send up to [`REPORTS`] picks together for the session to report as dispatch and completion.
    Session {
        reports: mpsc::Sender<Vec<Over>>,
        held: Vec<Over>,
    },
}

impl Clone for Ends {
    fn clone(&self) -> Self {
        match self {
            Self::Door(store, _) => Self::Door(Arc::clone(store), None),
            Self::Session { reports, held } => Self::Session {
                reports: reports.clone(),
                held: held.clone(),
            },
        }
    }
}

impl Ends {
    /// At the store, release any lease as a departed client unless a limit needs a good end.
    /// For token limits report worker counts. On a token-limited pair, including encode,
    /// end prefill with zero output first. Decode carries the counts for the true-up.
    /// Load limits ignore token counts. Report dispatch first so completion returns its charge.
    async fn over(&mut self, gateway: GatewayId, pick: &Answered, road: Road) {
        match self {
            Self::Door(store, hand) => {
                if let Some(lease) = pick.lease {
                    let hand = hand.get_or_insert_with(|| Hand::new(gateway));
                    let ended = if road.limited() {
                        let (side, served) = match pick.decode {
                            Some(decode) => {
                                let prefill = counts(LeaseSide::Prefill, pick.served, 0);
                                store.hand(hand, LeaseId(lease), Said::Completed(prefill));
                                (LeaseSide::Decode, decode)
                            }
                            None => {
                                assert!(!road.pair(), "a pair's pick names its decode");
                                (LeaseSide::Single, pick.served)
                            }
                        };
                        Said::Completed(counts(side, served, TOKENS_OUT))
                    } else if road.sent().is_some() {
                        let mut sent = Dispatch::default();
                        sent.side = LeaseSide::Single;
                        store.hand(hand, LeaseId(lease), Said::Dispatched(sent, Instant::now()));
                        let ended = tracking::Outcome::reported(200, TransportClass::Ok);
                        Said::Completed(ended.with_served(LeaseSide::Single, WorkerId(pick.served)))
                    } else {
                        Said::Released(None, ReleaseReason::ClientGone)
                    };
                    store.hand(hand, LeaseId(lease), ended);
                }
            }
            Self::Session { reports, held } => {
                held.push(Over {
                    lease: pick.lease.unwrap_or(0),
                    served: pick.served,
                });
                if held.len() >= REPORTS {
                    let together = mem::replace(held, Vec::with_capacity(REPORTS));
                    reports
                        .send(together)
                        .await
                        .expect("the session takes a stream's reports");
                }
            }
        }
    }

    /// A decode call requires a recorded prefill dispatch. Return false for session reports
    /// because their frames can arrive after the call on the decide stream.
    fn prefill_sent(&mut self, gateway: GatewayId, lease: u64) -> bool {
        let Self::Door(store, hand) = self else {
            return false;
        };
        let hand = hand.get_or_insert_with(|| Hand::new(gateway));
        let mut sent = Dispatch::default();
        sent.side = LeaseSide::Prefill;
        store.hand(hand, LeaseId(lease), Said::Dispatched(sent, Instant::now()));
        true
    }

    async fn rest(&mut self) {
        if let Self::Session { reports, held } = self {
            if !held.is_empty() {
                reports
                    .send(mem::take(held))
                    .await
                    .expect("the session takes a stream's last reports");
            }
        }
    }
}

fn counts(side: LeaseSide, served: u64, tokens_out: u32) -> tracking::Outcome {
    let mut ended =
        tracking::Outcome::reported(200, TransportClass::Ok).with_served(side, WorkerId(served));
    ended.tokens_in = TOKENS_IN;
    ended.tokens_out = tokens_out;
    ended
}

/// A non-pick decision would measure another path. Ties require bitwise equal scores.
fn answered(decision: &Decision) -> Answered {
    let first = match &decision.outcome {
        Some(Outcome::Pick(pick)) => pick.targets.first(),
        _ => None,
    };
    assert!(first.is_some(), "a pick over the fleet: {decision:?}");
    let top = decision.trace.as_ref().map_or(&[][..], |trace| &trace.top);
    let place = match top {
        [first, second, third, ..] => {
            let alike = |one: f32, other: f32| usize::from(one.to_bits() == other.to_bits());
            2 * alike(first.score, second.score) + alike(second.score, third.score)
        }
        _ => 0,
    };
    Answered {
        place,
        short: top.len() < 3,
        lease: decision.leases.first().map(|lease| lease.id),
        served: first.map_or(0, |target| target.id),
        decode: first
            .and_then(|target| target.pair.as_ref())
            .map(|pair| pair.decode_id),
    }
}

/// Without the item's encoder the row would measure a plain pair.
fn item_placed(answer: &DecideAnswer, road: Road) {
    if road.encodes() {
        let encoders = answer
            .encode
            .as_ref()
            .map_or(0, |placed| placed.encoders.len());
        assert_eq!(
            encoders, 1,
            "an encode request's pick names its item's encoder"
        );
    }
}

fn slot(id: u64) -> usize {
    usize::try_from(id % RING).expect("a slot of the ring")
}

/// Within the prompt set, blocks have distinct hashes. Repeating a prompt reuses all of them.
fn blocks(prompt: u64) -> Vec<u64> {
    (0..BLOCKS)
        .map(|block| ((prompt << 32) | block).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .collect()
}

/// Each encode request has its own item key.
fn item(id: u64) -> EncodeItems {
    let mut key = Identity::default();
    key.form = Some(identity::Form::Hash((id << 8) | 1));
    let mut items = EncodeItems::default();
    items.keys = vec![key];
    items
}

/// For a decode call, reuse the original request under its first answer's lease.
/// Append one byte to the eight-byte ID so `ask` can distinguish the two answers.
fn request(id: u64, models: &[String], road: Road, call: Option<u64>) -> DecideRequest {
    let name = models
        .get(slot(id) % models.len().max(1))
        .expect("a model of the row");
    let phase = if road.encodes() {
        WirePhase::Encode
    } else if road.pair() {
        WirePhase::Prefill
    } else {
        WirePhase::default()
    };
    let key = id.to_be_bytes();
    let (block_hashes, prompt_tokens) = if road.hashed() {
        let tokens = u32::try_from(BLOCKS * BLOCK_TOKENS).expect("a prompt's tokens");
        (blocks(id % PROMPTS), tokens)
    } else {
        (Vec::new(), 0)
    };
    // Text windows assume four bytes per token.
    let (hash_kind, block_size) = match road {
        Road::HashedText => {
            let window = u32::try_from(4 * BLOCK_TOKENS).expect("a window's bytes");
            (HashKind::Text.into(), window)
        }
        _ => Default::default(),
    };
    let mut decide_request = DecideRequest::default();
    decide_request.request_id = match call {
        None => key.to_vec(),
        Some(_) => [key.as_slice(), [1].as_slice()].concat(),
    };
    decide_request.facts = Some({
        let mut wire_facts = WireFacts::default();
        wire_facts.model.clone_from(name);
        wire_facts.seed = id;
        wire_facts.budget_micros = BUDGET_MICROS;
        wire_facts.phase = phase.into();
        wire_facts.block_hashes = block_hashes;
        wire_facts.prompt_tokens = prompt_tokens;
        wire_facts.hash_kind = hash_kind;
        wire_facts.block_size = block_size;
        if road.sent().is_some() {
            wire_facts.priority = HELD_BAND;
        }
        wire_facts
    });
    decide_request.constraints = None;
    decide_request.again = false;
    decide_request.decode_later = road.later();
    decide_request.decode_of = call;
    decide_request.holds_requests = road.sent().is_some();
    decide_request.body_tokens = if road.limited() { BODY } else { 0 };
    decide_request.encode = road.encodes().then(|| item(id));
    decide_request
}

fn id_of(key: &[u8]) -> u64 {
    let number = key.first_chunk().expect("the request's eight bytes");
    u64::from_be_bytes(*number)
}

async fn hand(
    requests: &mpsc::Sender<DecideRequest>,
    sent_at: &mut [(u64, Instant)],
    next: &mut u64,
    models: &[String],
    road: Road,
) {
    let id = *next;
    *next += 1;
    let frame = request(id, models, road, None);
    if let Some(at) = sent_at.get_mut(slot(id)) {
        *at = (id, Instant::now());
    }
    requests
        .send(frame)
        .await
        .expect("the stream takes the request");
}

/// Closed-loop latency runs from handoff to answer receipt. In `Call`, a first pick
/// requires a lease. Count the decode answer as the decision. A refused decode call
/// counts as Busy and leaves the pair's lease in place, invalidating the count.
pub(super) async fn ask(addr: SocketAddr, shape: Shape, ends: &mut Ends) -> Tally {
    let gateway = gateway();
    let models: Vec<String> = (0..shape.models).map(model).collect();
    let mut client = connect(addr).await;
    let (requests, sent) = mpsc::channel(256);
    let mut answers = client
        .decide(stated(ReceiverStream::new(sent)))
        .await
        .expect("a present gateway's stream opens")
        .into_inner();
    let mut sent_at = vec![(u64::MAX, Instant::now()); slot(RING - 1) + 1];
    let mut next = 0;
    let mut tally = Tally {
        nanos: Vec::with_capacity(usize::try_from(shape.measured).expect("a count that fits")),
        answered: 0,
        busy: 0,
        opened: Instant::now(),
        closed: Instant::now(),
        calls: 0,
        late: 0,
        local: 0,
        overtaken: 0,
        ties: [0; 4],
        short: 0,
        leases: 0,
    };
    if shape.counted && shape.warm == 0 {
        counting();
    }
    for _ in 0..shape.in_flight {
        hand(&requests, &mut sent_at, &mut next, &models, shape.road).await;
    }
    let mut done = 0;
    loop {
        let answer = answers
            .message()
            .await
            .expect("an answer, not a status")
            .expect("an answer, not the stream's end");
        let received = Instant::now();
        let pick = match &answer.answer {
            Some(Answer::Decision(decision)) => Some(answered(decision)),
            Some(Answer::Busy(_)) => {
                tally.busy += 1;
                None
            }
            _ => continue,
        };
        // Without a first pick there is no decode call.
        let first = shape.road == Road::Call && answer.request_id.len() == 8;
        if let (true, Some(pick)) = (first, &pick) {
            let lease = pick.lease.expect("a pair's pick carries its lease");
            let at_door = ends.prefill_sent(gateway, lease);
            assert!(at_door, "a row of decode calls reports at the store's door");
            let call = request(id_of(&answer.request_id), &models, shape.road, Some(lease));
            requests
                .send(call)
                .await
                .expect("the stream takes the decode call");
            continue;
        }
        if let Some(pick) = &pick {
            item_placed(&answer, shape.road);
            ends.over(gateway, pick, shape.road).await;
        }
        if done == shape.warm {
            tally.opened = received;
        }
        if done >= shape.warm {
            tally.answered += 1;
            tally.count(pick.as_ref());
        }
        // Sorting latencies would add a nonlinear cost to the difference between runs.
        if done >= shape.warm && !shape.counted {
            let id = id_of(&answer.request_id);
            match sent_at.get(slot(id)) {
                Some((held, at)) if *held == id => {
                    let took = received.saturating_duration_since(*at);
                    tally.nanos.push(
                        u64::try_from(took.as_nanos()).expect("a round trip under centuries"),
                    );
                }
                _ => tally.overtaken += 1,
            }
        }
        done += 1;
        // Count whole exchanges, from before the first measured handoff through the final
        // answer. Send no request after that answer.
        if done == shape.warm + shape.measured {
            break;
        }
        if shape.counted && done == shape.warm {
            counting();
        }
        hand(&requests, &mut sent_at, &mut next, &models, shape.road).await;
    }
    if shape.counted {
        COUNTING.store(false, Ordering::Relaxed);
        tally.calls = CALLS.load(Ordering::Relaxed);
    }
    tally.closed = Instant::now();
    ends.rest().await;
    tally
}

/// Offer requests at the stream's rate regardless of answers. Time from the scheduled
/// instant (start plus request number divided by rate) to receipt so client lag counts.
/// Without credit, model an immediate local decision as in the gateway. Skip the send
/// and count it as local after warmup. Spin because the gaps are under a millisecond,
/// yielding to let the runtime handle I/O.
pub(super) async fn offer(addr: SocketAddr, shape: Shape, ends: &mut Ends) -> Tally {
    let gateway = gateway();
    let models: Vec<String> = (0..shape.models).map(model).collect();
    let mut client = connect(addr).await;
    let (requests, sent) = mpsc::channel(256);
    let mut answers = client
        .decide(stated(ReceiverStream::new(sent)))
        .await
        .expect("a present gateway's stream opens")
        .into_inner();
    let total = shape.warm + shape.measured;
    let gap = Duration::from_nanos(1_000_000_000 / shape.offered.max(1));
    let mut tally = Tally {
        nanos: Vec::with_capacity(usize::try_from(shape.measured).expect("a count that fits")),
        answered: 0,
        busy: 0,
        opened: Instant::now(),
        closed: Instant::now(),
        calls: 0,
        late: 0,
        local: 0,
        overtaken: 0,
        ties: [0; 4],
        short: 0,
        leases: 0,
    };
    let start = Instant::now();
    let due = |id: u64| start + gap.saturating_mul(u32::try_from(id).unwrap_or(u32::MAX));
    let (mut next, mut done, mut credit) = (0, 0, WINDOW);
    while done < total {
        let now = Instant::now();
        while next < total && due(next) <= now {
            if credit == 0 {
                if next >= shape.warm {
                    tally.local += 1;
                }
                done += 1;
            } else {
                if next >= shape.warm && now.saturating_duration_since(due(next)) > LATE {
                    tally.late += 1;
                }
                requests
                    .try_send(request(next, &models, shape.road, None))
                    .expect("a window of requests fits the stream's channel");
                credit -= 1;
            }
            next += 1;
        }
        if done >= total {
            break;
        }
        let answer = tokio::select! {
            biased;
            answer = answers.message() => answer,
            () = tokio::task::yield_now() => continue,
        };
        let answer = answer
            .expect("an answer, not a status")
            .expect("an answer, not the stream's end");
        let received = Instant::now();
        let pick = match &answer.answer {
            Some(Answer::Decision(decision)) => Some(answered(decision)),
            Some(Answer::Busy(_)) => {
                tally.busy += 1;
                None
            }
            Some(Answer::Credit(grant)) => {
                credit += u64::from(grant.window);
                continue;
            }
            _ => continue,
        };
        if let Some(pick) = &pick {
            item_placed(&answer, shape.road);
            ends.over(gateway, pick, shape.road).await;
        }
        let id: [u8; 8] = answer
            .request_id
            .as_slice()
            .try_into()
            .expect("the request's eight bytes");
        let id = u64::from_be_bytes(id);
        if id >= shape.warm {
            if tally.answered == 0 {
                tally.opened = received;
            }
            tally.answered += 1;
            tally.count(pick.as_ref());
            let took = received.saturating_duration_since(due(id));
            tally
                .nanos
                .push(u64::try_from(took.as_nanos()).expect("a round trip under centuries"));
        }
        done += 1;
    }
    tally.closed = Instant::now();
    ends.rest().await;
    tally
}

/// Frames sent and session thread usage.
type Told = (u64, Option<Spent>);

/// Returns after Welcome. Drop all report senders before joining. The session thread
/// then closes its send side and drains replies. A status instead of a clean end
/// means the final frames weren't applied.
pub(super) fn session(
    addr: SocketAddr,
    core: Option<usize>,
) -> (mpsc::Sender<Vec<Over>>, thread::JoinHandle<Told>) {
    let (ready, opened) = std_mpsc::channel();
    let thread = thread::Builder::new()
        .name(SESSION.to_owned())
        .spawn(move || {
            if let Some(core) = core {
                assert!(kernel::pin(0, core), "the session sits on core {core}");
            }
            let sent = current_thread().block_on(async move {
                let (frames, mut answers) = hello(addr).await;
                let (reports, mut over) = mpsc::channel::<Vec<Over>>(64);
                ready.send(reports).expect("the row waits for the session");
                let mut seq = 0;
                while let Some(together) = over.recv().await {
                    for Over { lease, served } in together {
                        let mut dispatched = Dispatched::default();
                        dispatched.lease_id = lease;
                        dispatched.target_index = 0;
                        dispatched.side = Side::Single.into();
                        dispatched.since_decision_micros = 0;
                        let mut completed = Completed::default();
                        completed.lease_id = lease;
                        completed.side = Side::Single.into();
                        completed.served = served;
                        completed.status = 200;
                        completed.class = Class::Ok.into();
                        for frame in [Frame::Dispatched(dispatched), Frame::Completed(completed)] {
                            seq += 1;
                            let taken = frames
                                .send({
                                    let mut gateway_frame = GatewayFrame::default();
                                    gateway_frame.seq = seq;
                                    gateway_frame.term_floor = 0;
                                    gateway_frame.frame = Some(frame);
                                    gateway_frame
                                })
                                .await;
                            // Look for the controller's status if it closed the session.
                            let ended = if taken.is_err() {
                                answers.message().await.err()
                            } else {
                                None
                            };
                            assert!(taken.is_ok(), "the controller ended the session: {ended:?}");
                        }
                    }
                }
                drop(frames);
                while answers
                    .message()
                    .await
                    .expect("the controller ended the session")
                    .is_some()
                {}
                seq
            });
            (sent, Spent::of("thread-self"))
        })
        .expect("the session's thread");
    (opened.recv().expect("the session opens"), thread)
}

pub(super) fn current_thread() -> runtime::Runtime {
    runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a client's runtime")
}
