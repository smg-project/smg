//! The gateway's side of a row: the streams' clients, closed loop and
//! open, and the session that tells each answered request to its end. A
//! child of the bench's root: it reads the root's private `Shape` and
//! `model`.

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

/// The slots a stream keeps its requests' send instants in, each beside
/// its request's id: above every row's count in flight. An answer whose
/// slot a later request took is counted, not timed.
const RING: u64 = 1_024;
/// The budget every request brings.
const BUDGET_MICROS: u32 = 5_000_000;
/// The prompts a row of hashed prompts asks in turn, and the blocks each
/// carries: the depth a decision reads by default. A block is the
/// document's, sixteen tokens.
const PROMPTS: u64 = 64;
const BLOCKS: u64 = 256;
const BLOCK_TOKENS: u64 = 16;
/// The tokens a request of a row under a limit states of its body, then
/// the counts its good end states: what its worker read, and what it gave.
/// The worker read what the body stated, so a true-up by the two counts
/// takes the answer's tokens in the limit's counter: each end moves that
/// counter, as the end of any request with an answer does.
const BODY: u32 = 64;
const TOKENS_IN: u32 = 64;
const TOKENS_OUT: u32 = 16;
/// The band a request of a row under a load limit states: one that the
/// row's admission holds.
const HELD_BAND: i32 = -100;
/// A stream's window of credit, as the `Welcome` states it.
const WINDOW: u64 = 128;
/// An offered request handed over this long after it was due is counted
/// late: the client's own lag.
const LATE: Duration = Duration::from_micros(100);

/// The reports a stream hands the session together: a hand-over wakes the
/// session's thread, and one a request would time the wake.
pub(super) const REPORTS: usize = 16;

/// A call that states the bench's gateway on the listener that takes
/// identities as told.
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

/// The gateway's session: its `Hello` is welcomed, and the stream stands
/// for as long as the returned ends are held.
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

/// What one stream measured.
pub(super) struct Tally {
    /// Each measured decision's round trip, in nanoseconds; none of a
    /// counted run's.
    pub(super) nanos: Vec<u64>,
    /// The measured answers, whether their round trips were kept.
    pub(super) answered: u64,
    pub(super) busy: u64,
    /// The first measured answer's receipt, and the last one's.
    pub(super) opened: Instant,
    pub(super) closed: Instant,
    /// The allocator's calls over the measured decisions, where it counted.
    pub(super) calls: u64,
    /// The measured requests an open loop handed over late.
    pub(super) late: u64,
    /// The measured requests an open loop decided itself: due with no
    /// credit.
    pub(super) local: u64,
    /// The measured answers a closed loop could not time: a later request
    /// took their slot of the ring.
    pub(super) overtaken: u64,
    /// The measured decisions by how their three best rows scored: each
    /// alone, the best alone and the next two alike, the best two alike,
    /// all three alike.
    pub(super) ties: [u64; 4],
    /// The measured picks whose trace held fewer than three rows.
    pub(super) short: u64,
    /// The measured picks whose answer carried a lease.
    pub(super) leases: u64,
}

impl Tally {
    /// Counts a measured pick: under its place of [`Self::ties`], and its
    /// lease where its answer carried one.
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

/// The bench's gateway as the store keys its leases: by the fingerprint of
/// the subject its calls state.
fn gateway() -> GatewayId {
    GatewayId(smg_grand_central::engine::fingerprint(GATEWAY.as_bytes()))
}

/// What a stream reads of a pick's answer.
struct Answered {
    /// Its place in the stream's tally of ties ([`Tally::ties`]).
    place: usize,
    /// Its trace held fewer than the three rows a place reads.
    short: bool,
    /// The lease the answer carried.
    lease: Option<u64>,
    /// The pick's first target: the member a gateway dispatches to.
    served: u64,
    /// The decode that target names beside itself, where the pick is a
    /// pair's.
    decode: Option<u64>,
}

/// A request that is over, as its stream tells the gateway's session: the
/// lease its answer carried, zero where it carried none (a lease the store
/// does not hold is no error to a session), and the member that served it.
#[derive(Clone, Copy)]
pub(super) struct Over {
    lease: u64,
    served: u64,
}

/// How a stream reports an answered request as over.
pub(super) enum Ends {
    /// Through the stream's own hand at the leases' file, in process: the
    /// hand is made at the stream's first report.
    Door(Arc<MemoryStore>, Option<Hand>),
    /// As a gateway does: a `Dispatched` and a `Completed` on its session,
    /// whose thread takes the stream's reports [`REPORTS`] at a time.
    Session {
        reports: mpsc::Sender<Vec<Over>>,
        held: Vec<Over>,
    },
}

impl Clone for Ends {
    /// A stream's own end: a door's hand is not shared.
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
    /// Reports a picked request as over: its lease, where its answer
    /// carried one, ends at the store's door, or the gateway's session is
    /// told. A row holds as many leases as it has decisions in flight and
    /// frames on their way.
    ///
    /// At the door a lease ends by a release, as a client that went away
    /// ends one. On a `road` under a limit of tokens it ends by a good end
    /// with its worker's counts ([`counts`]), the word a limit reads. A
    /// pair's lease ends a side at a time there, an encode request's too:
    /// its prefill's good end, which gives no token, then its decode's with
    /// the request's counts. On a `road` under a load limit the pick is
    /// told dispatched first, as a gateway tells one, and then ends by a
    /// good end that states no count: a load limit reads none, and the end
    /// of its send gives back what the dispatch counted.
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

    /// Tells a pair's prefill dispatched under `lease` at the store's door,
    /// which is what the pair's decode call waits for. `false` for a row
    /// that reports on its session: the session's frames and the stream's
    /// requests keep no order between them, so such a row asks no call.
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

    /// Hands the session the reports the stream still holds, as it ends.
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

/// The good end of `side` of a request under a limit of tokens, as a
/// session's `Completed` frame states one: served by the member the pick
/// named for that side, with the tokens that worker read and the tokens it
/// gave, `tokens_out`. A pair's prefill gives none.
fn counts(side: LeaseSide, served: u64, tokens_out: u32) -> tracking::Outcome {
    let mut ended =
        tracking::Outcome::reported(200, TransportClass::Ok).with_served(side, WorkerId(served));
    ended.tokens_in = TOKENS_IN;
    ended.tokens_out = tokens_out;
    ended
}

/// Every decision of a row is a pick over its fleet. Another outcome means
/// the setup drifted, and the row would print another path's numbers.
/// Reads the decision's place in a stream's tally of ties, by its trace's
/// three best rows (two score alike where their scores are one value, bit
/// for bit), the lease its answer carried, its first target and the decode
/// that a pair's first target names.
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

/// A pick of an encode plan's row places the request's one item: beside the
/// pick, the answer names that item's encoder. An answer that names none is
/// a plain pair's, and the row would print that path's numbers.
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

/// The block hashes of one of a hashed row's prompts: a value of its own
/// for each block of each prompt, so two prompts share no block and a
/// prompt asked again shares every one.
fn blocks(prompt: u64) -> Vec<u64> {
    (0..BLOCKS)
        .map(|block| ((prompt << 32) | block).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .collect()
}

/// The one item a request of an encode plan's row carries: a key of the
/// request's own, as a hash.
fn item(id: u64) -> EncodeItems {
    let mut key = Identity::default();
    key.form = Some(identity::Form::Hash((id << 8) | 1));
    let mut items = EncodeItems::default();
    items.keys = vec![key];
    items
}

/// Request `id` of a row, for one of its models, as the row's road asks
/// it: a pair's enters at its prefill, and says so where its decode is sent
/// later. An encode plan's enters at the encode phase with its one item
/// ([`item`]). A hashed row's request carries one of its prompts, in turn,
/// as blocks of tokens, or as windows of text on that row's road. A request
/// under a limit of tokens states the size of its body ([`BODY`]), which
/// the limit charges it. A request under a load limit states a band that
/// its admission holds ([`HELD_BAND`]), from a host that holds requests.
///
/// With `call`, the lease the request's first answer carried, the frame is
/// the request's decode call: the request's own frame under that lease. Its
/// id is the request's and one byte more, so the stream reads from the id
/// an answer carries back whether the answer is a call's.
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
    // A row of text states its kind and its window: a block's tokens at
    // four bytes a token.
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

/// The number of the request an answer's id names: the eight bytes its
/// request stated, with a decode call's one byte behind them or without.
fn id_of(key: &[u8]) -> u64 {
    let number = key.first_chunk().expect("the request's eight bytes");
    u64::from_be_bytes(*number)
}

/// Hands the stream its next request and keeps the instant.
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

/// One stream of the shape: `in_flight` requests kept in flight until the
/// warm and the measured decisions are answered.
///
/// On the road of a decode call a pair's first pick is not a decision of
/// the row yet. The stream tells the pair's prefill dispatched and asks the
/// decode under the lease that pick carried. The call's answer is the row's
/// decision, and a pick's lease ends as any pick's. A call the controller
/// refuses counts as the row's `Busy` answer, and its pair's lease is left
/// as it stands: such a row is no count, and its line says so.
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
        // A pair's first pick on the road of a decode call, by its id of
        // eight bytes: the row's decision is the answer to its call. An
        // answer that brought no pick has no call to ask.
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
        // A counted run keeps no round trip: a sort of them would stay in
        // the difference of two runs.
        if done >= shape.warm && !shape.counted {
            let id = id_of(&answer.request_id);
            match sent_at.get(slot(id)) {
                Some((held, at)) if *held == id => {
                    let took = received.saturating_duration_since(*at);
                    tally.nanos.push(
                        u64::try_from(took.as_nanos()).expect("a round trip under centuries"),
                    );
                }
                // A later request took the slot while this one waited:
                // its instant is not this request's.
                _ => tally.overtaken += 1,
            }
        }
        done += 1;
        // No request follows the last measured answer, and a counted run
        // opens its window before the first measured request is handed
        // over: the window holds whole exchanges.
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

/// One stream of the shape under an open loop, as the design's gateway
/// runs one: `shape.offered` requests a second, whatever the answers do.
/// Request `i` is due at the start plus `i` over the rate. Due while the
/// stream has credit, it is handed over, and its round trip is read from
/// the due instant; due with no credit, it is the gateway's own decision
/// at once, counted and never sent. The client spins between instants,
/// since a timer's millisecond is coarser than the gaps, and yields to its
/// runtime each turn so the connection is read and written.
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

/// What the session's thread returns: the frames it sent and what it
/// spent.
type Told = (u64, Option<Spent>);

/// The gateway's session on a thread of its own: its `Hello` is welcomed,
/// then each request a stream reports as over is told as a gateway tells
/// one served to its end, a `Dispatched` and a `Completed`. Once every
/// reporting end is dropped the thread ends its side of the stream and
/// reads the controller's to its end: every frame was applied by then.
/// Returns the frames it sent and what its thread spent.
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
                            // A session the controller ended takes no
                            // frame, and its status says why.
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
                // The session ends as its frames do; a status in place
                // of that end says the last frames were not applied.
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
