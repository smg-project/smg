//! The decide wire: a `DecideRequest` read as the engine's request, and the engine's decision as
//! the wire's answer. A bound a spec generation sets never refuses a frame, since the gateway may
//! be a generation behind.

use std::{
    mem,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use super::gateways::SpecAnswer;
pub(crate) use crate::service::protocol::frame_ranges::{
    asked_decode, asked_ticket, ranges, stated_demands, stated_items, Refusal, MAX_FRAME,
    MAX_REQUEST_ID,
};
use crate::{
    document::{
        operator::{Document, NeedsRow, Status},
        spec::AppliedSpec,
    },
    engine::{
        decision::{Decision, LimitAmount, ShedReason, Target},
        demands::Demands,
        framework::{EncodeItems, EncodePlaced},
        view::{
            Constraints, HashKind, Header, Identity, MediaCounts, ModelFingerprint, Phase,
            RequestFacts, Session, WireModes, WorkerId, TEXT_BYTES_PER_TOKEN,
        },
        PeerSource, RefusalBlock,
    },
    service::{
        proto::{self, busy::Reason, decide_answer::Answer, decision::Outcome, identity::Form},
        protocol::frame_ranges::{
            asked_mirror, canary_ring_positions, named_profile, tried_engines,
        },
    },
    store::{DecodeIssue, Hand, MemoryStore},
    tracking::lease::{Lease, LeaseId, ReleaseReason, Said, Side},
};

pub(crate) const ENTRY_MARKER_IDS: usize = crate::worker_host::SentTrees::PAGE;

fn halves(hash: u64) -> [u32; crate::worker_host::SentTrees::PAGE] {
    let [a, b, c, d, e, f, g, h] = hash.to_le_bytes();
    [
        u32::from_le_bytes([a, b, c, d]),
        u32::from_le_bytes([e, f, g, h]),
    ]
}

const TEXT: u8 = 1;

const AGAIN: u8 = 1 << 1;

const DECODE_LATER: u8 = 1 << 2;

const DECODE_OF: u8 = 1 << 3;

const ITEMS: u8 = 1 << 4;

const PROFILE: u8 = 1 << 5;

const TICKET: u8 = 1 << 6;

const MIRROR: u8 = 1 << 7;

/// Made on the heap where its frame is checked; the decider frees it where it answers, or the
/// stream where it refuses the frame.
#[derive(Debug)]
pub(crate) struct Checked {
    id: Vec<u8>,
    facts: proto::RequestFacts,
    constraints: proto::Constraints,
    phase: Phase,
    hash_kind: HashKind,
    /// `0` for a frame that carries the key plain or carries none.
    session_key: u64,
    rare: u8,
    no_ticket: bool,
    named: Option<u32>,
    demands: Demands,
    body_tokens: u32,
    decode_of: u64,
    ticket: u64,
    items: Option<Box<Items>>,
    named_profile: Box<[u8]>,
    canary_ring_positions: Box<[u64]>,
    tried_engines: Box<[u64]>,
}

#[derive(Debug)]
struct Items {
    stated: proto::EncodeItems,
    placed: proto::EncodePlaced,
}

impl Checked {
    /// Its size is not asked here: the transport held the frame to [`MAX_FRAME`] as received.
    pub(crate) fn new(mut request: proto::DecideRequest) -> Result<Box<Self>, Refusal> {
        if !(1..=MAX_REQUEST_ID).contains(&request.request_id.len()) {
            return Err(Refusal::OutOfRange("request_id"));
        }
        let facts = request.facts.get_or_insert_default();
        let text = !mem::take(&mut facts.prompt_text).is_empty();
        let (phase, hash_kind, session_key) = ranges(facts)?;
        let decode_of = asked_decode(request.decode_of)?;
        let phase = if decode_of == 0 { phase } else { Phase::Decode };
        let later = request.decode_later && decode_of == 0;
        let ticket = asked_ticket(request.ticket, decode_of)?;
        let holds = request.holds_requests;
        stated_items(request.encode.as_ref(), phase, decode_of)?;
        let items = request.encode.map(|stated| {
            let placed = proto::EncodePlaced {
                encoders: Vec::with_capacity(stated.keys.len()),
                one: false,
                overload_lifted: false,
            };
            Box::new(Items { stated, placed })
        });
        let demands = match &request.demands {
            None => Demands::default(),
            Some(stated) => stated_demands(stated)?,
        };
        let phase = if items.is_some() {
            Phase::Prefill
        } else {
            phase
        };
        named_profile(&request.named_profile)?;
        let named_profile = request.named_profile.into_boxed_slice();
        canary_ring_positions(&request.canary_ring_positions)?;
        let canary_ring_positions = request.canary_ring_positions.into_boxed_slice();
        if request.mirror {
            asked_mirror(phase, decode_of, ticket, later, &named_profile)?;
        }
        tried_engines(
            &request.tried_engines,
            phase,
            demands.native_realtime,
            later,
        )?;
        let tried_engines = request.tried_engines.into_boxed_slice();
        let rare = (u8::from(text) * TEXT)
            | (u8::from(request.again) * AGAIN)
            | (u8::from(later) * DECODE_LATER)
            | (u8::from(decode_of != 0) * DECODE_OF)
            | (u8::from(items.is_some()) * ITEMS)
            | (u8::from(!named_profile.is_empty()) * PROFILE)
            | (u8::from(ticket != 0 && holds) * TICKET)
            | (u8::from(request.mirror) * MIRROR);
        Ok(Box::new(Self {
            id: request.request_id,
            facts: request.facts.unwrap_or_default(),
            constraints: request.constraints.unwrap_or_default(),
            phase,
            hash_kind,
            session_key,
            rare,
            no_ticket: !holds,
            named: request.named_worker,
            demands,
            body_tokens: request.body_tokens,
            decode_of,
            ticket,
            items,
            named_profile,
            canary_ring_positions,
            tried_engines,
        }))
    }

    pub(crate) const fn say_no_ticket(&mut self) {
        self.rare &= !TICKET;
        self.no_ticket = true;
    }

    pub(crate) fn model(&self) -> &str {
        &self.facts.model
    }

    pub(crate) const fn phase(&self) -> Phase {
        self.phase
    }

    pub(crate) const fn seed(&self) -> u64 {
        self.facts.seed
    }

    pub(crate) fn budget(&self) -> Duration {
        Duration::from_micros(u64::from(self.facts.budget_micros))
    }

    pub(crate) const fn says_more(&self) -> bool {
        self.rare != 0
    }

    pub(crate) const fn has_text(&self) -> bool {
        self.rare & TEXT != 0
    }

    pub(crate) const fn again(&self) -> bool {
        self.rare & AGAIN != 0
    }

    pub(crate) const fn decode_later(&self) -> bool {
        self.rare & DECODE_LATER != 0
    }

    pub(crate) fn decode_of(&self) -> Option<LeaseId> {
        (self.rare & DECODE_OF != 0).then_some(LeaseId(self.decode_of))
    }

    pub(crate) fn ticket(&self) -> Option<u64> {
        (self.rare & TICKET != 0).then_some(self.ticket)
    }

    pub(crate) const fn takes_tickets(&self) -> bool {
        !self.no_ticket
    }

    pub(crate) const fn carries_items(&self) -> bool {
        self.rare & ITEMS != 0
    }

    pub(crate) const fn is_mirror(&self) -> bool {
        self.rare & MIRROR != 0
    }

    /// The widest number is a text that was no number: it reaches no worker of any list.
    pub(crate) const fn named_worker(&self) -> Option<u32> {
        self.named
    }

    pub(crate) const fn names_profile(&self) -> bool {
        self.rare & PROFILE != 0
    }

    pub(crate) fn named_profile(&self) -> &[u8] {
        &self.named_profile
    }

    pub(crate) const fn demands(&self) -> Demands {
        self.demands
    }

    pub(crate) const fn body_tokens(&self) -> u32 {
        self.body_tokens
    }

    pub(crate) fn item_keys(&self, room: Vec<Identity<'static>>) -> Vec<Identity<'_>> {
        let mut keys = spent_keys(room);
        if let Some(items) = self.items.as_deref() {
            let stated = items.stated.keys.iter();
            keys.extend(stated.map(|key| identity(Some(key))));
        }
        keys
    }

    pub(crate) fn items<'a>(&'a self, keys: &'a [Identity<'a>]) -> EncodeItems<'a> {
        let Some(items) = self.items.as_deref() else {
            return EncodeItems::default();
        };
        let stated = &items.stated;
        EncodeItems {
            keys,
            one: stated.one.as_ref().map(|one| identity(Some(one))),
            references: stated.references,
            decode_images: stated.decode_images,
            ring: None,
        }
    }

    pub(crate) fn into_answer(
        mut self: Box<Self>,
        decision: &Decision,
        placed: &EncodePlaced,
    ) -> (Vec<u8>, Option<ItemsPlaced>) {
        let picked = decision.pick().is_some();
        let encode = self.items.take().filter(|_| picked).map(|mut items| {
            let room = &mut items.placed;
            room.encoders.extend(placed.encoders().iter().map(target));
            room.one = placed.one();
            room.overload_lifted = placed.overload_lifted();
            ItemsPlaced(items)
        });
        (mem::take(&mut self.id), encode)
    }

    pub(crate) fn hashes(&self) -> usize {
        self.facts.block_hashes.len()
    }

    pub(crate) fn peer_hashed(&self) -> Option<(&[u64], u32, u32)> {
        let f = &self.facts;
        (self.hash_kind == HashKind::Token && !f.block_hashes.is_empty()).then_some((
            &f.block_hashes,
            f.block_size,
            f.prompt_tokens,
        ))
    }

    pub(crate) fn hashes_read(&self, spec: &AppliedSpec) -> usize {
        spec.block_hashes_read(self.hash_kind, self.facts.block_size)
    }

    pub(crate) const fn token_block_size(&self) -> u32 {
        match self.hash_kind {
            HashKind::Token => self.facts.block_size,
            HashKind::Text => 0,
        }
    }

    /// Invariants: a token frame's first page is its partition's seed, and a text frame's is that
    /// seed with every bit turned, so text and token entries share no head in one tree.
    #[inline(always)]
    pub(crate) fn entry_ids(&self, depth: usize, block: u32) -> Option<(Vec<u32>, u32)> {
        let stated = self.facts.block_size;
        let size = match self.hash_kind {
            HashKind::Token if stated == 0 => block,
            HashKind::Token => stated,
            HashKind::Text if !stated.is_multiple_of(TEXT_BYTES_PER_TOKEN) => return None,
            HashKind::Text => stated / TEXT_BYTES_PER_TOKEN,
        };
        let hashes = &self.facts.block_hashes;
        let counted = self.facts.prompt_tokens;
        if size == 0 || (hashes.len() < 2 && counted != 0 && counted < size) {
            return None;
        }
        let read = hashes.get(..depth).unwrap_or(hashes);
        if read.is_empty() {
            return None;
        }
        let mut entry = Vec::with_capacity(1 + read.len());
        let seed = self.facts.namespace_seed;
        entry.push(halves(match self.hash_kind {
            HashKind::Token => seed,
            HashKind::Text => !seed,
        }));
        entry.extend(read.iter().map(|hash| halves(*hash)));
        Some((entry.into_flattened(), size))
    }

    pub(crate) fn id(&self) -> &[u8] {
        &self.id
    }

    pub(crate) fn into_id(mut self: Box<Self>) -> Vec<u8> {
        mem::take(&mut self.id)
    }

    pub(crate) fn wires(&self) -> Option<WireModes> {
        let stated = self.constraints.wire_modes;
        (stated != 0)
            .then(|| WireModes::from_bits(u8::try_from(stated & 0b111).unwrap_or_default()))
    }

    /// A present 0 is a decision over no candidates.
    pub(crate) const fn subset(&self) -> Option<u32> {
        self.constraints.subset_hint
    }

    #[inline]
    pub(crate) fn tried_engines(&self) -> &[u64] {
        &self.tried_engines
    }

    #[inline]
    pub(crate) fn media(&self) -> MediaCounts {
        let stated = self.facts.media.as_ref();
        stated
            .map(|media| MediaCounts {
                images: narrowed(media.images),
                audio: narrowed(media.audio),
                video: narrowed(media.video),
                bytes: media.bytes,
            })
            .unwrap_or_default()
    }

    #[inline]
    pub(crate) fn facts<'a>(
        &'a self,
        lists: &'a FrameLists<'_>,
        depth: usize,
        budget_micros: u32,
    ) -> RequestFacts<'a> {
        let facts = &self.facts;
        let media = self.media();
        RequestFacts {
            model: &facts.model,
            namespace_seed: facts.namespace_seed,
            tenant: identity(facts.tenant.as_ref()),
            priority: facts.priority,
            streaming: facts.streaming,
            max_output_tokens: facts.max_output_tokens,
            prompt_tokens: facts.prompt_tokens,
            block_hashes: facts
                .block_hashes
                .get(..depth)
                .unwrap_or(&facts.block_hashes),
            hash_kind: self.hash_kind,
            session_key: match facts.session_key.as_ref().and_then(|key| key.form.as_ref()) {
                Some(Form::Plain(key)) if !key.is_empty() => Identity::plain(key),
                Some(Form::Hash(_)) => Identity::hashed(self.session_key),
                Some(Form::Plain(_)) | None => Identity::NONE,
            },
            phase: self.phase,
            attempt: u8::try_from(facts.attempt).unwrap_or(u8::MAX),
            tried: &lists.lists.tried,
            budget_micros,
            headers: &lists.headers,
            media,
            seed: facts.seed,
            block_size: facts.block_size,
            prompt_chars: 0,
            prompt_bytes: 0,
            now_micros: 0,
            affinity: &[],
            named: None,
            // The wire carries the name: each read of the request's session fingerprints it.
            model_fingerprint: ModelFingerprint::NONE,
            session_counted: false,
            signal_cells: None,
            client_key: facts.client_key,
            ring: None,
            ring_positions: &[],
            decode_ring_positions: None,
            // A host older than the field states nothing: its frame reads false.
            session_key_from_rid: facts.session_key_from_rid,
            held_tokens: 0,
            decode_kv: None,
            estimates: false,
        }
    }

    pub(crate) fn ring_places(&self) -> &[u64] {
        &self.facts.ring_positions
    }

    pub(crate) fn canary_ring_places(&self) -> &[u64] {
        &self.canary_ring_positions
    }

    #[inline]
    pub(crate) fn constraints<'a>(&'a self, lists: &'a FrameLists<'_>) -> Constraints<'a> {
        let constraints = &self.constraints;
        Constraints {
            excluded: &lists.lists.excluded,
            wire_modes: self.wires().unwrap_or_default(),
            overload_lifted: constraints.overload_lifted,
            decode_later: self.decode_later(),
            counted_on_decode: false,
            subset_hint: constraints.subset_hint,
            demands: self.demands,
            stalled: &[],
            held: &[],
            places: None,
            target_worker: None,
            counted: false,
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct Lists {
    tried: Vec<WorkerId>,
    excluded: Vec<WorkerId>,
    headers: Vec<Header<'static>>,
}

impl Lists {
    #[inline]
    pub(crate) fn of<'a>(&'a mut self, frame: &'a Checked) -> FrameLists<'a> {
        let (facts, constraints) = (&frame.facts, &frame.constraints);
        self.tried.clear();
        self.tried.extend(facts.tried.iter().copied().map(WorkerId));
        self.excluded.clear();
        self.excluded
            .extend(constraints.excluded.iter().copied().map(WorkerId));
        let mut headers = emptied(mem::take(&mut self.headers));
        headers.extend(facts.headers.iter().map(|header| Header {
            // Checked: a name is a position below 256.
            name: u8::try_from(header.name).unwrap_or(u8::MAX),
            value: &header.value,
        }));
        FrameLists {
            lists: self,
            headers,
        }
    }
}

#[derive(Debug)]
pub(crate) struct FrameLists<'a> {
    lists: &'a mut Lists,
    headers: Vec<Header<'a>>,
}

impl Drop for FrameLists<'_> {
    fn drop(&mut self) {
        self.lists.headers = emptied(mem::take(&mut self.headers));
    }
}

/// The collect keeps the buffer and names the other frame's lifetime.
fn emptied<'a>(mut spent: Vec<Header<'_>>) -> Vec<Header<'a>> {
    spent.clear();
    spent
        .into_iter()
        .map(|header| Header {
            name: header.name,
            value: "",
        })
        .collect()
}

pub(crate) fn spent_keys<'a>(mut spent: Vec<Identity<'_>>) -> Vec<Identity<'a>> {
    spent.clear();
    let keys = spent.into_iter().map(|key| Identity {
        hash: key.hash,
        plain: None,
    });
    keys.collect()
}

fn identity(wire: Option<&proto::Identity>) -> Identity<'_> {
    match wire.and_then(|identity| identity.form.as_ref()) {
        Some(Form::Hash(hash)) => Identity::hashed(*hash),
        Some(Form::Plain(key)) if !key.is_empty() => Identity::plain(key),
        Some(Form::Plain(_)) | None => Identity::NONE,
    }
}

fn narrowed(count: u32) -> u16 {
    u16::try_from(count).unwrap_or(u16::MAX)
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Beside {
    Alone,
    Decode(Session),
    Issue(DecodeIssue),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Leased {
    pub(crate) lease: Lease,
    pub(crate) beside: Beside,
    pub(crate) left: Duration,
    pub(crate) due: Instant,
}

impl Leased {
    /// The wire tells the span in whole milliseconds, and under one is none.
    pub(crate) const LEAST: Duration = Duration::from_millis(1);

    pub(crate) fn sent_at(self, now: Instant) -> Self {
        Self {
            left: self.due.saturating_duration_since(now),
            ..self
        }
    }

    pub(crate) fn given_up(&self, store: &MemoryStore, hand: &Hand, reason: ReleaseReason) {
        match self.beside {
            Beside::Issue(issue) => {
                store.hand_taken_back(hand, self.lease.id, issue, reason);
            }
            Beside::Alone | Beside::Decode(_) => {
                store.hand(hand, self.lease.id, Said::Released(None, reason));
            }
        }
    }

    pub(crate) fn spent(&self) -> bool {
        self.left < Self::LEAST
    }

    /// A decode call's lease was not minted for this answer: it is its pair's, minted for that
    /// pair's first answer.
    pub(crate) const fn minted(&self) -> bool {
        !matches!(self.beside, Beside::Issue(_))
    }
}

#[derive(Debug)]
pub(crate) struct ItemsPlaced(Box<Items>);

#[derive(Debug)]
pub(crate) enum Decided {
    Decision {
        id: Vec<u8>,
        term: u64,
        decision: Decision,
        lease: Option<Leased>,
        encode: Option<ItemsPlaced>,
        peer_source: Option<Box<PeerSource>>,
        /// The ticket the decision minted, given up where the answer does not leave.
        minted: Option<u64>,
        would_refuse: Option<LimitAmount>,
        refusal: Option<RefusalBlock>,
    },
    Frame(proto::DecideAnswer),
}

pub(crate) fn minted(decision: &Decision, stated: Option<u64>) -> Option<u64> {
    match decision {
        Decision::Queue(queue) if stated != Some(queue.ticket) => Some(queue.ticket),
        _ => None,
    }
}

pub(crate) fn decided(
    id: Vec<u8>,
    term: u64,
    decision: &Decision,
    lease: Option<&Leased>,
    encode: Option<ItemsPlaced>,
    would_refuse: Option<LimitAmount>,
    (refusal, peer_source): (Option<&RefusalBlock>, Option<Box<PeerSource>>),
) -> proto::DecideAnswer {
    let mut decision = self::decision(decision);
    if would_refuse.is_some() {
        decision.would_refuse = limit_amount(would_refuse).into();
    }
    decision.refusal = refusal.map(|b| Box::new(refusal_block(b)));
    decision.peer_source = peer_source.map(|s| {
        Box::new(proto::PeerSource {
            endpoint: s.endpoint.to_string(),
            tokens: s.tokens,
        })
    });
    if let Some(leased) = lease {
        let decode = match leased.beside {
            Beside::Decode(session) => Some(session),
            Beside::Alone | Beside::Issue(_) => None,
        };
        let mut leases = Vec::with_capacity(1 + usize::from(decode.is_some()));
        leases.push(self::lease(&leased.lease, leased.left));
        if let Some(session) = decode {
            let decode = Lease {
                side: Side::Decode,
                session,
                ..leased.lease
            };
            leases.push(self::lease(&decode, leased.left));
        }
        decision.leases = leases;
    }
    proto::DecideAnswer {
        request_id: id,
        term,
        answer: Some(Answer::Decision(decision)),
        encode: encode.map(|ItemsPlaced(items)| items.placed),
    }
}

pub(super) fn millis(duration: Duration) -> u32 {
    u32::try_from(duration.as_millis()).unwrap_or(u32::MAX)
}

/// The term is the one in the id's own bits ([`LeaseId::MINTED_UNDER`]): a decode call answered
/// under a later term names a lease an earlier one minted.
pub(super) fn lease(lease: &Lease, left: Duration) -> proto::Lease {
    let side = match lease.side {
        Side::Single => proto::Side::Single,
        Side::Prefill => proto::Side::Prefill,
        Side::Decode => proto::Side::Decode,
        Side::Encode => proto::Side::Encode,
    };
    proto::Lease {
        id: lease.id.0,
        kind: proto::LeaseKind::Credit.into(),
        side: side.into(),
        target_index: u32::from(lease.target_index),
        generation: lease.generation,
        session_key: lease.session.get(),
        tokens: lease.tokens,
        term: lease.id.0 >> LeaseId::MINTED_UNDER,
        dispatch_ttl_ms: millis(left),
        origin: proto::LeaseOrigin::Controller.into(),
    }
}

pub(crate) fn busy(id: Vec<u8>, term: u64, reason: Reason) -> proto::DecideAnswer {
    proto::DecideAnswer {
        request_id: id,
        term,
        answer: Some(Answer::Busy(proto::Busy {
            reason: reason.into(),
            retry_after_micros: 0,
        })),
        encode: None,
    }
}

pub(crate) fn credit(term: u64, window: u32) -> proto::DecideAnswer {
    proto::DecideAnswer {
        request_id: Vec::new(),
        term,
        answer: Some(Answer::Credit(proto::Credit { window })),
        encode: None,
    }
}

pub(super) fn decision(decision: &Decision) -> proto::Decision {
    let outcome = match decision {
        Decision::Pick(pick) => Outcome::Pick(proto::Pick {
            targets: pick.targets.iter().map(target).collect(),
        }),
        Decision::Shed(shed) => Outcome::Shed(proto::Shed {
            reason: shed_reason(shed.reason).into(),
            emptied_by: shed.emptied_by.to_owned(),
            retry_after_secs: u32::from(shed.retry_after_secs),
            wait_allowed: shed.wait_allowed,
            amount: limit_amount(shed.amount).into(),
        }),
        Decision::Queue(queue) => Outcome::Queue(proto::Queue {
            ticket: queue.ticket,
            max_wait_micros: queue.max_wait_micros,
        }),
    };
    proto::Decision {
        leases: Vec::new(),
        outcome: Some(outcome),
        trace: Some(decision.trace().wire()),
        would_refuse: proto::LimitAmount::Unspecified.into(),
        refusal: None,
        peer_source: None,
    }
}

fn refusal_block(block: &RefusalBlock) -> proto::RefusalBlock {
    let pair = |(k, v): &(http::HeaderName, http::HeaderValue)| {
        Some(proto::RefusalHeader {
            name: k.as_str().into(),
            value: v.to_str().ok()?.into(),
        })
    };
    let headers = block.headers().iter().filter_map(pair).collect();
    proto::RefusalBlock {
        status: u32::from(block.status().as_u16()),
        headers,
    }
}

fn target(target: &Target) -> proto::Target {
    proto::Target {
        id: target.id.0,
        dp_rank: u32::from(target.dp_rank),
        pair: target.pair.map(|pair| proto::Pair {
            decode_id: pair.decode_id.0,
            decode_dp_rank: u32::from(pair.decode_dp_rank),
        }),
    }
}

const fn shed_reason(reason: ShedReason) -> proto::ShedReason {
    match reason {
        ShedReason::Saturated => proto::ShedReason::Saturated,
        ShedReason::FlowLimit => proto::ShedReason::FlowLimit,
        ShedReason::NoEndpoints => proto::ShedReason::NoEndpoints,
        ShedReason::PolicyDeclined => proto::ShedReason::PolicyDeclined,
        ShedReason::Deadline => proto::ShedReason::Deadline,
    }
}

const fn limit_amount(amount: Option<LimitAmount>) -> proto::LimitAmount {
    match amount {
        None => proto::LimitAmount::Unspecified,
        Some(LimitAmount::Requests) => proto::LimitAmount::Requests,
        Some(LimitAmount::Tokens) => proto::LimitAmount::Tokens,
        Some(LimitAmount::OutputTokens) => proto::LimitAmount::OutputTokens,
        Some(LimitAmount::UncachedTokens) => proto::LimitAmount::UncachedTokens,
        Some(LimitAmount::CachedTokens) => proto::LimitAmount::CachedTokens,
        Some(LimitAmount::InputTokens) => proto::LimitAmount::InputTokens,
    }
}

pub(super) fn snapshot_row(row: &crate::store::WorkerRow, now: Instant) -> proto::WorkerRow {
    let mut told = super::workers::worker_wire::row(row);
    told.admitted_age_ms = super::replication::age_ms(now, row.admitted_at);
    told
}

const fn mode_of(audit: bool) -> proto::ApplyMode {
    if audit {
        proto::ApplyMode::Audit
    } else {
        proto::ApplyMode::Enforce
    }
}

pub(super) fn spec_status(status: Status) -> proto::SpecStatus {
    let mode = if status.applied.is_some() {
        mode_of(status.audit)
    } else {
        proto::ApplyMode::Unspecified
    };
    proto::SpecStatus {
        generation: status.generation,
        digest: status
            .digest
            .map_or_else(String::new, |digest| digest.to_string()),
        applied_unix_micros: status.applied.map_or(0, unix_micros),
        mode: mode.into(),
        retained: status.retained,
        source: if status.writable { "api" } else { "file" }.to_owned(),
    }
}

pub(super) fn spec_document(document: Document) -> proto::PolicySpecDocument {
    proto::PolicySpecDocument {
        generation: document.generation,
        digest: document.digest.to_string(),
        document: document.document,
        format: document.format.as_str().to_owned(),
        applied_unix_micros: unix_micros(document.applied),
        mode: mode_of(document.audit).into(),
        acks: Vec::new(),
    }
}

pub(super) fn ack_row((gateway_id, answer): (String, SpecAnswer)) -> proto::GatewayAckRow {
    proto::GatewayAckRow {
        gateway_id,
        generation: answer.generation,
        accepted: answer.accepted,
        error: answer.error,
    }
}

pub(super) fn spec_push(document: Document) -> proto::SpecPush {
    proto::SpecPush {
        generation: document.generation,
        digest: document.digest.to_string(),
        document: document.document,
        format: document.format.as_str().to_owned(),
        needs: None,
    }
}

pub(super) fn generation_event(document: Document) -> proto::GenerationEvent {
    let (applied, mode) = (unix_micros(document.applied), mode_of(document.audit));
    let push = spec_push(document);
    proto::GenerationEvent {
        status: Some(proto::SpecStatus {
            generation: push.generation,
            digest: push.digest.clone(),
            applied_unix_micros: applied,
            mode: mode.into(),
            ..proto::SpecStatus::default()
        }),
        document: Some(push),
    }
}

pub(super) fn needs_diff((before, after): (Vec<NeedsRow>, Vec<NeedsRow>)) -> proto::NeedsDiff {
    proto::NeedsDiff {
        before: Some(needs_summary(before)),
        after: Some(needs_summary(after)),
    }
}

pub(super) fn unix_micros(at: SystemTime) -> i64 {
    at.duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|since| i64::try_from(since.as_micros()).ok())
        .unwrap_or(0)
}

pub(super) fn needs_summary(rows: Vec<NeedsRow>) -> proto::NeedsSummary {
    let models = rows
        .into_iter()
        .filter(|NeedsRow { needs, .. }| {
            needs.text
                || needs.token_hashes
                || needs.text_hashes
                || needs.loads
                || needs.events
                || needs.ring
                || needs.headers
                || needs.media
        })
        .map(
            |NeedsRow {
                 model,
                 phase,
                 needs,
             }| proto::ModelNeeds {
                model,
                role: role(phase).into(),
                text: needs.text,
                token_hashes: needs.token_hashes,
                text_hashes: needs.text_hashes,
                loads: needs.loads,
                events: needs.events,
                ring: needs.ring,
                headers: needs.headers,
                media: needs.media,
            },
        )
        .collect();
    proto::NeedsSummary { models }
}

const fn role(phase: Phase) -> proto::Role {
    match phase {
        Phase::Single => proto::Role::Single,
        Phase::Prefill => proto::Role::Prefill,
        Phase::Decode => proto::Role::Decode,
        Phase::Encode => proto::Role::Encode,
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/wire/tests.rs"]
pub(crate) mod tests;
