//! One request as the engine makes it of what its caller stated: the one place a fact of a request
//! is made.

use std::{
    any::Any,
    cell::{Cell, OnceCell, RefCell},
    panic::{catch_unwind, AssertUnwindSafe},
    sync::Arc,
    time::Instant,
};

use smg_worker::{
    identity::basic::{RuntimeType, Worker},
    runtime::RoutingState,
};

use super::{
    call::{Call, ASKED_AGAIN},
    lists::runtime_from_wire,
    request::{
        matched_of, plain_of, shown, ByKeptName, PlaceRequest, Retried, ShownRead, Ticket,
        WorkerRule,
    },
    InProcess, LendsLists, Loaded, WorkerLists,
};
#[cfg(feature = "follower")]
use crate::service::client::Link;
use crate::{
    document::{spec::AppliedSpec, DerivedKey, DerivedKeys, KeySource, KeySources},
    engine::{
        decision::{Decision, LimitAmount, ShedReason, MAX_TARGETS},
        decision_engine::{Plain, Request, RequestMaker},
        framework::{Canary, Plan, ShedOver},
        in_process::lists::LentList,
        prompt_hashes::{KvMediaDialect, MediaHashing, PromptHashes},
        view::{Constraints, Header, Phase, RequestFacts, WorkerId},
    },
    policies::{
        consistent_hashing::{Head, LentRing},
        prefix_hash::HeadRule,
    },
    store::GatewayId,
    tracking::KeyRead,
};

pub(super) struct Made<'r, 'a> {
    pub(super) engine: &'a InProcess,
    pub(super) request: &'r PlaceRequest<'a>,
    pub(super) missed: &'r [WorkerId],
    pub(super) lists: &'r WorkerLists<'r>,
    pub(super) places: Option<&'r [u32]>,
    pub(super) budget_micros: u32,
    pub(super) hashes: OnceCell<PromptHashes>,
    pub(super) of_call: Option<&'r Call<'r>>,
    pub(super) headers: OnceCell<super::request::ShownHeaders<'a>>,
    pub(super) key: Cell<Option<&'a str>>,
    pub(super) said_under: Cell<Option<u64>>,
    /// Read only where [`Self::said_under`] names the making's document.
    pub(super) said: Cell<Option<(DerivedKey<'a>, &'a str)>>,
    /// Inner `None`: the request has no client's value; outer `None`: not asked, or already taken.
    pub(super) said_client: Cell<Option<Option<&'a str>>>,
    pub(super) lent: Cell<Option<usize>>,
    pub(super) place: OnceCell<Option<u64>>,
    pub(super) heads: OnceCell<Places>,
    pub(super) decode_heads: OnceCell<Places>,
    pub(super) shadow_heads: OnceCell<u16>,
    pub(super) panicked: OnceCell<Box<dyn Any + Send>>,
    pub(super) sent: Cell<Sent>,
    pub(super) decodes: Cell<Sent>,
    pub(super) encoders: RefCell<Answered>,
    pub(super) dated: Dated,
    pub(super) decode_alone: bool,
    /// `0` for every request but a pair's decode decided again.
    pub(super) held_tokens_first: u32,
    pub(super) sized: bool,
    pub(super) side_trees: bool,
    pub(super) turnless: [bool; 2],
    pub(super) key_from: Cell<KeyRead>,
    /// The decode a pair's request names where the decision counts it behind its picked prefill
    /// ([`Call::named_decode`]); stated as [`Constraints::target_worker`]. `None` otherwise.
    pub(super) named_decode: Option<u32>,
    #[cfg(feature = "follower")]
    pub(super) asking: Option<&'r Link>,
}

/// Per-ask admission and turnless flags carried on [`Made`] so nested decisions
/// (such as a placement started from inside a `HeaderRead` callback) install their
/// own flags on whichever scratch they borrow instead of inheriting the outer ask's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct AskFlags(u8);

impl AskFlags {
    pub(super) const NONE: Self = Self(0);
    const PASSED: u8 = 1 << 0;
    const TURNLESS_PREFILL: u8 = 1 << 1;
    const TURNLESS_DECODE: u8 = 1 << 2;

    #[must_use]
    #[inline(always)]
    pub(super) const fn of(passed: bool, turnless: [bool; 2]) -> Self {
        let mut bits = if passed { Self::PASSED } else { 0 };
        if turnless[0] {
            bits |= Self::TURNLESS_PREFILL;
        }
        if turnless[1] {
            bits |= Self::TURNLESS_DECODE;
        }
        Self(bits)
    }

    #[must_use]
    #[inline(always)]
    pub(super) const fn passed(self) -> bool {
        self.0 & Self::PASSED != 0
    }

    #[must_use]
    #[inline(always)]
    pub(super) const fn turnless(self) -> [bool; 2] {
        [
            self.0 & Self::TURNLESS_PREFILL != 0,
            self.0 & Self::TURNLESS_DECODE != 0,
        ]
    }
}

/// What a call's maker answered on a decision's targets where the decision
/// asked which of them a prompt is stored for, in a lent tree, in a lent
/// placement map or in the record of sent prefixes: each place asked, and
/// whether the call sends to it. A pick's targets are asked best first up
/// to the first one the call sends to, so a pick's targets fit. The place
/// of a pick noted with its lease is kept the same way, by the pick's own
/// read of its worker ([`Made::pick_read`]).
#[derive(Clone, Copy)]
pub(super) struct Sent {
    places: [u32; MAX_TARGETS],
    asked: u8,
    sendable: u8,
}

impl Sent {
    const NONE: Self = Self {
        places: [0; MAX_TARGETS],
        asked: 0,
        sendable: 0,
    };

    /// `None` where the lookup did not ask the target.
    pub(super) fn answer(&self, place: u32) -> Option<bool> {
        let asked = &self.places[..usize::from(self.asked)];
        let at = asked.iter().position(|&asked| asked == place)?;
        Some(self.sendable & (1 << at) != 0)
    }

    /// A target past the room is not kept, and the pick reads it itself.
    fn keep(&mut self, place: u32, sendable: bool) {
        let at = usize::from(self.asked);
        if let Some(slot) = self.places.get_mut(at) {
            *slot = place;
            self.sendable |= u8::from(sendable) << at;
            self.asked += 1;
        }
    }
}

#[derive(Default)]
pub(super) struct Answered(pub(super) Vec<(u32, bool)>);

impl Answered {
    pub(super) fn answer(&self, place: u32) -> Option<bool> {
        let kept = self.0.iter().find(|(asked, _)| *asked == place);
        kept.map(|&(_, sendable)| sendable)
    }
}

pub(super) struct Dated(Cell<Option<(Instant, u64)>>);

impl Dated {
    #[inline]
    pub(super) fn keep(&self, now: Instant, micros: u64) {
        self.0.set(Some((now, micros)));
    }

    /// `None` for any other instant and where no decision kept one: the reader then counts the
    /// instant on the clock itself.
    #[inline]
    pub(super) fn micros_at(&self, now: Instant) -> Option<u64> {
        let (at, micros) = self.0.get()?;
        (at == now).then_some(micros)
    }
}

impl<'r, 'a> Made<'r, 'a> {
    pub(super) const fn new(
        engine: &'a InProcess,
        request: &'r PlaceRequest<'a>,
        missed: &'r [WorkerId],
    ) -> Self {
        Self {
            engine,
            request,
            missed,
            lists: &request.lists,
            places: None,
            budget_micros: request.budget_micros,
            hashes: OnceCell::new(),
            of_call: None,
            headers: OnceCell::new(),
            key: Cell::new(None),
            said_under: Cell::new(None),
            said: Cell::new(None),
            said_client: Cell::new(None),
            lent: Cell::new(None),
            place: OnceCell::new(),
            heads: OnceCell::new(),
            decode_heads: OnceCell::new(),
            shadow_heads: OnceCell::new(),
            panicked: OnceCell::new(),
            sent: Cell::new(Sent::NONE),
            decodes: Cell::new(Sent::NONE),
            encoders: RefCell::new(Answered(Vec::new())),
            dated: Dated(Cell::new(None)),
            decode_alone: false,
            held_tokens_first: 0,
            sized: false,
            side_trees: false,
            turnless: [false; 2],
            key_from: Cell::new(KeyRead::NONE),
            named_decode: None,
            #[cfg(feature = "follower")]
            asking: None,
        }
    }

    pub(super) fn asked(
        engine: Loaded<'a, '_>,
        request: &'r PlaceRequest<'a>,
        call: &'r Call,
    ) -> Self {
        Self {
            of_call: Some(call),
            places: call.admitted.as_deref(),
            sized: engine.document.spec.needs().prompt_size,
            ..Self::new(engine.object, request, call.missed.as_slice())
        }
    }

    pub(super) fn key(&self) -> Option<&'a str> {
        self.key.get()
    }

    pub(super) fn lent(&self) -> Option<usize> {
        self.lent.get()
    }

    #[inline]
    pub(super) fn states_key_at(&self, spec: &AppliedSpec, at: u32, by_client: bool) -> bool {
        let unkeyed = self.of_call.is_some_and(|c| c.unkeyed);
        let Some(sources) = (!unkeyed).then(|| spec.key_sources_at(at)).flatten() else {
            return false;
        };
        let read = ShownRead(spec, self.headers.get(), ByKeptName::of(self.request));
        let session = sources.session(&read, self.request.request_id);
        self.said.set(session);
        self.said_under.set(Some(spec.generation()));
        if session.is_some() || !by_client {
            return session.is_some();
        }
        let client = sources.client(&read);
        self.said_client.set(Some(client));
        client.is_some()
    }

    pub(super) fn held(&self) -> Option<(Plain, &'r [u32])> {
        let places = self.places?;
        if !self.of_call.is_some_and(|call| call.held_by_rotation) {
            return None;
        }
        plain_of(self.request, self.missed, None).map(|plain| (plain, places))
    }

    pub(super) fn retried(&self) -> Option<(Plain, Retried<'a>)> {
        let request = self.request;
        if !request.is_retry() || !self.missed.is_empty() || self.places.is_some() {
            return None;
        }
        request.retry_facts()
    }

    pub(super) fn pick_read(&self, place: u32) {
        if self.request.admits.is_none() {
            let mut sent = self.sent.get();
            sent.keep(place, true);
            self.sent.set(sent);
        }
    }

    pub(super) fn bare(&self, plain: Plain, seed: u64) -> Request<'a> {
        let request = self.request;
        let facts = RequestFacts {
            model: request.model,
            phase: plain.phase,
            budget_micros: self.budget_micros,
            seed,
            prompt_tokens: plain.prompt_tokens,
            prompt_chars: self.prompt_chars(),
            prompt_bytes: self.prompt_bytes(),
            ..RequestFacts::default()
        };
        Request {
            id: request.request_id.map_or(&[], str::as_bytes),
            facts,
            constraints: Constraints::default(),
        }
    }

    pub(super) fn reads_first_target_alone(&self) -> bool {
        self.request.admits.is_none() && self.of_call.is_some_and(|call| call.spent.get() == 0)
    }

    pub(super) fn names_first_target_alone(&self) -> bool {
        match self.of_call {
            Some(call) if self.reads_first_target_alone() => {
                call.alone.set(true);
                true
            }
            _ => false,
        }
    }

    fn leaves_hashes(&self, spec: &AppliedSpec) -> bool {
        (self.sized_with_no_list() || self.walks_its_sides())
            && self.request.prompt.entry.is_some()
            && spec.hashes_named_alone()
    }

    fn walks_its_sides(&self) -> bool {
        let counted = |tokens: &[u32]| u32::try_from(tokens.len()).is_ok();
        self.side_trees && self.request.prompt.tokens.is_some_and(counted)
    }

    /// The call's first making decides for its later asks, relying on the call's one lender to
    /// decline a head by its program, not by the head.
    fn keyed_by_no_block(&self, placed: bool) -> bool {
        let lists = &self.request.lists;
        placed
            && self.counted_with_no_list()
            && matches!(lists, WorkerLists::Single(_) | WorkerLists::Pair(_))
    }

    fn sized_with_no_list(&self) -> bool {
        self.counted_with_no_list() && matches!(self.request.lists, WorkerLists::Single(_))
    }

    fn counted_with_no_list(&self) -> bool {
        let prompt = self.request.prompt;
        // Token ids win, as they do where the prompt is hashed.
        let counted = match (prompt.tokens, prompt.text) {
            (Some(tokens), _) => u32::try_from(tokens.len()).is_ok(),
            (None, Some(text)) => u32::try_from(text.len()).is_ok(),
            (None, None) => false,
        };
        self.of_call.is_some() && counted
    }

    fn media_hashing(&self) -> MediaHashing<'a> {
        let prompt = self.request.prompt;
        let has_vllm = !prompt.media_spans.is_empty();
        let has_ts = !prompt.tokenspeed_pads.is_empty();
        if !has_vllm && !has_ts {
            return MediaHashing::Plain;
        }
        let effective = |runtime: RuntimeType| match KvMediaDialect::of(runtime) {
            KvMediaDialect::VllmExtraKeys if has_vllm => KvMediaDialect::VllmExtraKeys,
            KvMediaDialect::TokenSpeedPadded if has_ts => KvMediaDialect::TokenSpeedPadded,
            _ => KvMediaDialect::Plain,
        };
        let mut dialects = 0u8;
        let wire = self.request.demands.runtime;
        if wire != 0 && wire < (1 << 24) {
            dialects |= effective(runtime_from_wire(wire)).bit();
        } else {
            let mut visit = |workers: &[Arc<dyn Worker>]| {
                for worker in workers {
                    dialects |= effective(worker.metadata().spec.runtime_type).bit();
                }
            };
            match &self.request.lists {
                WorkerLists::None => {}
                WorkerLists::Single(list) => visit(list.workers),
                WorkerLists::Pair(lists) => {
                    visit(lists.prefill.workers);
                    visit(lists.decode.workers);
                }
                WorkerLists::Encode(lists) => {
                    visit(lists.pair.prefill.workers);
                    visit(lists.pair.decode.workers);
                }
            }
        }
        match dialects {
            0 | KvMediaDialect::PLAIN_BIT => MediaHashing::Plain,
            KvMediaDialect::VLLM_BIT => MediaHashing::Vllm(prompt.media_spans),
            KvMediaDialect::TOKENSPEED_BIT => MediaHashing::TokenSpeed(prompt.tokenspeed_pads),
            mixed => MediaHashing::Mixed {
                dialects: mixed,
                vllm: prompt.media_spans,
                tokenspeed: prompt.tokenspeed_pads,
            },
        }
    }

    pub(super) fn hashed_whole(&self, spec: &AppliedSpec) -> Option<&PromptHashes> {
        let call = self.of_call.filter(|_| self.leaves_hashes(spec))?;
        let (prompt, made) = (self.request.prompt, call.hashes.get()?);
        let whole = call.whole.get_or_init(|| {
            made.whole_with_media(
                spec,
                prompt.tokens,
                prompt.text,
                self.media_hashing(),
                prompt.seeds,
            )
        });
        whole.as_ref()
    }

    pub(super) fn states_pin_key(&self, spec: &AppliedSpec) -> bool {
        if !spec.names_key_source() || self.of_call.is_some_and(|call| call.unkeyed) {
            return false;
        }
        let (engine, request) = (spec.engine(), self.request);
        // Keep this binding lookup in step with `Self::sources`.
        let at = engine
            .binding_position(request.model, request.phase())
            .or_else(|| {
                engine
                    .matches_requests()
                    .then(|| engine.binding_position_of(&self.matched(spec), request.phase()))
                    .flatten()
            });
        let Some(sources) = at
            .filter(|&at| {
                engine
                    .binding_at(at)
                    .is_some_and(|b| b.plan == Plan::Single && b.sessions.is_some())
            })
            .and_then(|at| spec.key_sources_at(at))
        else {
            return false;
        };
        let session = sources.session(&ByKeptName::of(request), request.request_id);
        self.said.set(session);
        self.said_under.set(Some(spec.generation()));
        session.is_some()
    }

    #[inline(always)]
    fn sources<'s>(&self, spec: &'s AppliedSpec) -> Option<&'s KeySources> {
        if !spec.names_key_source() {
            return None;
        }
        let (engine, request) = (spec.engine(), self.request);
        // Keep this binding lookup in step with `Self::states_pin_key`.
        match engine.binding_position(request.model, request.phase()) {
            Some(at) => spec.key_sources_at(at),
            None if engine.matches_requests() => self.sources_by_request(spec),
            None => None,
        }
    }

    #[cold]
    #[inline(never)]
    fn sources_by_request<'s>(&self, spec: &'s AppliedSpec) -> Option<&'s KeySources> {
        spec.key_sources_of(&self.matched(spec))
    }

    pub(super) fn matched(&self, spec: &AppliedSpec) -> RequestFacts<'_> {
        let mut facts = self.matched_whole(spec);
        if spec.engine().matches_by_estimate() {
            self.estimated(spec, &mut facts);
        }
        facts
    }

    pub(super) fn matched_whole(&self, spec: &AppliedSpec) -> RequestFacts<'_> {
        RequestFacts {
            headers: self.shown_unkeyed(spec),
            priority: self.request.stated_band(spec),
            ..matched_of(self.request)
        }
    }

    pub(super) fn taker_whole(&self, spec: &AppliedSpec) -> Option<u32> {
        let whole = self.matched_whole(spec);
        spec.engine().binding_position_of(&whole, whole.phase)
    }

    #[inline(always)]
    pub(super) fn hashes_of_call(&self, spec: &AppliedSpec, placed: bool) -> &PromptHashes {
        let cell = self.of_call.map_or(&self.hashes, |call| &call.hashes);
        cell.get_or_init(|| {
            let request = self.request;
            // By the id the list's workers registered under, as their table
            // finds its index: a request may name the model by another.
            let listed = match &request.lists {
                WorkerLists::None => None,
                WorkerLists::Single(list) => list.workers.first(),
                WorkerLists::Pair(lists) => lists.prefill.workers.first(),
                WorkerLists::Encode(lists) => lists.pair.prefill.workers.first(),
            };
            let model = listed.map_or(request.model, |worker| worker.model_id());
            let size = self.block_size_for(spec, model);
            let prompt = request.prompt;
            // A list the lookup alone reads is hashed where it is read, and no
            // stage reads the list of a request its caller's ring places.
            if self.leaves_hashes(spec) || self.keyed_by_no_block(placed) {
                PromptHashes::unhashed(spec, size, prompt.tokens, prompt.text, prompt.seeds)
            } else {
                PromptHashes::under_document_with_media(
                    spec,
                    size,
                    prompt.tokens,
                    prompt.text,
                    self.media_hashing(),
                    prompt.seeds,
                )
            }
        })
    }

    #[inline(always)]
    fn block_size_for(&self, spec: &AppliedSpec, model: &str) -> Option<u32> {
        #[cfg(feature = "follower")]
        if let Some(link) = self.asking {
            return self
                .engine
                .affinity
                .block_size_from(spec, model, || link.hashing_block_size(model));
        }
        self.engine.affinity.block_size_under(spec, model)
    }

    /// Writes into `facts` ([`Self::matched`]) what the estimate of uncached tokens reads under
    /// `spec` ([`RequestFacts::uncached_tokens`]): the call's one count of held tokens
    /// ([`Self::held_tokens`]). A prompt no making hashed yet is hashed here
    /// into the call's one value, whole and placed on no ring; the making then borrows it. A
    /// request over no list, or with no prompt, leaves `facts` as they are.
    #[cold]
    #[inline(never)]
    fn estimated(&self, spec: &AppliedSpec, facts: &mut RequestFacts<'_>) {
        let prompt = self.request.prompt;
        let listed = !matches!(self.request.lists, WorkerLists::None);
        if listed && (prompt.tokens.is_some() || prompt.text.is_some()) {
            let hashes = self.hashes_of_call(spec, false);
            facts.held_tokens = self.held_tokens(spec, hashes);
        }
    }

    /// One estimate a call: the first count is kept with the call's hashes and every later
    /// statement reads it, so a match finds the same binding again.
    #[cold]
    #[inline(never)]
    pub(super) fn held_tokens(&self, spec: &AppliedSpec, hashes: &PromptHashes) -> u32 {
        if let Some(taken) = hashes.held_tokens() {
            return taken;
        }
        let kept = if self.decode_alone {
            Some(self.held_tokens_first)
        } else {
            self.held_tokens_of_ticket()
        };
        if let Some(kept) = kept {
            hashes.keep_held_tokens(kept);
            return kept;
        }
        let lent = match &self.request.lists {
            WorkerLists::Single(lent) => Some(*lent),
            WorkerLists::Pair(lists) => Some(lists.prefill),
            WorkerLists::Encode(lists) => Some(lists.pair.prefill),
            WorkerLists::None => None,
        };
        let lent = lent.filter(|_| !(spec.names_target() && self.carries_number(spec)));
        let members = lent.and_then(|lent| self.engine.members_under(spec, lent));
        let held = members.map_or(0, |members| {
            let clock = self.engine.clock();
            let mut facts = matched_of(self.request);
            facts.priority = self.request.stated_band(spec);
            hashes.write_to(&mut facts);
            facts.now_micros = clock.micros(Instant::now());
            super::overlap::deepest_held(
                &self.engine.affinity,
                members.affinity(),
                spec,
                members.workers(),
                members.records(spec, clock).ids(),
                &facts,
            )
        });
        hashes.keep_held_tokens(held);
        held
    }

    fn held_tokens_of_ticket(&self) -> Option<u32> {
        let ticket = self.request.ticket?;
        let (own, model) = (GatewayId::LOCAL, self.request.model);
        self.engine.tickets.held_tokens(ticket.id, own, model)
    }

    fn carries_number(&self, spec: &AppliedSpec) -> bool {
        let (bindings, request) = (spec.engine(), self.request);
        let found = bindings.binding_position(request.model, request.phase());
        let at = found.or_else(|| self.taker_whole(spec));
        let taken = |canary: &Canary| self.taken_by(spec, canary);
        at.is_some_and(|at| super::place::target::numbered_under(spec, at, request, taken))
    }

    pub(super) fn taken_by(&self, spec: &AppliedSpec, canary: &Canary) -> bool {
        canary.takes(&self.matched_whole(spec))
    }

    pub(super) fn shown_unkeyed(&self, spec: &AppliedSpec) -> &[Header<'a>] {
        if spec.view_headers().next().is_none() {
            return &[];
        }
        let read = self.request.headers;
        self.headers
            .get_or_init(|| shown(spec, read, |_| None))
            .as_slice()
    }

    pub(super) fn found_alike(&self, spec: &AppliedSpec, facts: &RequestFacts<'_>) -> bool {
        let engine = spec.engine();
        if !engine.matches_requests() {
            return true;
        }
        let ahead = engine.binding_position_of(&self.matched(spec), facts.phase);
        ahead == engine.binding_position_of(facts, facts.phase)
    }

    pub(super) fn keys(
        &self,
        spec: &AppliedSpec,
        place: impl FnOnce(&str, Option<KeySource<'a>>) -> Option<u64>,
    ) -> DerivedKeys<'a> {
        let request = self.request;
        let said = match self.said_under.take() {
            Some(generation) if generation == spec.generation() => Some(self.said.get()),
            _ => None,
        };
        // The second word stands behind a first that found no value, under
        // the first's document: under any other it is dropped unread.
        let said_client = self.said_client.take();
        match (said, said_client) {
            (Some(Some((key, text))), _) => {
                return DerivedKeys::keyed(key, place(text, Some(key.source)));
            }
            (Some(None), Some(client)) => return DerivedKeys::of_client(client, place),
            _ => {}
        }
        let sources = self.sources(spec);
        let unkeyed = || self.of_call.is_some_and(|call| call.unkeyed);
        let Some(sources) = sources.filter(|_| !unkeyed()) else {
            return DerivedKeys::default();
        };
        if let Some(shown) = self.headers.get() {
            return match self.keys_shown(spec, sources, shown, said.is_none()) {
                (Some((key, text)), _) => DerivedKeys::keyed(key, place(text, Some(key.source))),
                (None, client) => DerivedKeys::of_client(client, place),
            };
        }
        let headers = ByKeptName::of(request);
        let session = match said {
            Some(_) => None,
            None => sources.session(&headers, request.request_id),
        };
        sources.derive_keys_from(session, headers, place)
    }

    #[cold]
    #[inline(never)]
    fn keys_shown(
        &self,
        spec: &AppliedSpec,
        sources: &KeySources,
        shown: &super::request::ShownHeaders<'a>,
        said_none: bool,
    ) -> (Option<(DerivedKey<'a>, &'a str)>, Option<&'a str>) {
        let read = ShownRead(spec, Some(shown), ByKeptName::of(self.request));
        let session = said_none
            .then(|| sources.session(&read, self.request.request_id))
            .flatten();
        let client = session.is_none().then(|| sources.client(&read)).flatten();
        (session, client)
    }

    #[cold]
    #[inline(never)]
    fn ring_by_request(&self, spec: &AppliedSpec, phase: Phase) -> Option<usize> {
        spec.engine().asked_ring_of(&self.matched(spec), phase)
    }

    pub(super) fn stated<'w>(
        &'w self,
        spec: &'w AppliedSpec,
        ring: &'a dyn LentRing,
    ) -> Stated<'a, 'w> {
        let request = self.request;
        let (model, phase) = (request.model, request.phase());
        let engine = spec.engine();
        let asked = move || self.ring_by_request(spec, phase);
        let profiles = engine.ring_profiles_by(model, phase, asked);
        if engine.key_place_of(profiles) {
            return self.stated_key::<false>(spec, ring);
        }
        let Some(rule) = engine.head_rule_of(profiles) else {
            let (Some(own), Some(decode)) = profiles else {
                return (self.keys(spec, |_, _| None), None, &[], None);
            };
            let words = self.words_apart(spec, (own, decode));
            let (first_key, first_heads) = (words.first_key, words.first_heads);
            let key_at = Cell::new(None);
            let keys = self.keys(spec, |text, source| {
                if first_heads && source.is_some_and(leads_a_prompt) {
                    key_at.set(Some(ring.head_position(Head::Text(text))));
                }
                first_key.then(|| ring.position(text))
            });
            let (places, decode_places) =
                self.stated_apart(ring, &words, keys.ring_position, key_at.take());
            let lent = !(places.is_empty() && decode_places.is_empty());
            return (
                keys,
                lent.then_some(ring),
                places,
                lent.then_some(decode_places),
            );
        };
        self.stated_heads::<false>(spec, ring, rule, &self.heads)
    }

    /// `SHADOW` parts the shadow's copy from the live one, so the live statement stays inlined
    /// inside [`Self::stated`].
    #[inline(always)]
    pub(super) fn stated_key<'w, const SHADOW: bool>(
        &'w self,
        spec: &AppliedSpec,
        ring: &'a dyn LentRing,
    ) -> Stated<'a, 'w> {
        let first = self.place.get().is_none();
        let keys = self.keys(spec, |text, _| first.then(|| ring.position(text)));
        let place = self.place.get_or_init(|| keys.ring_position);
        (keys, Some(ring), place.as_slice(), None)
    }

    #[inline(always)]
    pub(super) fn stated_heads<'w, const SHADOW: bool>(
        &'w self,
        spec: &AppliedSpec,
        ring: &'a dyn LentRing,
        rule: HeadRule<'_>,
        heads: &'w OnceCell<Places>,
    ) -> Stated<'a, 'w> {
        let request = self.request;
        let key_at = Cell::new(None);
        let first = heads.get().is_none();
        let keys = self.keys(spec, |text, source| {
            if first && source.is_some_and(leads_a_prompt) {
                key_at.set(Some(ring.head_position(Head::Text(text))));
            }
            None
        });
        let heads = heads.get_or_init(|| {
            let prompt = (request.prompt.tokens, request.prompt.text);
            Places::of_heads::<SHADOW>(ring, rule, prompt, key_at.take())
        });
        let places = heads.as_slice();
        let ring = (!places.is_empty()).then_some(ring);
        (keys, ring, places, None)
    }

    #[inline(never)]
    fn words_apart<'e>(&self, spec: &'e AppliedSpec, (own, decode): (usize, usize)) -> Words<'e> {
        let engine = spec.engine();
        let word = |at: usize| {
            let alone = (Some(at), None);
            if engine.key_place_of(alone) {
                Word::Key
            } else {
                engine.head_rule_of(alone).map_or(Word::Unread, Word::Heads)
            }
        };
        let (prefill, decode) = (word(own), word(decode));
        let by_key = matches!(prefill, Word::Key) || matches!(decode, Word::Key);
        let by_heads = matches!(prefill, Word::Heads(_)) || matches!(decode, Word::Heads(_));
        Words {
            prefill,
            decode,
            first_key: by_key && self.place.get().is_none(),
            first_heads: by_heads && self.heads.get().is_none(),
        }
    }

    #[inline(never)]
    fn stated_apart<'w>(
        &'w self,
        ring: &'a dyn LentRing,
        words: &Words<'_>,
        key_place: Option<u64>,
        key_at: Option<Option<u64>>,
    ) -> (&'w [u64], &'w [u64]) {
        let request = self.request;
        let prompt = (request.prompt.tokens, request.prompt.text);
        let side = |word: Word<'_>, heads: &'w OnceCell<Places>| -> &'w [u64] {
            match word {
                Word::Unread => &[],
                Word::Key => self.place.get_or_init(|| key_place).as_slice(),
                Word::Heads(rule) => heads
                    .get_or_init(|| Places::of_heads::<true>(ring, rule, prompt, key_at))
                    .as_slice(),
            }
        };
        let (prefill, decode) = (words.prefill, words.decode);
        let places = side(prefill, &self.heads);
        let second = matches!((prefill, decode), (Word::Heads(_), Word::Heads(_)));
        let declined = second && self.heads.get().is_some_and(|heads| heads.unplaced);
        let decode_places: &[u64] = match (declined, second) {
            (true, _) => &[],
            (false, true) => side(decode, &self.decode_heads),
            (false, false) => side(decode, &self.heads),
        };
        (places, decode_places)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn canary_ring<'w>(
        &'w self,
        spec: &AppliedSpec,
        canary: u16,
    ) -> Option<(&'w dyn LentRing, &'w [u64])> {
        let ring = self.request.ring?;
        let (engine, profiles) = (spec.engine(), (Some(usize::from(canary)), None));
        let (_, ring, places, _) = if engine.key_place_of(profiles) {
            self.stated_key::<true>(spec, ring)
        } else {
            let rule = engine.head_rule_of(profiles)?;
            if self.heads.get().is_some_and(|heads| heads.unplaced) {
                return None;
            }
            self.stated_heads::<true>(spec, ring, rule, &self.decode_heads)
        };
        Some((ring?, places))
    }
}

impl Loaded<'_, '_> {
    #[cfg(feature = "controller")]
    #[cold]
    pub(crate) fn held_tokens_of_frame(
        self,
        members: &super::PoolMembers,
        facts: &RequestFacts<'_>,
        asker: &super::Asker,
    ) -> u32 {
        let ticket = asker.ticket;
        let kept = ticket.and_then(|id| self.tickets.held_tokens(id, asker.gateway, facts.model));
        kept.unwrap_or_else(|| {
            let spec = &self.document.spec;
            let ids = members.records(spec, self.clock()).ids();
            let (pool, workers) = (members.affinity(), members.workers());
            super::overlap::deepest_held(&self.affinity, pool, spec, workers, ids, facts)
        })
    }
}

pub(super) type Stated<'a, 'w> = (
    DerivedKeys<'a>,
    Option<&'a dyn LentRing>,
    &'w [u64],
    Option<&'w [u64]>,
);

#[derive(Clone, Copy)]
struct Words<'e> {
    prefill: Word<'e>,
    decode: Word<'e>,
    first_key: bool,
    first_heads: bool,
}

#[derive(Clone, Copy)]
enum Word<'e> {
    Unread,
    Key,
    Heads(HeadRule<'e>),
}

/// One test for the place stated on a lent ring and for [`RequestFacts::session_key_from_rid`], so
/// the two cannot part.
pub(super) fn leads_a_prompt(source: KeySource<'_>) -> bool {
    source != KeySource::Rid
}

const HEADS_INLINE: usize = 8;

#[derive(Default)]
pub(super) struct Places {
    inline: [u64; HEADS_INLINE],
    /// How many places `inline` holds. `spilled` holds none before they
    /// are eight: it takes those eight with each place behind them.
    len: usize,
    pub(super) spilled: Vec<u64>,
    pub(super) unplaced: bool,
}

impl Places {
    #[inline(always)]
    pub(super) fn of_heads<const APART: bool>(
        ring: &dyn LentRing,
        rule: HeadRule<'_>,
        (tokens, text): (Option<&[u32]>, Option<&str>),
        key_at: Option<Option<u64>>,
    ) -> Self {
        let mut places = Self::default();
        match key_at {
            Some(answer) => places.state(answer, 1),
            None => {
                let most = rule.boundaries.len();
                rule.heads(tokens, text, |head| {
                    if !places.unplaced {
                        places.state(ring.head_position(head), most);
                    }
                });
                places.turn();
            }
        }
        places
    }

    #[inline(always)]
    fn state(&mut self, answer: Option<u64>, most: usize) {
        let Some(place) = answer else {
            self.unplaced = true;
            return;
        };
        if self.len < HEADS_INLINE {
            self.inline[self.len] = place;
            self.len += 1;
            return;
        }
        if self.spilled.is_empty() {
            self.leave(most);
        }
        self.spilled.push(place);
    }

    #[cold]
    #[inline(never)]
    fn leave(&mut self, most: usize) {
        debug_assert!(most > HEADS_INLINE, "a ninth place of {most}");
        self.spilled.reserve_exact(most);
        self.spilled.extend_from_slice(&self.inline);
    }

    fn turn(&mut self) {
        if self.spilled.is_empty() {
            self.inline[..self.len].reverse();
        } else {
            self.spilled.reverse();
        }
    }

    pub(super) fn as_slice(&self) -> &[u64] {
        if self.unplaced {
            &[]
        } else if self.spilled.is_empty() {
            &self.inline[..self.len]
        } else {
            &self.spilled
        }
    }
}

impl LendsLists for Made<'_, '_> {
    fn workers(&self) -> WorkerLists<'_> {
        *self.lists
    }
}

impl Made<'_, '_> {
    pub(super) fn lists(&self) -> &WorkerLists<'_> {
        self.lists
    }

    pub(super) fn ticket(&self) -> Option<Ticket> {
        self.request.ticket
    }

    pub(super) fn arrived(&self) -> bool {
        self.request.ticket.is_none() && !self.request.asked_again
    }

    pub(super) fn passed(&self) -> bool {
        self.request.passed
    }

    pub(super) fn flags(&self) -> AskFlags {
        AskFlags::of(self.request.passed, self.turnless)
    }

    /// Call right after the decision and before any host callback that can place on this
    /// thread (such as sampling's explain-ID read), which rewrites `pair::shed_over`.
    #[inline(always)]
    pub(super) fn note_shed_over(
        &self,
        decision: &Decision,
        over: impl FnOnce() -> Option<ShedOver>,
    ) {
        if let (Some(call), Decision::Shed(shed)) = (self.of_call, decision) {
            if matches!(shed.reason, ShedReason::Saturated | ShedReason::NoEndpoints) {
                call.shed_over.set(over());
            }
        }
    }

    pub(super) fn refused_for(&self, own: Loaded<'_, '_>, at: u32, amount: Option<LimitAmount>) {
        if let Some(kept) = self.request.refusal_amount_kept {
            kept.set(amount);
        }
        super::refusal::told_at(own, self.request, at, amount);
    }

    pub(super) fn held_by(&self, own: Loaded<'_, '_>, admission: &str) {
        super::refusal::told_scheduler(own, self.request, admission);
    }

    pub(super) fn asks(&self, list: LentList<'_>, place: u32, kept: &Cell<Sent>) -> bool {
        let Some(worker) = list.workers.get(place as usize) else {
            return false;
        };
        let worker = worker.as_ref();
        if self.panicked.get().is_some() {
            return false;
        }
        let mut sent = kept.get();
        let sendable = ready(worker)
            && self.request.admits.is_none_or(|admits| {
                match catch_unwind(AssertUnwindSafe(|| admits(worker))) {
                    Ok(admitted) => admitted,
                    Err(panic) => {
                        drop(self.panicked.set(panic));
                        false
                    }
                }
            });
        sent.keep(place, sendable);
        kept.set(sent);
        sendable
    }

    /// The rule's panic is caught here and kept, so the engine's catch does not count it as its own
    /// fault; the call raises it behind the pass.
    pub(super) fn asked_at_a_pick(
        &self,
        admits: WorkerRule<'_>,
        worker: &dyn Worker,
    ) -> Option<bool> {
        match catch_unwind(AssertUnwindSafe(|| admits(worker))) {
            Ok(admitted) => Some(admitted),
            Err(panic) => {
                drop(self.panicked.set(panic));
                None
            }
        }
    }
}

/// The overload and liveness vetoes are the decision's own, and a pick that lifted one stands.
pub(super) fn ready(worker: &dyn Worker) -> bool {
    ready_by(worker.routing_state())
}

pub(super) const fn ready_by(state: RoutingState) -> bool {
    state.healthy && state.can_execute
}

/// The asked-again bit ([`ASKED_AGAIN`]) is the call's, not the thread's: a request placed inside a
/// decision is judged at its own call's first ask.
pub(super) fn first_ask(late: Option<&Made<'_, '_>>) -> bool {
    let again = |call: &Call| call.spent.get() & ASKED_AGAIN != 0;
    let stated = |request: &PlaceRequest<'_>| request.asked_again && request.ticket.is_none();
    !late.is_some_and(|made| stated(made.request) || made.of_call.is_some_and(again))
}

pub(super) fn unjudged(late: Option<&Made<'_, '_>>) -> bool {
    late.is_some_and(|made| made.request.unjudged)
}

/// What a limit of tokens charges, and no other reader's; zero where the request states none, and
/// where a host asks a decision by itself.
pub(super) fn body_tokens(late: Option<&Made<'_, '_>>) -> u32 {
    late.map_or(0, |made| made.request.body_tokens)
}
