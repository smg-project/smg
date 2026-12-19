//! One request as the engine makes it of what its caller stated
//! ([`Made`]): the one place a fact of a request is made.
//!
//! Beside it stand what a call keeps of the places it asked ([`Sent`],
//! [`Answered`]), the instant of a decision that is issued no lease
//! ([`Dated`]), what a request states of a ring its caller lends
//! ([`Stated`], [`Words`], [`Places`]), whether a worker can be sent to now
//! ([`ready`], [`ready_by`]) and two reads of a made request that the
//! deciders ask ([`first_ask`], [`body_tokens`]).
//!
//! The placing call makes one for each ask of a decision
//! ([`InProcess::place`]), and the deciders read it. The making's own body
//! stands with that call, since it reads the lists the deciders keep.
//!
//! [`InProcess::place`]: super::InProcess::place

use std::{
    any::Any,
    cell::{Cell, OnceCell, RefCell},
    panic::{catch_unwind, AssertUnwindSafe},
    time::Instant,
};

use smg_worker::{identity::basic::Worker, runtime::RoutingState};

use super::{
    call::{Call, ASKED_AGAIN},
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
        decision::{LimitAmount, MAX_TARGETS},
        decision_engine::{Plain, Request, RequestMaker},
        framework::{Canary, Plan},
        in_process::lists::LentList,
        prompt_hashes::PromptHashes,
        view::{Constraints, Header, Phase, RequestFacts, WorkerId},
    },
    policies::{
        consistent_hashing::{Head, LentRing},
        prefix_hash::HeadRule,
    },
    store::GatewayId,
    tracking::KeyRead,
};

/// One request as the engine makes it of what its caller stated: the one
/// place a fact of a request is made.
pub(super) struct Made<'r, 'a> {
    /// The deciding engine; the model's cache block size is read of it. A
    /// making reads the document it is handed.
    pub(super) engine: &'a InProcess,
    pub(super) request: &'r PlaceRequest<'a>,
    /// The targets earlier decisions of this call named that could not be
    /// sent to.
    pub(super) missed: &'r [WorkerId],
    /// The lists the decision is lent ([`LendsLists::workers`]): the request's own, or, behind a
    /// rule asked of a pair's lists, the same lists with each side's places (`pair`).
    pub(super) lists: &'r WorkerLists<'r>,
    /// The places of a single request's list the decision is held to, where the call holds them
    /// ([`Call::admitted`]). `None`: every place, and for a pair (its places are beside `lists`).
    pub(super) places: Option<&'r [u32]>,
    /// The time left for the decision, in microseconds: the request's own
    /// budget, or what its call has left of it ([`Call::left`]).
    pub(super) budget_micros: u32,
    /// The prompt's block hashes, made at the request's first making and
    /// borrowed by each one after it.
    pub(super) hashes: OnceCell<PromptHashes>,
    /// The call the request is asked in: the hashes are made once in its cell, not `hashes`. Under
    /// [`Call::unkeyed`] the request has no routing or client's value, whatever its sources hold.
    pub(super) of_call: Option<&'r Call<'r>>,
    /// The headers of the document's view that the request carries, made
    /// at the request's first making.
    pub(super) headers: OnceCell<super::request::ShownHeaders<'a>>,
    /// The request's routing value in the clear, as the last making
    /// derived it ([`Made::key`]).
    pub(super) key: Cell<Option<&'a str>>,
    /// The document generation [`RequestMaker::states_session_key`] was asked under: the next
    /// making under it reuses [`Self::said`]. None if not asked, and after a making took it.
    pub(super) said_under: Cell<Option<u64>>,
    /// The routing value [`RequestMaker::states_session_key`] derived, with its source's text; none
    /// binding holds one. Read only where [`Self::said_under`] names the making's document.
    pub(super) said: Cell<Option<(DerivedKey<'a>, &'a str)>>,
    /// The client's value [`RequestMaker::states_client_key`] found after `said` found none, same
    /// document; inner `None`: the request has none. Outer `None`: not asked, or already taken.
    pub(super) said_client: Cell<Option<Option<&'a str>>>,
    /// The place the engine's lookup lent, where the call's ask before the making ran it and named
    /// no pick (`behind_pick`): the decision looks its binding up no second time. None otherwise.
    pub(super) lent: Cell<Option<usize>>,
    /// The key's place on the lent ring, taken at the first making and reused: none where the
    /// request carries no key or is lent no ring.
    pub(super) place: OnceCell<Option<u64>>,
    /// The heads' places on that ring under the ring stage's prefix form, asked of the lender at
    /// the first making.
    pub(super) heads: OnceCell<Places>,
    /// The decode side's heads where a pair's sides, or their shadows, cut by two rules (`heads`
    /// holds the prefill's; [`Made::stated_apart`]); or a canary's heads ([`Made::canary_ring`]).
    pub(super) decode_heads: OnceCell<Places>,
    /// The first shadow profile asked for heads' places ([`RequestMaker::shadow_ring`]): its rule
    /// fills `heads`, and a shadow of another rule fills `decode_heads`.
    pub(super) shadow_heads: OnceCell<u16>,
    /// A panic of the route's rule inside a decision ([`RequestMaker::sends_to`]), kept for the
    /// call to raise again outside it (`raise`).
    pub(super) panicked: OnceCell<Box<dyn Any + Send>>,
    /// The answers on the targets a decision asked ([`RequestMaker::sends_to`]) and a noted pick's
    /// place ([`Self::pick_read`]); the call's pick reads none of those targets again.
    pub(super) sent: Cell<Sent>,
    /// The same on the decodes of a pair's targets, by their places in the
    /// decode list: `sent` holds the prefills' then.
    pub(super) decodes: Cell<Sent>,
    /// The answers on the encoders a decision placed ([`RequestMaker::sends_to_encoder`]); the
    /// call reads none of those encoders again.
    pub(super) encoders: RefCell<Answered>,
    /// The instant and clock count of the request's decision issued no lease ([`Dated`]).
    pub(super) dated: Dated,
    /// Whether the request is a pair's decode decided again: a target's
    /// prefill was sent already, and its decode alone is asked.
    pub(super) decode_alone: bool,
    /// For a pair's decode decided again, the held-block count the pair's first call took, stated
    /// instead of an estimate of its own ([`Self::held_blocks`]). `0` for every other request.
    pub(super) held_first: u16,
    /// Whether a stage of the document reads a request's size, by which a plain pick's lease sizes
    /// the text ([`RequestMaker::prompt_chars`]). Set by [`Made::asked`]; false outside a call.
    pub(super) sized: bool,
    /// Whether each side of the pair may be decided inside a token tree its host lends, as the
    /// lists said at the ask (`pair::ask`), under a document whose making may leave the list out.
    pub(super) side_trees: bool,
    /// The source kind of the routing value the last making derived, in the clear or not; none if
    /// it derived none or [`a_rule_overrides`](crate::engine::Engine::a_rule_overrides) is false.
    pub(super) key_from: Cell<KeyRead>,
    /// The decode a pair's request names where the decision counts it behind its picked prefill
    /// ([`Call::named_decode`]); stated as [`Constraints::target_worker`]. `None` otherwise.
    pub(super) named_decode: Option<u32>,
    /// Present when building a remote controller ask so the sizes it told apply immediately.
    #[cfg(feature = "follower")]
    pub(super) asking: Option<&'r Link>,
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
    /// The places asked, in the order asked.
    places: [u32; MAX_TARGETS],
    /// How many were asked and kept.
    asked: u8,
    /// A bit a place kept, in that order: set where the call sends to it.
    sendable: u8,
}

impl Sent {
    /// No target asked.
    const NONE: Self = Self {
        places: [0; MAX_TARGETS],
        asked: 0,
        sendable: 0,
    };

    /// The answer on the target at `place`: whether the call sends to it.
    /// `None` where the lookup did not ask it.
    pub(super) fn answer(&self, place: u32) -> Option<bool> {
        let asked = &self.places[..usize::from(self.asked)];
        let at = asked.iter().position(|&asked| asked == place)?;
        Some(self.sendable & (1 << at) != 0)
    }

    /// Keeps the answer on the target at `place`. A target past the room
    /// is not kept, and the pick reads it itself.
    fn keep(&mut self, place: u32, sendable: bool) {
        let at = usize::from(self.asked);
        if let Some(slot) = self.places.get_mut(at) {
            *slot = place;
            self.sendable |= u8::from(sendable) << at;
            self.asked += 1;
        }
    }
}

/// What a call's maker answered on the encoders an encode request's
/// decision placed, by their places in the encoders' list: each place
/// asked, and whether the call sends to it. A request's items have no
/// ceiling, so the list grows with the encoders asked of.
#[derive(Default)]
pub(super) struct Answered(pub(super) Vec<(u32, bool)>);

impl Answered {
    /// The answer on the encoder at `place`: whether the call sends to it.
    /// `None` where the decision did not ask of it.
    pub(super) fn answer(&self, place: u32) -> Option<bool> {
        let kept = self.0.iter().find(|(asked, _)| *asked == place);
        kept.map(|&(_, sendable)| sendable)
    }
}

/// The instant of a made request's decision that is issued no lease, with its engine-clock count in
/// microseconds as written to the facts ([`RequestFacts::now_micros`]): a lease's issue number. The
/// send the placement owes reads it here (`place::single::owing`), so the clock counts the instant
/// once a decision. Kept only for a decision with no lease; one that keeps its lease pays nothing.
pub(super) struct Dated(Cell<Option<(Instant, u64)>>);

impl Dated {
    /// Keeps `now`, the instant of a decision issued no lease, with
    /// `micros`, the count its facts state of it.
    #[inline]
    pub(super) fn keep(&self, now: Instant, micros: u64) {
        self.0.set(Some((now, micros)));
    }

    /// The count kept for `now`. `None` for any other instant, and where
    /// no decision kept one: the reader then counts the instant on the
    /// clock itself.
    #[inline]
    pub(super) fn micros_at(&self, now: Instant) -> Option<u64> {
        let (at, micros) = self.0.get()?;
        (at == now).then_some(micros)
    }
}

impl<'r, 'a> Made<'r, 'a> {
    /// `request` for a decision of `engine` that leaves `missed` out.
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
            held_first: 0,
            sized: false,
            side_trees: false,
            key_from: Cell::new(KeyRead::NONE),
            named_decode: None,
            #[cfg(feature = "follower")]
            asking: None,
        }
    }

    /// `request` for one ask of `call`: its decision leaves out the targets
    /// the call missed so far, is held to the places the call keeps
    /// ([`Call::admitted`]), and borrows the prompt's hashes where an
    /// earlier ask of the call made them. The headers of the document's
    /// view and the key's place on a lent ring, or the heads' places, are
    /// made again by each ask that makes the request: a later ask is the
    /// call's cold path. `engine` is the engine as the call's decisions
    /// read it: whether its document sizes a request is kept of it, so
    /// the maker reads no document the engine holds in force later.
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

    /// The request's routing value in the clear, where a making derived
    /// one that leaves so: what the request's placement names. None ahead
    /// of a making, and for a request a place answers, which is not made.
    pub(super) fn key(&self) -> Option<&'a str> {
        self.key.get()
    }

    /// The place the call's ask ahead of this request's making found for
    /// its binding, as the engine's lookup lends it
    /// ([`Engine::lend_of`](crate::engine::framework::Engine::lend_of)):
    /// the pass that makes the request states it for the decision
    /// ([`Loaded::placed_or`]). None where no ask ahead ran the lookup.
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

    /// For a request the crate's own rotation held ahead of its call's first ask, what it states
    /// and the places it was held to: the workers its route's rule takes (`hold_ahead`), or those
    /// that meet its hard demand, where a copy stating none is asked (`held_to_demand`). `Some`
    /// where the request is plain but for those places ([`plain_of`]); the pass then picks among
    /// them and makes no whole decision ([`super::single::alone_among`]).
    ///
    /// `None` for every other request: a call's later ask (it names the missed workers), and, each
    /// answered by a whole decision, a request that names its worker (held to its place by
    /// [`target`], not this hold) and one held under a host's turn-taking picker or a row-ordering
    /// scorer ([`Call::held_by_rotation`]).
    ///
    /// [`target`]: super::place::target
    pub(super) fn held(&self) -> Option<(Plain, &'r [u32])> {
        let places = self.places?;
        if !self.of_call.is_some_and(|call| call.held_by_rotation) {
            return None;
        }
        plain_of(self.request, self.missed, None).map(|plain| (plain, places))
    }

    /// For a retry on its call's first ask that is plain but for its attempt, the workers it tried,
    /// what it demands and its route's rule, the facts for one pick ([`PlaceRequest::retry_facts`]).
    /// The pass picks among the workers the rule takes, off the workers tried
    /// ([`super::PoolMembers::pick_retry`]).
    ///
    /// `None` for every other request: a first attempt, a call's later ask (it names the missed
    /// workers), a request held to places of its list, and one that carries an encode item or asks
    /// its decode again.
    pub(super) fn retried(&self) -> Option<(Plain, Retried<'a>)> {
        let request = self.request;
        if !request.is_retry() || !self.missed.is_empty() || self.places.is_some() {
            return None;
        }
        request.retry_facts()
    }

    /// Keeps the answer of a noted pick's one read of its worker ([`super::single::noted`]): the
    /// worker at `place` read eligible, so the call's walk sends to it with no second read
    /// ([`Sent`]). A pick that holds no lease is handed on that one read too.
    ///
    /// A request that states a route's rule keeps nothing: its rule is asked at the walk, of a
    /// worker that is ready.
    pub(super) fn pick_read(&self, place: u32) {
        if self.request.admits.is_none() {
            let mut sent = self.sent.get();
            sent.keep(place, true);
            self.sent.set(sent);
        }
    }

    /// The bare facts of the plain request `plain` was read of, under `seed`: what a making
    /// ([`RequestMaker::make`]) states of the facts a whole decision reads where no stage of its
    /// profile reads a request beyond its seed and the instant, and its binding asks nothing beyond
    /// the profile ([`AloneAsks::Bare`]). Set: the model and phase (they name the binding), the
    /// seed, the budget, `plain`'s size, the text's two lengths and the request's id (a kept
    /// decision is found by it). Every other fact is at its default, as such a binding's making
    /// leaves it: no routing or client's value, no header, no block hashed, no ring asked, no
    /// constraint. The caller draws `seed` as a making does ([`fresh_seed`]).
    ///
    /// [`AloneAsks::Bare`]: crate::engine::framework::AloneAsks::Bare
    /// [`fresh_seed`]: crate::fresh_seed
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

    /// Whether the request's call reads the first target of this ask's
    /// decision and no other: the call's first ask, of a request that
    /// states no rule of its route. The call sends to that target or gives
    /// the decision up ([`walk`]), and its next ask is another decision.
    /// An ask behind a miss is told the workers the call missed, and a
    /// rule may refuse the first target of every decision: both read the
    /// targets behind the first.
    ///
    /// [`walk`]: super::place::walk
    pub(super) fn reads_first_target_alone(&self) -> bool {
        self.request.admits.is_none() && self.of_call.is_some_and(|call| call.spent.get() == 0)
    }

    /// [`Self::reads_first_target_alone`], asked where a ring's walk is
    /// then named its first target alone ([`super::keys::decide`]), and
    /// where a single request's decision is then named the rows a rank
    /// left in front, down to one ([`super::single::decide`]). A
    /// `true` is kept with the call ([`Call::alone`]): an ask that names
    /// fewer than four workers where every other names four is none of
    /// the call's three.
    pub(super) fn names_first_target_alone(&self) -> bool {
        match self.of_call {
            Some(call) if self.reads_first_target_alone() => {
                call.alone.set(true);
                true
            }
            _ => false,
        }
    }

    /// Whether the making leaves the block hashes to the holders lookup ([`Self::hashed_whole`]):
    /// a call's request with a prompt entry ([`Prompt::entry`](super::request::Prompt::entry)),
    /// under a document no stage of which reads the hashes ([`AppliedSpec::hashes_named_alone`]),
    /// over one list with a prompt whose length fits a request's size, or a pair whose sides may
    /// each walk a lent token tree ([`Self::walks_its_sides`]).
    /// # Invariants
    /// - One list and a counted length, because under the holders lookup a pair's sides read the
    ///   list in their columns, and a longer prompt may be sized by its list.
    /// - Whether the host lends a tree is not asked here: a pair's side that walks none asks for
    ///   the list as the holders lookup does ([`super::overlap::decide_in_trees`]).
    /// - A list's word may turn to yes between two asks of a call: the call's one hash value stays
    ///   as its first making left it, and a request whose facts hold the list asks for none.
    fn leaves_hashes(&self, spec: &AppliedSpec) -> bool {
        (self.sized_with_no_list() || self.walks_its_sides())
            && self.request.prompt.entry.is_some()
            && spec.hashes_named_alone()
    }

    /// Whether each side of the request's pair may walk its tree: both lists said yes at the ask
    /// ([`Self::side_trees`]) and the prompt is token ids whose count fits a request's size. Only
    /// token ids are walked (a pair's text prompt reads the list in its columns), and a longer
    /// prompt may be sized by its list, as a single request's.
    fn walks_its_sides(&self) -> bool {
        let counted = |tokens: &[u32]| u32::try_from(tokens.len()).is_ok();
        self.side_trees && self.request.prompt.tokens.is_some_and(counted)
    }

    /// Whether the making hashes no block, since no stage reads one: a call's request over one list
    /// or a pair's two, `placed` on a lent ring (a pair on each side) under a document whose prefix
    /// hash rings alone read the hashes ([`AppliedSpec::hashes_keyed_on_rings_alone`]). Such a ring
    /// keys it by its heads' places ([`LentRing::head_position`]); a request or side with no place
    /// is keyed by its blocks on the stage's own ring, so hashed. An encode request is hashed too.
    /// # Invariants
    /// - The call's first making decides for its later asks ([`Call::hashes`]), relying on the
    ///   call's one lender to answer alike: it declines a head by its program, not by the head.
    fn keyed_by_no_block(&self, placed: bool) -> bool {
        let lists = &self.request.lists;
        placed
            && self.counted_with_no_list()
            && matches!(lists, WorkerLists::Single(_) | WorkerLists::Pair(_))
    }

    /// Whether the engine sizes the request the same with its list of
    /// block hashes and with none: a call's request over one list, of a
    /// prompt whose length a request's size counts.
    fn sized_with_no_list(&self) -> bool {
        self.counted_with_no_list() && matches!(self.request.lists, WorkerLists::Single(_))
    }

    /// [`Self::sized_with_no_list`] of whatever lists the request is over:
    /// a call's request, of a prompt whose length a request's size counts.
    /// The list of such a prompt is never longer than the count its length
    /// gives, so the size stands with the list and with none.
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

    /// The prompt's block hashes as deep as `spec` reads them, for the
    /// lookup of a request whose making left them out
    /// ([`Self::leaves_hashes`]), on a road that reads the list, and for a
    /// pair's side that walks no tree: hashed at
    /// the call's first such ask, by the block size its making read. `None`
    /// for a request hashed at its making: its facts hold the list. `None`
    /// too under a document that reads no block: there is no list.
    pub(super) fn hashed_whole(&self, spec: &AppliedSpec) -> Option<&PromptHashes> {
        let call = self.of_call.filter(|_| self.leaves_hashes(spec))?;
        let (prompt, made) = (self.request.prompt, call.hashes.get()?);
        let whole = call
            .whole
            .get_or_init(|| made.whole(spec, prompt.tokens, prompt.text, prompt.seeds));
        whole.as_ref()
    }

    /// Whether this request's binding has a sticky `sessions` rule on the single plan and a
    /// session key, caching the derived key in [`Self::said`] for [`Self::keys`].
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

    /// The key sources of the binding the request resolves to in `spec`. None, with no lookup,
    /// under a document none of whose bindings reads a source ([`AppliedSpec::names_key_source`]).
    /// The model's own lookup answers first (as [`AppliedSpec::key_sources_for`] asks it); where it
    /// finds none under a document that matches on request facts, the request finds it
    /// ([`Self::sources_by_request`]).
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

    /// [`Self::sources`] where no one binding answers for the request's
    /// model: the sources of the binding that takes the request, found by
    /// what a binding's match reads of it ([`Self::matched`],
    /// [`AppliedSpec::key_sources_of`]). Cold and out of line: a request
    /// whose model one binding takes whole never comes here.
    #[cold]
    #[inline(never)]
    fn sources_by_request<'s>(&self, spec: &'s AppliedSpec) -> Option<&'s KeySources> {
        spec.key_sources_of(&self.matched(spec))
    }

    /// What a binding's match reads of the request, in facts that hold nothing else: model, phase,
    /// tenant, priority band, the view's headers and the prompt's size, each as the making states
    /// it ([`RequestMaker::make`], [`matched_of`]; the band as the document makes it,
    /// [`PlaceRequest::stated_band`]). So these facts find the binding the decision finds, with no request made.
    /// A match reads no key and nothing a key changes, so the facts can be stated ahead of the
    /// keys ([`Self::sources_by_request`]).
    ///
    /// Under a document a binding of which matches by estimated uncached tokens, the facts also
    /// state that estimate's inputs, the call's one ([`Self::estimated`]), as the making does.
    pub(super) fn matched(&self, spec: &AppliedSpec) -> RequestFacts<'_> {
        let mut facts = self.matched_whole(spec);
        if spec.engine().matches_by_estimate() {
            self.estimated(spec, &mut facts);
        }
        facts
    }

    /// [`Self::matched`] with no estimate stated: the request's whole
    /// prompt counts as uncached, and no list is asked.
    fn matched_whole(&self, spec: &AppliedSpec) -> RequestFacts<'_> {
        RequestFacts {
            headers: self.shown_unkeyed(spec),
            priority: self.request.stated_band(spec),
            ..matched_of(self.request)
        }
    }

    /// The place of the binding that the request's whole prompt finds
    /// under `spec` ([`Self::matched_whole`]). A request that finds a
    /// binding here can read the spec's target header
    /// (`place::target::number`). That read precedes the call's one
    /// estimate, so this lookup takes none.
    pub(super) fn taker_whole(&self, spec: &AppliedSpec) -> Option<u32> {
        let whole = self.matched_whole(spec);
        spec.engine().binding_position_of(&whole, whole.phase)
    }

    /// The call's one value of the prompt's block hashes, in the call's cell in a placing call,
    /// else in this maker's. The first reader makes it and later ones borrow it: by the block size
    /// of the model the request's list registered under, with no block hashed where the lookup
    /// alone reads the list ([`Self::leaves_hashes`]) or the caller's ring places the request
    /// (`placed`, [`Self::keyed_by_no_block`]). The making ([`RequestMaker::make`]) and the
    /// estimate ahead of it ([`Self::estimated`]) both read it here, so the value is made in one
    /// place.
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
                PromptHashes::under_document(spec, size, prompt.tokens, prompt.text, prompt.seeds)
            }
        })
    }

    #[inline(always)]
    fn block_size_for(&self, spec: &AppliedSpec, model: &str) -> Option<u32> {
        #[cfg(feature = "follower")]
        if let Some(link) = self.asking {
            // A ticket's held blocks were counted, of token ids alone, in the size of the frame
            // that took it: the frame that hands it back states that size, whatever is told since.
            let tokens = self.request.prompt.tokens.is_some();
            let ticket = self.request.ticket.filter(|_| tokens);
            let size = ticket.and_then(|ticket| self.engine.asked_hashed(ticket.id));
            let size = size.or_else(|| spec.view_block_size());
            let size = size.or_else(|| link.hashing_block_size(model));
            return size.or_else(|| self.engine.affinity.local_block_size(model));
        }
        self.engine.affinity.block_size_under(spec, model)
    }

    /// Writes into `facts` ([`Self::matched`]) what the estimate of uncached tokens reads under
    /// `spec` ([`RequestFacts::uncached_tokens`]): the call's one held-block count
    /// ([`Self::held_blocks`]) and its block size. A prompt no making hashed yet is hashed here
    /// into the call's one value, whole and placed on no ring; the making then borrows it. A
    /// request over no list, or with no prompt, leaves `facts` as they are.
    #[cold]
    #[inline(never)]
    fn estimated(&self, spec: &AppliedSpec, facts: &mut RequestFacts<'_>) {
        let prompt = self.request.prompt;
        let listed = !matches!(self.request.lists, WorkerLists::None);
        if listed && (prompt.tokens.is_some() || prompt.text.is_some()) {
            let hashes = self.hashes_of_call(spec, false);
            facts.block_size = hashes.block_size();
            facts.held_blocks = self.held_blocks(spec, hashes);
        }
    }

    /// The leading blocks of the prompt that a worker of the request's list holds by the model's
    /// cache-event index ([`super::overlap::deepest_held`]), which the estimate takes off the
    /// prompt's size ([`RequestFacts::uncached_tokens`]). A pair's or encode request's list is its
    /// prefill list: a prefill computes the prompt. Zero where the index names no worker, and for a
    /// request over no list. The lookup is dated on the engine's clock, as a decision's is.
    ///
    /// # Invariants
    /// - One estimate a call: the first count is kept with the call's hashes and every later
    ///   statement of the request reads it, so a match that found its binding by it finds it again.
    /// - A ticket handed back states its count ([`Self::held_blocks_of_ticket`]; zero if its first
    ///   call took none) and reads no list, so its turn finds the binding that issued it.
    /// - That count is read in this call's block size, which differs from the first call's only
    ///   where the model's workers taught the host another meanwhile.
    /// - A pair's decode decided again reads no list (its prefill moved the record): it states
    ///   [`Self::held_first`], zero where the first call took none, so it finds the first binding.
    /// - A request naming its worker by the target source reads no list and states zero
    ///   ([`Self::carries_number`]): its whole prompt found the binding before the number was read.
    #[cold]
    #[inline(never)]
    pub(super) fn held_blocks(&self, spec: &AppliedSpec, hashes: &PromptHashes) -> u16 {
        if let Some(taken) = hashes.held_blocks() {
            return taken;
        }
        let kept = if self.decode_alone {
            Some(self.held_first)
        } else {
            self.held_blocks_of_ticket()
        };
        if let Some(kept) = kept {
            hashes.keep_held_blocks(kept);
            return kept;
        }
        let lent = match &self.request.lists {
            WorkerLists::Single(lent) => Some(*lent),
            WorkerLists::Pair(lists) => Some(lists.prefill),
            WorkerLists::Encode(lists) => Some(lists.pair.prefill),
            WorkerLists::None => None,
        };
        // A request that names its worker by number is asked no list.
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
        hashes.keep_held_blocks(held);
        held
    }

    /// The count the request's ticket keeps of the call that took it
    /// ([`Tickets::held_blocks`](super::tickets::Tickets::held_blocks)): none for a request that
    /// hands no ticket back, or where the tickets hold none of the request's own under that number.
    /// A placing call's request is its host's own ([`Asker::own`](super::hold::Asker::own)).
    fn held_blocks_of_ticket(&self) -> Option<u16> {
        let ticket = self.request.ticket?;
        let (own, model) = (GatewayId::LOCAL, self.request.model);
        self.engine.tickets.held_blocks(ticket.id, own, model)
    }

    /// Whether the request names its worker by a number under the spec's target source, found and
    /// read as `place::target::number` does (`place::target::named_under`), by the binding its
    /// model or whole prompt finds ([`Self::taker_whole`]). A request that finds none reads no
    /// source; a single request off the plain hash ring names no worker, nor a pair with no side on
    /// it.
    fn carries_number(&self, spec: &AppliedSpec) -> bool {
        let (bindings, request) = (spec.engine(), self.request);
        let found = bindings.binding_position(request.model, request.phase());
        let at = found.or_else(|| self.taker_whole(spec));
        let taken = |canary: &Canary| self.taken_by(spec, canary);
        at.is_some_and(|at| super::place::target::numbered_under(spec, at, request, taken))
    }

    /// Whether `canary`, a canary that each request tells whether it
    /// takes it (`Canary::told_by_request`), takes the request: asked
    /// ahead of the request's making, of the facts stated with no request
    /// made ([`Self::matched_whole`]). Those state the request's tenant
    /// and the view's headers as the making states them, so the request's
    /// decision asks the canary the same and is answered the same.
    pub(super) fn taken_by(&self, spec: &AppliedSpec, canary: &Canary) -> bool {
        canary.takes(&self.matched_whole(spec))
    }

    /// The headers of `spec`'s view that the request carries, each read
    /// off the request: the list a making takes where it holds no key's
    /// text to state a header by ([`shown`]). Made once, and none for a
    /// view that lists no header.
    pub(super) fn shown_unkeyed(&self, spec: &AppliedSpec) -> &[Header<'a>] {
        if spec.view_headers().next().is_none() {
            return &[];
        }
        let read = self.request.headers;
        self.headers
            .get_or_init(|| shown(spec, read, |_| None))
            .as_slice()
    }

    /// Whether the binding found with no request made ([`Self::matched`])
    /// is the one the made `facts` find, under a document that matches on
    /// a fact of the request: the two statements of one request agree. A
    /// debug build asserts it at each making, so a fact a match comes to
    /// read is stated in both places.
    ///
    /// The check reads the header list this making built, not a second
    /// one. Where that list states a header by a key's text, it agrees
    /// with the list read off the request by the document's own word: the
    /// text is that header's whole value
    /// ([`AppliedSpec::hands_keys_whole`]).
    pub(super) fn found_alike(&self, spec: &AppliedSpec, facts: &RequestFacts<'_>) -> bool {
        let engine = spec.engine();
        if !engine.matches_requests() {
            return true;
        }
        let ahead = engine.binding_position_of(&self.matched(spec), facts.phase);
        ahead == engine.binding_position_of(facts, facts.phase)
    }

    /// The request's routing and client's values by its binding's sources in `spec`, with the ring
    /// place `place` answers for the value's text and source (source `None` for the client's value;
    /// [`KeySources::derive_keys`](crate::document::KeySources::derive_keys)). The routing value is
    /// the first source that holds one; the client's value is read only where there is none. A
    /// request its call makes with no key has neither ([`Call::unkeyed`]).
    ///
    /// Values found ahead of this making by [`RequestMaker::states_session_key`] and
    /// [`RequestMaker::states_client_key`] under the same document generation are reused, so no
    /// source is read twice; under another generation both are derived by that document's sources.
    pub(super) fn keys(
        &self,
        spec: &AppliedSpec,
        place: impl FnOnce(&str, Option<KeySource<'a>>) -> Option<u64>,
    ) -> DerivedKeys<'a> {
        let request = self.request;
        // The word is asked of a request its binding's sources key, and
        // never of one its call makes with no key: a value it found is the
        // request's, and where it found none the client's value is read.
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

    /// The profile the request is placed by on a lent ring where no one binding answers for its
    /// model and the model's bindings read the ring by two rules: that of the binding taking the
    /// request, found by what a match reads of it ([`Self::matched`]). The engine asks it on the
    /// model lookup's miss ([`Engine::ring_profiles_by`](crate::engine::Engine::ring_profiles_by)).
    #[cold]
    #[inline(never)]
    fn ring_by_request(&self, spec: &AppliedSpec, phase: Phase) -> Option<usize> {
        spec.engine().asked_ring_of(&self.matched(spec), phase)
    }

    /// The request's keys, the lent `ring` and the request's places on it, by the word of the
    /// profile that decides it. A stage that places a routing value by its own text
    /// ([`Engine::states_key_place`](crate::engine::Engine::states_key_place)) gets that text's
    /// place. The prefix form
    /// ([`Engine::states_head_places`](crate::engine::Engine::states_head_places)) gets where the
    /// lender puts each head ([`LentRing::head_position`]): a routing value a header handed, else
    /// the prompt's heads, deepest first. No ring is lent by a lender that places no head, to a
    /// request with no head, or under any other profile (its stage places by its own). A pair whose
    /// sides read the ring by two words gets each side's own ([`Self::stated_apart`]).
    ///
    /// # Invariants
    /// - A value the request's own id handed names the session alone, and is no head
    ///   ([`RequestFacts::session_key_from_rid`]).
    /// - If the model's first binding asks a request fact, the word is its first ring-reading
    ///   profile; if two of its bindings read the ring by two rules, the request's own binding's.
    /// - The lender is asked at an ask's first making and later makings of that ask reuse the
    ///   answer; a call that asks again makes its request anew and asks the lender again.
    /// - A pair's keys are derived here once, and the lender is asked with them for each word a
    ///   side reads ([`Self::words_apart`]).
    pub(super) fn stated<'w>(
        &'w self,
        spec: &'w AppliedSpec,
        ring: &'a dyn LentRing,
    ) -> Stated<'a, 'w> {
        let request = self.request;
        let (model, phase) = (request.model, request.phase());
        // The two questions are asked of one lookup of the binding. Under
        // a document of two rules for one model that lookup's miss asks
        // the request's own binding.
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
            // A pair whose two sides read the ring by two words: the
            // lender is asked for each word a side reads, with the keys'
            // one derivation.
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
            // The ring is lent where either side has a place.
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

    /// [`Self::stated`] by a stage that places a routing value by its own
    /// text: that text's place on `ring`. `SHADOW` parts the copy a
    /// shadow's statement compiles ([`RequestMaker::shadow_ring`]) from
    /// the live one: a closure called from one place is built into its
    /// caller, so the live statement stays whole inside [`Self::stated`].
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

    /// [`Self::stated`] by the prefix form of the ring, which cuts the
    /// request by `rule`: the places of its heads on `ring`, kept in
    /// `heads`. `SHADOW` as in [`Self::stated_key`].
    #[inline(always)]
    pub(super) fn stated_heads<'w, const SHADOW: bool>(
        &'w self,
        spec: &AppliedSpec,
        ring: &'a dyn LentRing,
        rule: HeadRule<'_>,
        heads: &'w OnceCell<Places>,
    ) -> Stated<'a, 'w> {
        let request = self.request;
        // A routing value a header handed leads the prompt as its one head. A client's value, or
        // one the request's own id handed, places nothing under this form: the prompt's heads
        // place the request.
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
        // The ring is lent with a place: a request that has no head, and
        // one whose lender places none, state nothing and lend nothing.
        let places = heads.as_slice();
        let ring = (!places.is_empty()).then_some(ring);
        (keys, ring, places, None)
    }

    /// The word each side of a pair reads the lent ring by, where the sides read it by two words
    /// (`own`, `decode`: the pair's two profiles), each as a single request of its profile
    /// ([`Word`]). With them, whether this making is the first to ask the lender for the key's own
    /// place and for its place as a head: the answers are kept at the first making, as a single
    /// request's are.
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

    /// [`Self::stated`] for a pair whose sides read the ring by two `words`: each side's places as
    /// a single request of its profile, prefill first. `key_place`, `key_at`: the lender's answers
    /// for the routing value's text as a place and as a head, where this making asked. A side with
    /// no place uses its stage's own ring; a lender that declined a head under two rules is asked
    /// none behind it. Keys stay in `stated`, else every statement would pass through memory.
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
        // Two rules cut two lists: the decode side's stands in its own
        // cell where the prefill side's fills the first. A lender that
        // placed no head for the first is asked about none for the second.
        let second = matches!((prefill, decode), (Word::Heads(_), Word::Heads(_)));
        let declined = second && self.heads.get().is_some_and(|heads| heads.unplaced);
        let decode_places: &[u64] = match (declined, second) {
            (true, _) => &[],
            (false, true) => side(decode, &self.decode_heads),
            (false, false) => side(decode, &self.heads),
        };
        (places, decode_places)
    }

    /// The lent ring and the request's places on it by the word of the binding's canary profile
    /// `canary` alone, for a request that canary takes where its profile reads a hash ring by a
    /// place of its own
    /// ([`Canary::ring_of_its_own`](crate::engine::framework::Canary::ring_of_its_own),
    /// [`super::by_canary::decide`]). `None` where the request is lent no ring, has no place by
    /// that word, or the profile reads the ring by two words: the canary's ring stages then place
    /// by their own rings, as for a host that lends none.
    ///
    /// The key text's place is one cell for every profile ([`Self::stated_key`]). The canary's
    /// heads go in `decode_heads`, as the own profile or its shadow may have cut `heads` by another
    /// rule and a later making of this ask may fall to either side; a canary of this kind stands on
    /// a binding of one profile, which fills that cell by no other road.
    #[cold]
    #[inline(never)]
    pub(super) fn canary_ring<'w>(
        &'w self,
        spec: &AppliedSpec,
        canary: u16,
    ) -> Option<(&'w dyn LentRing, &'w [u64])> {
        let ring = self.request.ring?;
        // The canary profile alone is asked what a deciding profile is.
        let (engine, profiles) = (spec.engine(), (Some(usize::from(canary)), None));
        let (_, ring, places, _) = if engine.key_place_of(profiles) {
            self.stated_key::<true>(spec, ring)
        } else {
            let rule = engine.head_rule_of(profiles)?;
            // A lender that placed no head under another rule of this ask
            // is asked about none under the canary's.
            if self.heads.get().is_some_and(|heads| heads.unplaced) {
                return None;
            }
            self.stated_heads::<true>(spec, ring, rule, &self.decode_heads)
        };
        Some((ring?, places))
    }
}

impl Loaded<'_, '_> {
    /// [`Made::held_blocks`] for a host that makes its requests of frames (a controller): the
    /// leading blocks of the request of `facts` that a worker of `members` holds by the model's
    /// cache-event index ([`super::overlap::deepest_held`]). `facts` hold the frame's block hashes
    /// and the decision's instant. The host takes the count where it decides a single request's
    /// frame, over that frame's list, and states it in the request it makes of the frame.
    ///
    /// A request handing back its own ticket reads no list, as under a placing call: it states its
    /// ticket's count ([`Tickets::held_blocks`](super::tickets::Tickets::held_blocks)), so its turn
    /// finds the binding that issued it. `asker` names the ticket and the gateway whose request it
    /// is.
    #[cfg(feature = "controller")]
    #[cold]
    pub(crate) fn held_blocks_of_frame(
        self,
        members: &super::PoolMembers,
        facts: &RequestFacts<'_>,
        asker: &super::Asker,
    ) -> u16 {
        let ticket = asker.ticket;
        let kept = ticket.and_then(|id| self.tickets.held_blocks(id, asker.gateway, facts.model));
        kept.unwrap_or_else(|| {
            let spec = &self.document.spec;
            let ids = members.records(spec, self.clock()).ids();
            let (pool, workers) = (members.affinity(), members.workers());
            super::overlap::deepest_held(&self.affinity, pool, spec, workers, ids, facts)
        })
    }
}

/// What a request states of a lent ring ([`Made::stated`]): its keys, the
/// ring its decision is lent, its places on it, and a pair's decode side's
/// own places where the two sides are stated apart
/// ([`RequestFacts::decode_ring_positions`]). A statement of one list
/// ([`Made::stated_key`], [`Made::stated_heads`]) holds `None` there.
pub(super) type Stated<'a, 'w> = (
    DerivedKeys<'a>,
    Option<&'a dyn LentRing>,
    &'w [u64],
    Option<&'w [u64]>,
);

/// The words a pair's two sides read a lent ring by
/// ([`Made::words_apart`]), and what the lender is still to be asked.
#[derive(Clone, Copy)]
struct Words<'e> {
    /// The prefill side's word.
    prefill: Word<'e>,
    /// The decode side's word.
    decode: Word<'e>,
    /// A side reads the key's own place, and no making took it yet.
    first_key: bool,
    /// A side reads the heads' places, and no making took them yet.
    first_heads: bool,
}

/// What one profile reads of a ring its request is lent
/// ([`Made::words_apart`]).
#[derive(Clone, Copy)]
enum Word<'e> {
    /// No place of the request's: the profile reads no ring, or reads it
    /// by two words itself.
    Unread,
    /// The place of the routing value's own text.
    Key,
    /// The places of the request's heads, cut by this rule.
    Heads(HeadRule<'e>),
}

/// Whether a routing value from `source` leads a request's prompt under a
/// ring's prefix form: every source but the request's own id, whose value
/// names the session alone. One test for the place the one call states on
/// a lent ring ([`Made::stated`]) and for the word its request carries
/// ([`RequestFacts::session_key_from_rid`]), so the stated place and the
/// stage's own key cannot part where a source gains a kind.
pub(super) fn leads_a_prompt(source: KeySource<'_>) -> bool {
    source != KeySource::Rid
}

/// How many of a request's places on a lent ring its maker keeps in the
/// list itself ([`Places`]).
const HEADS_INLINE: usize = 8;

/// Where a request's heads stand on the ring its caller lends, as the
/// lender answered for each ([`Made::stated`]). As many as [`HEADS_INLINE`]
/// stand in the list itself. A prompt that reaches more boundaries has its
/// list on the heap, made once an ask of the call: the gateway's own
/// policy lists every boundary a prompt reaches
/// (`model_gateway/src/policies/prefix_hash.rs`, lines 172 to 180 at
/// 882be6f4f).
#[derive(Default)]
pub(super) struct Places {
    inline: [u64; HEADS_INLINE],
    /// How many places `inline` holds. `spilled` holds none before they
    /// are eight: it takes those eight with each place behind them.
    len: usize,
    pub(super) spilled: Vec<u64>,
    /// The lender places no head: this list states no place, and a
    /// request with no other place on the ring is lent none.
    pub(super) unplaced: bool,
}

impl Places {
    /// Where a request's heads stand on `ring`, the deepest first: the one
    /// place of `key_at`, the lender's answer for a routing value that
    /// leads the prompt, where the request has one, else its answers for
    /// the heads `rule` cuts of `prompt`, its token ids and its text. A
    /// lender that places no head is asked nothing more, and the list is
    /// then none. `APART` parts the copy a pair's sides stated apart
    /// compile ([`Made::stated_apart`]), and a shadow's own statement with
    /// them ([`RequestMaker::shadow_ring`], by [`Made::stated_heads`]), from
    /// the live one list's: a closure called from one place is built into
    /// its caller, so that statement stays whole inside [`Made::stated`].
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
                // A prompt has a head at each boundary it reaches, and one
                // head where it reaches none: a prompt of more than one
                // head has no more heads than the rule holds boundaries.
                let most = rule.boundaries.len();
                rule.heads(tokens, text, |head| {
                    // A lender that places no head is asked nothing more.
                    if !places.unplaced {
                        places.state(ring.head_position(head), most);
                    }
                });
                places.turn();
            }
        }
        places
    }

    /// The lender's answer for one head, behind those stated so far, of a
    /// list that holds `most` places at the most once it holds a second.
    ///
    /// Built into its caller, where a place the list holds itself is one
    /// test and one write: `len` alone says the list holds it there.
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

    /// Moves the list to the heap with its eight inline places, reserving once for the `most` it
    /// can come to hold: reserving for eight would regrow at each doubling, three more times for a
    /// prompt of 64 heads. A prompt of eight heads or fewer never runs it.
    #[cold]
    #[inline(never)]
    fn leave(&mut self, most: usize) {
        debug_assert!(most > HEADS_INLINE, "a ninth place of {most}");
        self.spilled.reserve_exact(most);
        self.spilled.extend_from_slice(&self.inline);
    }

    /// The list turned round: its heads were stated the shallowest first.
    fn turn(&mut self) {
        if self.spilled.is_empty() {
            self.inline[..self.len].reverse();
        } else {
            self.spilled.reverse();
        }
    }

    /// The places, and none where the lender places no head.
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
    // The lists the ask is lent: the request's own, but for an ask of a
    // pair or of an encode request that is held to its route's rule
    // ([`pair`]).
    fn workers(&self) -> WorkerLists<'_> {
        *self.lists
    }
}

impl Made<'_, '_> {
    /// The lists the ask is lent, where they stand
    /// ([`LendsLists::workers`] hands the same lists by value): the pass
    /// that decides a pair reads its two lists of them and copies none.
    pub(super) fn lists(&self) -> &WorkerLists<'_> {
        self.lists
    }

    /// The ticket the request's host hands back with it, at the ticket's
    /// turn ([`PlaceRequest::ticket`]).
    pub(super) fn ticket(&self) -> Option<Ticket> {
        self.request.ticket
    }

    /// Whether the call's first ask was its request's first: the request
    /// states neither a ticket ([`PlaceRequest::ticket`]) nor an ask made
    /// again ([`PlaceRequest::asked_again`]). Either says that another
    /// call asked the request first, under a document that this call
    /// cannot name.
    pub(super) fn arrived(&self) -> bool {
        self.request.ticket.is_none() && !self.request.asked_again
    }

    /// Whether the call that asked a controller handed the request on
    /// behind a pick that it gave up ([`PlaceRequest::passed`]): its
    /// controller charged that request, and no limit of this engine did.
    pub(super) fn passed(&self) -> bool {
        self.request.passed
    }

    /// Writes `amount` in the cell the call's request lends
    /// ([`PlaceRequest::refusal_amount_kept`]), as the amount a limit's refusal of it names; the
    /// limits' step calls it where it refuses a made request
    /// ([`admitted::charge`](super::admitted::charge)). A request the step refuses ahead of a
    /// making takes the amount from the step's shed (`names_amount`).
    ///
    /// The limit's `refusal` block is named beside it, by that amount
    /// ([`PlaceRequest::refusal_block_kept`]): the block of the admission the binding at `at` names
    /// under the document `own` reads, found by that place with no lookup of its own.
    pub(super) fn refused_for(&self, own: Loaded<'_, '_>, at: u32, amount: Option<LimitAmount>) {
        if let Some(kept) = self.request.refusal_amount_kept {
            kept.set(amount);
        }
        super::refusal::told_at(own, self.request, at, amount);
    }

    /// Writes the scheduler's `refusal` block of the admission
    /// `admission` in the cell that the call's request lends
    /// ([`PlaceRequest::refusal_block_kept`]), under the document `own`
    /// reads. The scheduler's step says it where it holds the request,
    /// for the refusal that the wait may end in, and where it finds the
    /// queue full: it knows its admission by name, so the block costs no
    /// lookup of a binding.
    pub(super) fn held_by(&self, own: Loaded<'_, '_>, admission: &str) {
        super::refusal::told_scheduler(own, self.request, admission);
    }

    /// Whether the call sends to the worker at `place` of `list`, one
    /// worker of a target ([`RequestMaker::sends_to`]). The answer is kept
    /// in `kept`.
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

    /// Whether the request's route's rule `admits` takes `worker`, asked
    /// inside the engine's pass for a retry's one pick
    /// ([`super::PoolMembers::pick_retry`]), and `None` where the rule
    /// panicked. The pass runs under the engine's catch, which counts a
    /// panic as a fault of its own and answers a refusal. The rule's panic
    /// is caught here first and kept, as that of a rule asked inside a
    /// decision is ([`Self::asks`]): the call raises it behind the pass.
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

/// Whether `worker` can be sent to now: ready, and let through by its
/// circuit breaker, on one read of its state. What a caller alone knows of
/// a worker at the instant of a send. The overload veto and the liveness
/// veto are the decision's own, and a pick that lifted one stands.
pub(super) fn ready(worker: &dyn Worker) -> bool {
    ready_by(worker.routing_state())
}

/// [`ready`] by a state its caller read: one read of a worker says its
/// vetoes too.
pub(super) const fn ready_by(state: RoutingState) -> bool {
    state.healthy && state.can_execute
}

/// Whether the decision of `late` is the one its request is judged against its admission at: its
/// call's first ask, or a decision a host asks by itself (`late` is `None`: a host's own maker
/// hands no request). `late` is the request as the engine's own call made it, naming its call.
///
/// # Invariants
/// - The asked-again bit ([`ASKED_AGAIN`]) is the call's, not the thread's: a request placed from
///   inside a decision is judged at its own call's first ask, even inside another call's later ask.
/// - An ask stated as made again ([`PlaceRequest::asked_again`]) with no ticket is no first ask:
///   it was judged at the ask before. A request with a ticket is asked as every ticket's is.
/// - Nor is one behind a charged pick that kept nobody or went unnoted (its road, `behind_pick`
///   or [`super::place::unnoted`], set the bit): charged ahead, where admission has no load limit.
pub(super) fn first_ask(late: Option<&Made<'_, '_>>) -> bool {
    let again = |call: &Call| call.spent.get() & ASKED_AGAIN != 0;
    let stated = |request: &PlaceRequest<'_>| request.asked_again && request.ticket.is_none();
    !late.is_some_and(|made| stated(made.request) || made.of_call.is_some_and(again))
}

/// Whether the call that asks a controller handed the request of `late`
/// to this engine with no answer ([`PlaceRequest::unjudged`]): the
/// admission's step holds such a request under no load limit that reads a
/// report ([`hold::step`](super::hold::step)). Unset where a host asks a
/// decision by itself: its maker states no such word.
pub(super) fn unjudged(late: Option<&Made<'_, '_>>) -> bool {
    late.is_some_and(|made| made.request.unjudged)
}

/// The size of its body that the request of `late` states
/// ([`PlaceRequest::body_tokens`]): what a limit of tokens charges it
/// ([`admitted::charge`](super::admitted::charge)), and no other reader's.
/// Zero where the request states none, and where a host asks a decision
/// by itself: its maker states no such word.
pub(super) fn body_tokens(late: Option<&Made<'_, '_>>) -> u32 {
    late.map_or(0, |made| made.request.body_tokens)
}
