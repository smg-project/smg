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
    request::{matched_of, plain_of, shown, ByKeptName, PlaceRequest, Ticket},
    InProcess, LendsLists, Loaded, WorkerLists,
};
use crate::{
    document::{spec::AppliedSpec, DerivedKey, DerivedKeys, KeySource, KeySources},
    engine::{
        decision::{LimitAmount, MAX_TARGETS},
        decision_engine::{Plain, Request, RequestMaker},
        framework::Canary,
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
    /// The engine that decides: the size of a cache block of the request's
    /// model is read of its record of cache events. The document is the
    /// one each making is handed.
    pub(super) engine: &'a InProcess,
    pub(super) request: &'r PlaceRequest<'a>,
    /// The targets earlier decisions of this call named that could not be
    /// sent to.
    pub(super) missed: &'r [WorkerId],
    /// The lists the decision is lent ([`LendsLists::workers`]): the
    /// request's own. A pair's ask, or one of an encode request that
    /// carries items, behind the decision that had the rule asked of the
    /// pair's two lists is lent the same lists with each side's places
    /// beside it (`pair`).
    pub(super) lists: &'r WorkerLists<'r>,
    /// The places of a single request's list the decision is held to: the
    /// workers the route's rule takes, where the call holds them
    /// ([`Call::admitted`]). `None`: every
    /// place, and for a pair, whose places stand beside its lent lists.
    pub(super) places: Option<&'r [u32]>,
    /// The time left for the decision, in microseconds: the request's own
    /// budget, or what its call has left of it ([`Call::left`]).
    pub(super) budget_micros: u32,
    /// The prompt's block hashes, made at the request's first making and
    /// borrowed by each one after it.
    pub(super) hashes: OnceCell<PromptHashes>,
    /// The call the request is asked in ([`Call`]): the hashes are then
    /// made in its cell, once a call, and `hashes` stays empty. Where the
    /// call says so, the request is made with no routing value and no
    /// client's value, whatever its sources hold ([`Call::unkeyed`]).
    pub(super) of_call: Option<&'r Call<'r>>,
    /// The headers of the document's view that the request carries, made
    /// at the request's first making.
    pub(super) headers: OnceCell<Vec<Header<'a>>>,
    /// The request's routing value in the clear, as the last making
    /// derived it ([`Made::key`]).
    pub(super) key: Cell<Option<&'a str>>,
    /// The generation of the document the maker's word was asked under,
    /// ahead of the request's making
    /// ([`RequestMaker::states_session_key`]): the next making under that
    /// document takes what the word derived ([`Self::said`]) and derives
    /// the routing value no second time ([`Made::keys`]). None where the
    /// word was not asked, and behind the making that took it.
    pub(super) said_under: Cell<Option<u64>>,
    /// The request's routing value as the maker's word derived it, with
    /// its text as its source handed it
    /// ([`KeySources::session`](crate::document::KeySources::session)):
    /// none where no source of the binding holds one. Read where
    /// [`Self::said_under`] names the making's document.
    pub(super) said: Cell<Option<(DerivedKey<'a>, &'a str)>>,
    /// The request's client's value as the maker's second word found it
    /// ([`RequestMaker::states_client_key`],
    /// [`KeySources::client`](crate::document::KeySources::client)), which
    /// is asked behind a first word that found no routing value, under the
    /// same document. The inner none means the request has no value
    /// under the spec's client sources. None where that word was not
    /// asked, and behind the making that took it.
    pub(super) said_client: Cell<Option<Option<&'a str>>>,
    /// The place the engine's lookup lends this request's decision, where
    /// the call's ask ahead of the making ran that lookup and named no
    /// pick (`picked_by_request`, `behind_pick`): the decision is
    /// stated it over the facts this maker makes, and looks its binding
    /// up no second time ([`Self::lent`]). None for every other request.
    pub(super) lent: Cell<Option<usize>>,
    /// Where the request's key stands on the ring its caller lends, taken
    /// at the request's first making and borrowed by each one after it:
    /// none where the request carries no key or is lent no ring.
    pub(super) place: OnceCell<Option<u64>>,
    /// Where the request's heads stand on that ring under the prefix form
    /// of the ring stage: asked of the lender at the request's first
    /// making, like the key's place.
    pub(super) heads: OnceCell<Places>,
    /// Where the request's heads stand on that ring for a pair's decode
    /// side, where the two sides cut a prompt by two rules
    /// ([`Made::stated_apart`]) or the two sides' shadows do (`shadow_heads`):
    /// `heads` holds the prefill side's then. Under a binding of one
    /// profile, where its canary profile cuts the prompt by a rule of its
    /// own, the heads of a request the canary takes
    /// ([`Made::canary_ring`]).
    pub(super) decode_heads: OnceCell<Places>,
    /// The first shadow profile whose heads' places this maker was asked
    /// for ([`RequestMaker::shadow_ring`]): its rule cut `heads`, and a
    /// shadow of another rule is stated its own in `decode_heads`.
    pub(super) shadow_heads: OnceCell<u16>,
    /// The panic of the route's rule where it was asked inside a decision
    /// ([`RequestMaker::sends_to`]): kept for the call, which raises it
    /// again outside the decision (`raise`).
    pub(super) panicked: OnceCell<Box<dyn Any + Send>>,
    /// What a decision was answered on the targets it asked
    /// ([`RequestMaker::sends_to`]): the call's pick takes these answers,
    /// and reads none of those targets again. A noted pick's place stands
    /// here too, on the pick's own read of its worker
    /// ([`Self::pick_read`]).
    pub(super) sent: Cell<Sent>,
    /// The same on the decodes of a pair's targets, by their places in the
    /// decode list: `sent` holds the prefills' then.
    pub(super) decodes: Cell<Sent>,
    /// What a decision was answered on the encoders it placed
    /// ([`RequestMaker::sends_to_encoder`]): the call takes these answers,
    /// and reads none of those encoders again.
    pub(super) encoders: RefCell<Answered>,
    /// The instant of the request's decision with its count on the
    /// engine's clock, where that decision is issued no lease ([`Dated`]):
    /// the send its placement owes states the two.
    pub(super) dated: Dated,
    /// Whether the request is a pair's decode decided again: a target's
    /// prefill was sent already, and its decode alone is asked.
    pub(super) decode_alone: bool,
    /// The count a pair's first call took for the request's estimated
    /// uncached tokens, as the pair's guard keeps it
    /// ([`DecisionGuard::held_blocks`](crate::tracking::DecisionGuard::held_blocks)):
    /// the pair's decode decided again states it and takes no estimate of
    /// its own ([`Self::held_blocks`]). `0` for every other request.
    pub(super) held_first: u16,
    /// Whether a stage of the document the request's decisions run under
    /// reads a request's size: a plain pick's lease sizes the text by it
    /// ([`RequestMaker::prompt_chars`]). A call says it ([`Made::asked`]).
    /// False outside one: the decode entry leases no plain pick.
    pub(super) sized: bool,
    /// Whether each side of the request's pair may be decided inside a
    /// token tree its host lends, as the two lists' words said where the
    /// call asked (`pair::ask`): a request of token ids that states its
    /// entry is then made with no block hashed ([`Self::leaves_hashes`]).
    /// False for every other request, and under a document whose making
    /// leaves no list out.
    pub(super) side_trees: bool,
    /// The kind of source the last making derived the routing value from,
    /// in the clear or not: none where it derived none. None too under a
    /// document no sessions rule of which can override a picker
    /// ([`Engine::a_rule_overrides`](crate::engine::Engine::a_rule_overrides)):
    /// no placement under it states a word. The walk that makes the
    /// request's placement reads it there: a pair's and an encode
    /// request's to judge their sides (`place::states_key_read`), and a
    /// single request's to tell its guard the kind as it is
    /// ([`DecisionGuard::tell_key_from`](crate::tracking::DecisionGuard)).
    pub(super) key_from: Cell<KeyRead>,
    /// The number a pair's request names its decode by, where the decision
    /// counts it behind the prefill it picks ([`Call::named_decode`]): the
    /// request made states it ([`Constraints::target_worker`]). `None` for
    /// every other request.
    pub(super) named_decode: Option<u32>,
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

/// The instant of a made request's decision that is issued no lease, with
/// that instant on the engine's clock in microseconds, as the decision wrote
/// it into its request's facts ([`RequestFacts::now_micros`]): the number a
/// lease of the decision carries as its issue. The send that the decision's
/// placement owes states the lease's number and reads it here
/// (`place::single::owing`), so the instant is counted on the clock once a
/// decision.
///
/// The pass keeps the two where it writes a decision with no lease, and
/// nowhere else: a decision that keeps its lease pays nothing for them.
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

    /// What a request that the crate's own rotation held ahead of its
    /// call's first ask states, with the places it was held to: the
    /// workers its route's rule takes (`hold_ahead`), or the ones that
    /// meet its hard demand, where a copy of it that states none is asked
    /// (`held_to_demand`). `Some` where the request is plain but for those
    /// places, by the one test of a plain request asked with none
    /// ([`plain_of`]). The engine's pass then picks among the workers at
    /// the places, and makes no whole decision
    /// ([`super::single::alone_among`]).
    ///
    /// `None` for every other request. A call's later ask names the
    /// workers the call missed. A request that names its worker is held to
    /// that worker's place by its own count, not by this hold ([`target`]):
    /// a whole decision answers it, as before. A request held under a
    /// host's own picker that takes turns, or by a scorer that orders by
    /// its rows, is a whole decision's too
    /// ([`Call::held_by_rotation`]).
    ///
    /// [`target`]: super::place::target
    pub(super) fn held(&self) -> Option<(Plain, &'r [u32])> {
        let places = self.places?;
        if !self.of_call.is_some_and(|call| call.held_by_rotation) {
            return None;
        }
        plain_of(self.request, self.missed, None).map(|plain| (plain, places))
    }

    /// Keeps the answer of a noted pick's one read of its worker
    /// ([`super::single::noted`]): the pick read the worker at `place`
    /// eligible, so the call's walk sends to it and reads it no second
    /// time ([`Sent`]). A pick that holds no lease is handed on that one
    /// read too.
    ///
    /// A request that states a route's rule keeps nothing: its rule is
    /// asked at the walk, of a worker that is ready. Every request the
    /// rotation held to its rule's workers states one ([`Self::held`]),
    /// and its pick over a list at rest reads no worker. A request it
    /// held to the workers that meet a demand states none, and no pick
    /// of one comes here: the pass answers it whole, by the word of
    /// every document whose call holds one (`held_to_demand`).
    pub(super) fn pick_read(&self, place: u32) {
        if self.request.admits.is_none() {
            let mut sent = self.sent.get();
            sent.keep(place, true);
            self.sent.set(sent);
        }
    }

    /// The bare facts of the plain request `plain` was read of, under
    /// `seed`: what a making states ([`RequestMaker::make`]) of the facts
    /// a whole decision reads where no stage of its profile reads a
    /// request beside its seed and the instant, and its binding asks
    /// nothing beside the profile
    /// ([`AloneAsks::Bare`]).
    /// These are the model and the phase, which name the binding, the seed,
    /// the budget, and what a lease states of a request: the size `plain`
    /// states and the two lengths of its text. The id is the request's own,
    /// which a kept decision is found by.
    ///
    /// Every other fact stands at its default, as a making under such a
    /// place's binding states the keys: it reads no source, so the request
    /// has no routing value and no client's value. No header is read, no
    /// block is hashed and the lender of a ring is asked nothing. A plain
    /// request states no constraint, so none is stated here.
    ///
    /// The seed is its caller's to draw, by the function a making draws it
    /// with ([`fresh_seed`]).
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

    /// Whether the request's making leaves the prompt's block hashes to the
    /// lookup that names the request's holders ([`Self::hashed_whole`]): a
    /// call's request whose caller states an entry for its prompt
    /// ([`Prompt::entry`]), of token ids or of text, over one list, under a
    /// document none of whose stages reads the hashes itself
    /// ([`AppliedSpec::hashes_named_alone`]). The entry is what a token
    /// tree, a placement map or a string tree its host lends is asked by.
    /// Whether the host lends one is not asked here. That lookup reads the
    /// list by an index of cache events and by the record of sent prefixes,
    /// and reads none of it for a request it decides inside a lent tree's
    /// match or a lent placement map. A decision that is handed its
    /// column whole is decided inside a lent tree only for a request that
    /// carries no list, as this rule makes it: one that carries its list
    /// reads the record by it. A request its caller's ring places
    /// is made with no block hashed too, where no stage reads the list
    /// ([`Self::keyed_by_no_block`]): one over one list, and a pair on
    /// both its sides. Every other request is hashed at its making. Under
    /// a lookup of holders a pair's sides read the list in their columns,
    /// and the list of a prompt of more token ids, or of more bytes of
    /// text, than a request's size counts may be what sizes it. The asks
    /// of a call answer alike: its decisions are one document's.
    ///
    /// A pair's request leaves the list too where each of its two lists
    /// says that its side may be decided inside a token tree its host lends
    /// ([`Self::walks_its_sides`]): a side that walks its tree reads none of
    /// the list, and a side that walks none after all asks for it as that
    /// lookup does ([`super::overlap::decide_in_trees`]). A list's word may
    /// turn to yes between two asks of a call. The call's one value of the
    /// prompt's blocks stands as its first making left it, and a request
    /// whose facts hold the list asks for none.
    ///
    /// [`Prompt::entry`]: super::request::Prompt::entry
    fn leaves_hashes(&self, spec: &AppliedSpec) -> bool {
        (self.sized_with_no_list() || self.walks_its_sides())
            && self.request.prompt.entry.is_some()
            && spec.hashes_named_alone()
    }

    /// Whether the request is a pair's each side of which may walk its
    /// tree: both lists' words said yes at its ask ([`Self::side_trees`]),
    /// and its prompt is of token ids a request's size counts. Token ids
    /// alone are walked: a pair's request of text reads the list in its
    /// columns. And a prompt of more ids than a request's size counts may
    /// be sized by its list, as a single request's.
    fn walks_its_sides(&self) -> bool {
        let counted = |tokens: &[u32]| u32::try_from(tokens.len()).is_ok();
        self.side_trees && self.request.prompt.tokens.is_some_and(counted)
    }

    /// Whether the request's making hashes no block that no stage reads:
    /// a call's request over one list or over a pair's two, `placed` on a
    /// ring its caller lends under a document whose hashes a hash ring
    /// keyed by a prefix alone reads
    /// ([`AppliedSpec::hashes_keyed_on_rings_alone`]). Placed, it states a
    /// place there, and a pair one for each of its sides
    /// ([`RequestFacts::decode_ring_positions`]). Such a ring places the
    /// request where the lender put its heads
    /// ([`LentRing::head_position`]) and keys it by no block. A request
    /// the lender placed no head of is keyed on the stage's own ring, by
    /// its blocks: it is hashed at its making. So is a pair one side of
    /// which states no place: that side's ring keys it by its blocks. An
    /// encode request is hashed too: the rule asks nothing of its third
    /// side.
    ///
    /// The call's first making says it for the call's later asks: what it
    /// states of the blocks is the call's one value ([`Call::hashes`]). The
    /// rule relies on a lender that answers alike for every ask of one
    /// call. A call borrows one lender and makes one request, and a lender
    /// answers nothing for a head by its program, not by the head.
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

    /// The sources of the request's key in `spec`, for its making: those
    /// of the binding the request resolves to. Under a document none of
    /// whose bindings reads a source there are none, and no binding is
    /// looked up ([`AppliedSpec::names_key_source`]). Else the model's own
    /// lookup answers first, as [`AppliedSpec::key_sources_for`] asks it,
    /// and a lookup that finds its binding runs nothing else. Where it
    /// finds none, under a document that matches on a fact of the request,
    /// the binding is found by the request ([`Self::sources_by_request`]):
    /// no one binding answers for a model whose first binding asks such a
    /// fact.
    #[inline(always)]
    fn sources<'s>(&self, spec: &'s AppliedSpec) -> Option<&'s KeySources> {
        if !spec.names_key_source() {
            return None;
        }
        let (engine, request) = (spec.engine(), self.request);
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

    /// What a binding's match reads of the request, in facts that hold
    /// nothing else: its model, its phase, its tenant, its priority band,
    /// the headers the view shows and the prompt's size. Each is stated as
    /// the request's making states it ([`RequestMaker::make`]): the
    /// headers are the list that making takes, and the rest is what the
    /// request states of it by itself ([`matched_of`]). So the binding
    /// these facts find is the one the request's decision finds by the
    /// facts made, with no request made for the lookup. A match reads no
    /// key and nothing a key changes, so the facts are stated ahead of the
    /// request's keys too ([`Self::sources_by_request`]).
    ///
    /// Under a document a binding of which matches by a request's
    /// estimated uncached tokens the facts state what that estimate reads
    /// too, the call's one ([`Self::estimated`]): the making states the
    /// same numbers.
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

    /// The call's one value of the prompt's block hashes, out of its cell:
    /// the call's own cell where the maker stands in a placing call, else
    /// this maker's. The cell's first reader makes the value of the
    /// request's prompt, and every later one borrows it: by the block size
    /// of the model the request's list registered under, and with no block
    /// hashed where the lookup alone reads the list
    /// ([`Self::leaves_hashes`]) or the request's caller's ring places it
    /// (`placed`, [`Self::keyed_by_no_block`]).
    ///
    /// The request's making ([`RequestMaker::make`]) and the estimate
    /// stated ahead of it ([`Self::estimated`]) both read the cell here,
    /// so the value's maker stands once in the program: the making's cell
    /// holds the code it held.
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
            let size = self.engine.affinity.block_size(model);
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

    /// States in `facts`, the facts stated with no request made
    /// ([`Self::matched`]), what the request's estimated uncached tokens
    /// read under `spec`, a document a binding of which matches by them
    /// ([`RequestFacts::uncached_tokens`]): the leading blocks of the
    /// prompt that a worker of the request's list holds, a pair's prefill
    /// list and an encode request's, the call's one count
    /// ([`Self::held_blocks`]), and the size those blocks were counted
    /// with. Where no making hashed the prompt yet it is hashed here, into
    /// the call's one value and as its making hashes it: whole, since the
    /// estimate itself reads the list under such a document, and placed on
    /// no ring. The making behind this borrows the value and the count
    /// kept with it.
    ///
    /// A request over no list is estimated whole with no block hashed: no
    /// list is asked for it, and the facts stay as they are. So do those
    /// of a call that states no prompt, whose estimate is zero.
    ///
    /// Out of line and cold: a request under any other document runs none
    /// of it.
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

    /// The leading blocks of the request's prompt that a worker of its
    /// list holds by the model's index of cache events
    /// ([`super::overlap::deepest_held`]): what the estimate of the
    /// request's uncached tokens takes off its prompt's size
    /// ([`RequestFacts::uncached_tokens`]). A pair's list is its prefill
    /// list, of a pair's two lists and of an encode request's three: a
    /// prefill computes the prompt. None where the index names no worker
    /// for the request, and for a request over no list: such a request is
    /// estimated whole.
    ///
    /// One estimate a call. The first count taken is kept with the call's
    /// value of the prompt's hashes (`hashes`), and every later statement
    /// of the request reads that number: the facts stated with no request
    /// made, the making, and a later ask of the call. A match that found
    /// its binding by the number finds it again.
    ///
    /// A request that hands back a ticket of its own is asked no list: it
    /// states the count its ticket keeps ([`Self::held_blocks_of_ticket`]),
    /// the one its first call took and zero where that call took none,
    /// whatever the index learned while the ticket waited. So the ask at a
    /// ticket's turn finds the binding whose admission issued the ticket.
    /// The count is of blocks, read by the size this call counts its own
    /// with: the first call's size, but where the model's workers taught
    /// its host another between the two.
    ///
    /// A pair's decode decided again is asked no list either. It states
    /// the count its pair's guard keeps of the call that placed the pair
    /// ([`Self::held_first`]), zero where that call took none: the pair's
    /// own prefill has moved the record since. So the decode's decision
    /// finds the binding that the pair's first decision found.
    ///
    /// A request that names its worker by the spec's target source
    /// is asked no list either ([`Self::carries_number`]). It states the
    /// count zero. Its whole prompt found a binding before the number
    /// was read. With no estimate, the same binding decides the request.
    ///
    /// The lookup is dated here, on the engine's clock: the list's table
    /// stands by that instant, as it does by a decision's.
    ///
    /// Out of line and cold: a request under a document no binding of
    /// which matches by the estimate runs none of it.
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

    /// The count that the request's ticket keeps of the call that took it
    /// ([`Tickets::held_blocks`](super::tickets::Tickets::held_blocks)):
    /// none for a request that hands no ticket back, and where the file
    /// of tickets holds no ticket of the request's own under that number.
    /// A placing call's request is its host's own, as its word of the
    /// hold says ([`Asker::own`](super::hold::Asker::own)).
    fn held_blocks_of_ticket(&self) -> Option<u16> {
        let ticket = self.request.ticket?;
        let (own, model) = (GatewayId::LOCAL, self.request.model);
        self.engine.tickets.held_blocks(ticket.id, own, model)
    }

    /// Whether the request names its worker by a number under the spec's
    /// target source. The model or the whole prompt finds the binding
    /// ([`Self::taker_whole`]). A request that finds none reads no
    /// source. This is the lookup of `place::target::number`, and the
    /// number is read by the same function (`place::target::named_under`):
    /// a single request whose profile is not the plain hash ring names no
    /// worker, and neither does a pair with no side of that ring. A
    /// request that names one takes no estimate.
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
    fn shown_unkeyed(&self, spec: &AppliedSpec) -> &[Header<'a>] {
        if spec.view_headers().next().is_none() {
            return &[];
        }
        let read = self.request.headers;
        self.headers.get_or_init(|| shown(spec, read, |_| None))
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

    /// The request's routing value and its client's value, by the sources
    /// its binding reads in `spec`, the decision's document, with where the
    /// value a ring places it by stands on a ring, as `place` answers for
    /// that value's text and its source, `None` for the client's value
    /// ([`KeySources::derive_keys`](crate::document::KeySources::derive_keys)).
    /// The routing value is the first source that holds one; none where
    /// the binding reads no source or none holds a value. The client's
    /// value is read only where the request has no routing value: it
    /// places where no session does. A request its call makes with no key
    /// has neither ([`Call::unkeyed`]).
    ///
    /// Where the engine asked ahead of this making whether the request
    /// states a key ([`RequestMaker::states_session_key`]), the routing
    /// value is the one that word derived under the same document: it is
    /// derived once a decision, and a value the word found asks the
    /// binding's sources no second time. Where it asked for the client's
    /// value behind that word ([`RequestMaker::states_client_key`]), the
    /// client's value is the one the second word found: no source is read
    /// a second time. A making under a document of another generation
    /// derives both by that document's own sources.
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
        let headers = ByKeptName::of(request);
        let session = match said {
            Some(_) => None,
            None => sources.session(&headers, request.request_id),
        };
        sources.derive_keys_from(session, headers, place)
    }

    /// The profile the request is placed by on a lent ring where no one
    /// binding answers for its model and the model's bindings read the
    /// ring by two rules: that of the binding that takes the request,
    /// found by what a match reads of it ([`Self::matched`]), as its key's
    /// sources are found ([`Self::sources_by_request`]). The engine says
    /// where that is, on the miss of the model's lookup
    /// ([`Engine::ring_profiles_by`](crate::engine::Engine::ring_profiles_by)).
    ///
    /// Cold and out of line: a request of any other document runs none of
    /// it, and its making holds none of these facts in its own frame.
    #[cold]
    #[inline(never)]
    fn ring_by_request(&self, spec: &AppliedSpec, phase: Phase) -> Option<usize> {
        spec.engine().asked_ring_of(&self.matched(spec), phase)
    }

    /// The request's keys, the ring its decision is lent and where the
    /// request stands on it, by the word of the profile that decides the
    /// request. A stage that places a routing value by its own text
    /// ([`Engine::states_key_place`](crate::engine::Engine::states_key_place))
    /// is stated that text's place, read with the keys. The prefix form of
    /// the ring
    /// ([`Engine::states_head_places`](crate::engine::Engine::states_head_places))
    /// is stated where the lender puts each head of the request
    /// ([`LentRing::head_position`]): the routing value where a header
    /// handed the request one, else the prompt's heads, the deepest first.
    /// A value the request's own id handed names the session alone
    /// ([`RequestFacts::session_key_from_rid`]). A lender
    /// that places no head lends no ring, a request that has no head is
    /// lent none, and a request under any other profile lends none: its
    /// stage places by its own. For a model whose first binding asks a
    /// fact of the request the word is the model's first profile that reads
    /// a ring ([`Engine::ring_profiles`](crate::engine::Engine::ring_profiles)):
    /// a request another profile decides is stated the same places, and
    /// reads them by the same word or none of them. Where two bindings of
    /// such a model read the ring by two rules, the word is the request's
    /// own binding's, found by what a match reads of the request
    /// ([`Self::ring_by_request`]): the request is stated the
    /// places of the profile that decides it.
    /// The lender is asked
    /// at the first making
    /// of one ask of the call, and a later making of that ask borrows
    /// what it answered. A call that asks again makes its request anew,
    /// and asks the lender again.
    ///
    /// A pair's two profiles answer together, and their one list is both
    /// sides'. Where they read the ring by two words no one list is, and
    /// each side is stated its own ([`Self::stated_apart`]). The keys of
    /// such a pair are derived here, once, as every other request's are,
    /// and the lender is asked with them for each word a side reads
    /// ([`Self::words_apart`]).
    ///
    /// `ring` is the ring the request lends. A request that lends none
    /// states no place where it is made ([`RequestMaker::make`]), and asks
    /// nothing here.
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
        // A routing value a header handed leads the prompt: its text is the
        // one head. A client's value places nothing under this form, and
        // neither does a value the request's own id handed: that request
        // is placed by its prompt's heads.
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

    /// The word each side of a pair reads the lent ring by, where the two
    /// sides read it by two words: `own` and `decode` are the pair's two
    /// profiles
    /// ([`Engine::ring_profiles`](crate::engine::Engine::ring_profiles)).
    /// A side's word is the one a single request of its own profile is
    /// stated by. A side that places a routing value by its own text
    /// reads that text's place. A side of the prefix form reads the
    /// places of the request's heads by its own rule. A side that reads
    /// no ring, or reads it by two words itself, reads nothing.
    ///
    /// With the words, whether this making is the first to ask the lender
    /// where the key's own text stands, and where the key stands as a
    /// head: the lender's answers are kept at the first making, as a
    /// single request's are.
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

    /// [`Self::stated`] for a pair whose two sides read the lent ring by
    /// two words (`words`), so that no one list is both sides': each
    /// side's own places, the prefill side's first. Each side is stated
    /// what a single request of its own profile is stated. `key_place` is
    /// where the lender put the routing value's own text, and `key_at`
    /// its answer for that value as a head, where this making asked.
    ///
    /// A routing value that leads the prompt is the one head under every
    /// rule, so two sides of the prefix form then stand at one place. A
    /// side that has no place places by its stage's own ring: its list
    /// is empty ([`RequestFacts::decode_ring_positions`]). So a lender
    /// that places no head leaves the side of the prefix form alone to
    /// its own ring, and under two rules is asked about no head behind
    /// the one it declined.
    ///
    /// The keys are derived in [`Self::stated`] and not here: a statement
    /// that an out-of-line function returns whole passes every request's
    /// statement through memory, a single request's too.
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

    /// What the request states of a lent ring by the word of its binding's
    /// canary profile alone, the profile `canary` of the document: the
    /// ring, and the request's places on it. For a canary profile that
    /// reads a hash ring by a place of its own
    /// ([`Canary::ring_of_its_own`](crate::engine::framework::Canary::ring_of_its_own)),
    /// asked for a request the canary takes, where the canary is asked
    /// ([`super::by_canary::decide`]). The request then stands on the ring
    /// where its deciding profile reads it, and nowhere else.
    ///
    /// `None` where the request is lent no ring, where it has no place on
    /// it by that word, and where the profile reads the ring by two words:
    /// each ring stage of the canary then places by its own ring, as it
    /// does for a host that lends none.
    ///
    /// A place of the key's own text is one place, whichever profile reads
    /// it: the canary shares the cell the binding's own profile and its
    /// shadow read ([`Self::stated_key`]). Its heads stand in a cell of
    /// their own. The binding's own profile, or its shadow, may have cut
    /// the request by another rule into `heads`, and a later making of
    /// this ask may fall to either side of the canary. The cell is the one
    /// a pair's decode side fills: a canary of this kind stands on a
    /// binding of one profile, which fills it by no other road.
    ///
    /// Cold and out of line: a request no such canary takes holds no part
    /// of this.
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
    /// [`Made::held_blocks`] for a host that makes its requests of frames,
    /// a controller: the leading blocks of the request of `facts` that a
    /// worker of `members` holds by the model's index of cache events
    /// ([`super::overlap::deepest_held`]). Such a host takes the count
    /// where it decides a single request's frame, over the list the frame
    /// is decided over, and states it in the request it makes of the
    /// frame. `facts` hold the frame's block hashes and the decision's
    /// instant.
    ///
    /// A request that hands back a ticket of its own is asked no list, as
    /// under a placing call: it states the count its ticket keeps
    /// ([`Tickets::held_blocks`](super::tickets::Tickets::held_blocks)).
    /// `asker` names the ticket and the gateway whose request it is. So
    /// the ask at a ticket's turn finds the binding whose admission issued
    /// the ticket.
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

    /// The list leaves for the heap with the eight places it holds itself:
    /// once, at the size of the `most` places it can come to hold. One
    /// that left at the size of those eight would grow again at each
    /// doubling: three times more for a prompt of 64 heads.
    ///
    /// Out of line and cold: a prompt of eight heads and fewer runs none of
    /// it.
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

    /// Writes `amount` in the cell that the call's request lends, as the
    /// amount that a limit's refusal of it names
    /// ([`PlaceRequest::refusal_amount_kept`]). The limits' step says it where
    /// it refuses a made request
    /// ([`admitted::charge`](super::admitted::charge)). A request that the
    /// step refuses ahead of a making takes the amount from the step's
    /// shed (`names_amount`).
    ///
    /// The limit's `refusal` block is named beside it, by that amount
    /// ([`PlaceRequest::refusal_block_kept`]): the block of the admission
    /// that the binding at `at` names under the document `own` reads. The
    /// step found the admission's limits by that place, so the block costs
    /// no lookup of its own.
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

/// Whether the decision of `late` is its call's first ask, or a decision
/// a host asks by itself: the one a request is judged against its
/// admission at. `late` is the request as the engine's own call made it,
/// which names its call, and the call says where it asks again
/// ([`ASKED_AGAIN`]), off the road of a first ask. A single's decision
/// and a pair's are each handed that request. A host's own maker hands
/// none: its decision is judged.
///
/// The word is the call's own, and no thread's. A stage may place a
/// request, or ask a decision, from inside a decision of its thread:
/// that request is judged at the first ask of its own call, inside
/// another call's later ask too.
///
/// An ask that the request's host states as made again at one attempt
/// ([`PlaceRequest::asked_again`]) is no first ask either: the request
/// was judged at the ask before it. The word counts where the request
/// states no ticket. A ticket handed back is the hold's to take at its
/// turn, so its request is asked as every ticket's is.
///
/// Nor is the decision behind a charged pick that kept nobody, or that
/// the pass could not note, whose road set the call's word
/// (`behind_pick`, `charged_then`, [`unnoted`]): its request was
/// charged ahead of that pick, at a place whose admission states no load limit
/// to judge it against.
///
/// [`unnoted`]: super::place::unnoted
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
