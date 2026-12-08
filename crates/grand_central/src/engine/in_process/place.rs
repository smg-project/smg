//! One call for one request ([`InProcess::place`]): the request's facts
//! made in one place of what its caller states ([`super::request`]), and
//! the worker the request goes to.
//!
//! A caller fills a [`PlaceRequest`] from what it already holds: the model,
//! its worker lists, the prompt, the headers. It names no policy, derives
//! nothing and looks inside no decision. The engine makes the request of it
//! ([`Made`]), under the document that decides:
//!
//! - the routing value and the client's value come from the sources the
//!   document's binding names, read in the caller's headers and in the
//!   request's own id ([`AppliedSpec::key_sources_for`]), with where the
//!   value stands on the hash ring the caller lends
//!   ([`PlaceRequest::ring`]). Under a document a binding of which matches
//!   by a fact of the request, the binding is the request's own, found by
//!   what a match reads of it ahead of its keys
//!   ([`AppliedSpec::key_sources_of`]);
//! - the seed is one no other request of the thread was given
//!   ([`fresh_seed`]);
//! - the prompt's blocks are hashed under its cache partition, at the first
//!   making, or where the lookup of the request's holders reads the list
//!   when no stage reads it itself ([`Made::hashed_whole`]), and never for
//!   a request a place answers ([`RequestMaker::plain`]): such a request is
//!   not made at all. Nor are they hashed for a pair each side of which is
//!   decided inside a token tree its host lends ([`pair::ask`]).
//!
//! A plain request of a place whose whole decision reads of a request its
//! seed and the instant alone is not made either. That decision runs over
//! the request's bare facts ([`Made::bare`]), under a seed drawn as a
//! making draws it.
//!
//! What a binding's match reads of a request is stated in one more place,
//! with no request made ([`Made::matched`]). A request that names its
//! profile, under a document where no one binding answers for its model,
//! has its binding found by those facts ahead of its decision
//! ([`InProcess::place_overriding`]). A debug build asserts at each making
//! that those facts and the facts made find one binding
//! ([`Made::found_alike`]).
//!
//! One thing of the request the engine does not make: the prompt's entry in
//! a tree or a placement map its caller lends. The caller names it
//! ([`Prompt::entry`]), by its own rule for a cache partition, and a
//! decision that reads the tree or the map asks it. That decision stores
//! the prompt there for the first of its targets this call can send to
//! ([`RequestMaker::sends_to`]), and for none where it can send to none.
//!
//! The engine then decides, and takes the first target of the decision that
//! can be sent to: ready ([`ready`]), and admitted by its route's own rule
//! ([`PlaceRequest::admits`]). Where no target of a decision can be sent
//! to, the engine decides again with the workers it could not send to
//! excluded, three decisions a call ([`ASKS`]), and one more behind a
//! first decision that named fewer than four workers, a ring's first or
//! those a rank left in front ([`Call::alone`]). Behind the first decision
//! none of whose targets can be sent to, the later decisions of a request
//! that states a rule are held to the workers the rule takes
//! ([`hold_to_rule`]): those of a single request's list, and those of each
//! of a pair's two, whatever kept its targets from being sent to, and
//! where a pair's first decision shed the request as saturated. Under a
//! picker that takes turns, or a scorer that orders by its rows, a single
//! request whose rule refuses a worker
//! of its list and takes another is held so ahead of its first decision,
//! but for one exception named there (`ruled`). Under such a picker its
//! turn goes among the workers the rule takes, and it takes no turn of
//! the whole list. Under such a scorer its figure counts no worker the
//! rule refuses. The
//! caller is answered a [`Placement`], which it keeps with the request, or
//! the reason there is none ([`Unplaced`]).
//!
//! A single request that names its worker, under a document whose binding
//! says which header names it, is held to that one worker and goes to no
//! other ([`target`]). A pair that names its worker is held so on each
//! side whose profile is the hash ring keyed by no prefix. Where its
//! prefill's is another, each decision counts the decode's number behind
//! the prefill it picks.
//!
//! A request with a pair's two lists is placed a target at a time over both
//! its workers ([`pair`]). Its later decisions are held to the workers the
//! rule takes on each list, as a single request's are to those of its one.
//!
//! A request with an encode request's three lists is placed the same way:
//! a decision names its pair and each item's encoder, and the request is
//! placed where its pair's two workers and every encoder can be sent to
//! ([`encode`]), three decisions a call at most. Its later decisions are
//! held to the workers the rule takes on each of its pair's two lists, as
//! a pair's are, with the items it carries or with none.
//!
//! A pair's decode decided again behind its prefill is placed by the same
//! read of a worker, over the decodes that decision names
//! ([`decode_again`]). Its caller states the request again, and the
//! request is made of that anew: its routing value derived and its prompt's
//! blocks hashed a second time.
//!
//! A host that runs under a controller asks the controller for a single
//! request's worker, for a pair's and for an encode request's over its
//! link, in two halves around the wait (`InProcess::place_asked`, under
//! the feature `follower`), and this call decides the request where the
//! controller gives no answer. Such a host places by one call whether it
//! holds an answer or none ([`InProcess::place_by`]), which every build of
//! this engine declares.
//!
//! [`Prompt::entry`]: super::request::Prompt::entry
//! [`ASKS`]: super::call::ASKS

#[cfg(feature = "follower")]
mod asked;
mod decode_again;
mod encode;
mod overriding;
mod pair;
mod single;
pub(crate) mod target;

use std::{
    any::Any,
    cell::Cell,
    future::Future,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    sync::Arc,
    time::Instant,
};
#[cfg(not(feature = "follower"))]
use std::{convert::Infallible, fmt, marker::PhantomData};

use smg_worker::{identity::basic::Worker, registry::Generation};

#[cfg(feature = "follower")]
pub use self::asked::{Asked, DecodeAsked};
use self::single::{drawn_ahead, key_ahead, owing_ahead, place_ahead, single};
use super::{
    call::{Call, Named, ASKED_AGAIN},
    document::SingleFirst,
    encode::{splits, EncodeLists},
    made::{leads_a_prompt, ready, Made, Sent, Stated},
    request::{matched_of, plain_of, shown, ByKeptName, PlaceRequest, Ticket},
    sheds::Owed,
    unplaced::{GivenUp, Turn, Unplaced},
    InProcess, Loaded, WorkerLists,
};
use crate::{
    document::{
        spec::{AppliedSpec, DecodePick},
        KeySource,
    },
    engine::{
        decision::{
            Decision, PairSide, Pick, ShedReason, Target, ADMITS, ENCODE_ITEMS, MAX_TARGETS,
        },
        decision_engine::{
            AlonePick, DecideOutcome, DecisionRefused, Plain, Request, RequestMaker, TextKey,
            TokenKey,
        },
        framework::{admission::FIRST, AloneAsks, PAIR_CANARIES},
        in_process::lists::LentList,
        prompt_hashes::{prompt_bytes_of, prompt_chars_of, PromptHashes},
        records::worker_id,
        sticky_sessions::{DecodeVerdict, SessionVerdict},
        view::{Constraints, Header, Identity, Phase, RequestFacts, WorkerId},
    },
    fresh_seed,
    policies::consistent_hashing::LentRing,
    store::GatewayId,
    tracking::{
        lease::ReleaseReason, placement::KeyReads, DecisionGuard, Encoders, KeyRead, Placement,
    },
};

impl<'a> Made<'_, 'a> {
    /// [`RequestMaker::make`] behind what the request states of a lent
    /// ring (`stated`): the request's facts and its constraints. In line
    /// in its two callers: the making of a request that lends no ring, and
    /// of one that lends a ring.
    #[inline(always)]
    fn request_of<'w>(&'w self, spec: &'w AppliedSpec, stated: Stated<'a, 'w>) -> Request<'w> {
        let request = self.request;
        let (keys, ring, places, decode_places) = stated;
        let session_key = keys.session.map_or(Identity::NONE, |derived| derived.key);
        self.key.set(session_key.plain);
        // The kind of the key's source is kept where a sessions rule of the
        // document can override a picker. Under any other document no side
        // states a word, and the walk asks nothing for a key.
        let overridden = keys.session.filter(|_| spec.engine().a_rule_overrides());
        let from = overridden.map(|derived| KeyRead::of(derived.source));
        self.key_from.set(from.unwrap_or(KeyRead::NONE));
        // The headers the document's view shows a stage, each named by its
        // place in that list. A value that is not text is passed over. A
        // view that lists no header states none: no list is made for it,
        // and the request's keys are not asked.
        let headers: &[Header<'_>] = if spec.view_headers().next().is_none() {
            &[]
        } else {
            // The header the routing value came from was read for the key.
            // Where the key's text is that header's whole value, the text
            // states the header and the header is read no second time.
            let whole = keys.session.filter(|_| spec.hands_keys_whole());
            let own = whole.and_then(|derived| match derived.source {
                KeySource::Header(name) => derived.key.plain.map(|text| (name, text)),
                KeySource::Rid => None,
            });
            let made = match own {
                // Nothing of the key is handed to this list's maker: a
                // request with no key pays nothing for the other's road.
                None => self
                    .headers
                    .get_or_init(|| shown(spec, request.headers, |_| None)),
                Some((from, text)) => self.headers.get_or_init(move || {
                    shown(spec, request.headers, move |name| {
                        (from == name).then_some(text)
                    })
                }),
            };
            made.as_slice()
        };
        let mut facts = RequestFacts {
            model: request.model,
            // The partition's, with a prompt or with none: a plugin's view
            // states the seed of a request that carries no block too.
            namespace_seed: request.prompt.seeds.partition,
            phase: request.phase(),
            // The text where the host hands it, else the fingerprint it
            // states: zero is the absent key's.
            tenant: request
                .tenant
                .map_or_else(|| Identity::hashed(request.tenant_hash), Identity::plain),
            priority: request.priority,
            streaming: request.streaming,
            max_output_tokens: request.max_output_tokens,
            // A key that leaves in the clear is the one the placement names,
            // and its caller counts the request under it on its worker: the
            // count a capped sessions rule reads off the list's records.
            session_counted: session_key.plain.is_some(),
            session_key,
            // The one place the word is set: the prefix form of a ring
            // reads it, and places such a request by its prompt.
            session_key_from_rid: keys
                .session
                .is_some_and(|derived| !leads_a_prompt(derived.source)),
            client_key: keys.client_key,
            ring,
            ring_positions: places,
            decode_ring_positions: decode_places,
            attempt: request.attempt,
            tried: request.tried,
            budget_micros: self.budget_micros,
            headers,
            media: request.media,
            seed: fresh_seed(),
            ..RequestFacts::default()
        };
        let (tokens, text) = (request.prompt.tokens, request.prompt.text);
        if spec.reads_no_block() {
            // Nothing under the document reads a block of a request: no
            // hashes' value is made and no cell is filled, and no model's
            // block size is looked up. The prompt's sizes are written as
            // that value writes them.
            let (sized, seeds) = (spec.needs().prompt_size, request.prompt.seeds);
            PromptHashes::sizes_into(&mut facts, tokens, text, sized, seeds);
        } else if tokens.is_some() || text.is_some() {
            // Whether the request's caller's ring places it, under a
            // document whose prefix rings alone read the hashes. The
            // document's word is asked first: under any other document no
            // place is read. A pair whose sides are stated apart is placed
            // where each side states a place: a side that states none is
            // keyed by its blocks, on its stage's own ring. The answer is
            // one bit, made ahead of the cell: read by the cell's maker,
            // the ring and its places cost every made request 23 to 27
            // instructions.
            let placed = spec.hashes_keyed_on_rings_alone()
                && ring.is_some()
                && !places.is_empty()
                && decode_places.is_none_or(|places| !places.is_empty());
            // Under the decision's own document, as the keys are.
            let hashes = self.hashes_of_call(spec, placed);
            hashes.write_to(&mut facts);
            // Under a document a binding of which matches by a request's
            // estimated uncached tokens, what a worker holds of the hashes
            // just written is stated beside them, out of line: the call's
            // one count, taken here where no statement of the request took
            // it yet. A request hashed under any other document pays this
            // one test of the engine's word.
            if spec.engine().matches_by_estimate() {
                facts.held_blocks = self.held_blocks(spec, hashes);
            }
        }
        // The document's word, like the keys: read from the generation
        // that decides. A request over one list, or over none, states no
        // later decode whatever its caller says: the word is a pair's, as
        // the plain test reads it. An encode request whose decode is held
        // to the ones that take images, by its demand or by the preference
        // of references beside pixels, states none either: a decode asked
        // again reads no image fact. Nor does one that leaves a part of
        // its hard demand to its encoders: a decode asked again takes no
        // items and would hold the decode to the whole. A pair held to the
        // two workers it names states none, and neither does one whose
        // decision counts the number its decode is named by: a decode asked
        // again would be picked by the pair's routing value. The holds are
        // read last, so a request that asks no decode again reads none of
        // them.
        let later = request.asks_decode_again()
            && spec.decode_pick() == DecodePick::AfterPrefill
            && !self.of_call.is_some_and(|call| call.named == Named::Both)
            && self.named_decode.is_none()
            && !request.encode.is_some_and(|items| {
                items.holds_decode_to_images(request.media.holds_pixels())
                    || splits(&items, request.demands)
            });
        // A binding found ahead of a making is found by the facts stated
        // there, and the decision finds one by the facts made here.
        debug_assert!(
            self.found_alike(spec, &facts),
            "the facts stated with no request made find the binding the made request finds"
        );
        Request {
            id: request.request_id.map_or(&[], str::as_bytes),
            facts,
            constraints: Constraints {
                excluded: self.missed,
                places: self.places,
                decode_later: later,
                counted_on_decode: request.counted_on_decode,
                demands: request.demands,
                target_worker: self.named_decode,
                ..Constraints::default()
            },
        }
    }
}

impl RequestMaker for Made<'_, '_> {
    fn model(&self) -> &str {
        self.request.model
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        // The request's place is taken at the first making: a later one
        // asks the ring nothing, and nothing is hashed again. A request
        // that lends no ring states no place, and it is made apart from
        // one that lends a ring: no statement of a ring meets its making.
        match self.request.ring {
            None => self.request_of(spec, (self.keys(spec, |_, _| None), None, &[], None)),
            Some(ring) => self.request_of(spec, self.stated(spec, ring)),
        }
    }

    fn shadow_ring<'w>(
        &'w self,
        spec: &'w AppliedSpec,
        shadow: u16,
    ) -> Option<(&'w dyn LentRing, &'w [u64])> {
        let ring = self.request.ring?;
        // The shadow profile alone is asked what a deciding profile is.
        let (engine, profiles) = (spec.engine(), (Some(usize::from(shadow)), None));
        let (_, ring, places, _) = if engine.key_place_of(profiles) {
            self.stated_key::<true>(spec, ring)
        } else {
            let rule = engine.head_rule_of(profiles)?;
            // A pair's two sides' shadows may cut the request by two
            // rules: two sides, so two rules at most. The first to ask
            // fills `heads`; one of another rule fills the decode side's
            // list, which no live side fills where a shadow asks. A
            // routing value that leads the prompt is asked of the lender
            // once a rule.
            let first = usize::from(*self.shadow_heads.get_or_init(|| shadow));
            let heads = match engine.head_rule_of((Some(first), profiles.0)) {
                Some(_) => &self.heads,
                // A lender that placed no head under the first rule is
                // asked about none under the second.
                None if self.heads.get().is_some_and(|heads| heads.unplaced) => return None,
                None => &self.decode_heads,
            };
            self.stated_heads::<true>(spec, ring, rule, heads)
        };
        Some((ring?, places))
    }

    // What its ask finds the request to state ([`plain_of`]): the ask's
    // missed targets and its places are the ones this request is made
    // with.
    fn plain(&self) -> Option<Plain> {
        plain_of(self.request, self.missed, self.places)
    }

    // By the sources its binding names in the decision's document, read
    // as the making reads them ([`Self::keys`]): a request its call makes
    // with no key states none, and neither does one whose binding names no
    // source. What is derived here is kept for that making.
    fn states_session_key(&self, spec: &AppliedSpec) -> bool {
        let request = self.request;
        if self.of_call.is_some_and(|call| call.unkeyed) {
            return false;
        }
        let Some(sources) = spec.key_sources_by_lookup(request.model, request.phase()) else {
            return false;
        };
        let session = sources.session(&ByKeptName::of(request), request.request_id);
        self.said.set(session);
        self.said_under.set(Some(spec.generation()));
        session.is_some()
    }

    // By the client sources its binding names in the decision's document,
    // read as the making reads them ([`Self::keys`]): a request its call
    // makes with no key states none, and neither does one whose binding
    // names no source. The engine asks behind a first word that found no
    // routing value, under the same document, and what is found here is
    // kept for that making.
    //
    // Out of line: the short path asks it at a ring's place alone, and its
    // body stays out of every other pick's code.
    #[inline(never)]
    fn states_client_key(&self, spec: &AppliedSpec) -> bool {
        let request = self.request;
        if self.of_call.is_some_and(|call| call.unkeyed) {
            return false;
        }
        let Some(sources) = spec.key_sources_by_lookup(request.model, request.phase()) else {
            return false;
        };
        let client = sources.client(&ByKeptName::of(request));
        self.said_client.set(Some(client));
        client.is_some()
    }

    // The id the request made states, read where its caller stated it: no
    // request is made for it.
    fn request_id<'w>(&'w self, _: &'w AppliedSpec) -> &'w [u8] {
        self.request.request_id.map_or(&[], str::as_bytes)
    }

    // The id its host states for a kept decision alone: the word it
    // stated, or else the value of the header it named, read here and
    // nowhere ahead of the call.
    fn explain_id(&self) -> &[u8] {
        let request = self.request;
        match (request.explain_id, request.explain_id_header) {
            (Some(id), _) => id.as_bytes(),
            (None, Some(name)) => request.headers.header(name).unwrap_or(&[]),
            (None, None) => &[],
        }
    }

    // Asked where a plain request's pick is leased, ahead of its making:
    // the hashing counts the text of a request that is made, so a text is
    // passed over once. The lease is its decision's document's, and so is
    // the flag: the engine may hold another document in force by now.
    fn prompt_chars(&self) -> u32 {
        let prompt = self.request.prompt;
        prompt_chars_of(prompt.tokens, prompt.text, self.sized)
    }

    // The text's bytes, for the same lease: its length is at hand.
    fn prompt_bytes(&self) -> u32 {
        let prompt = self.request.prompt;
        prompt_bytes_of(prompt.tokens, prompt.text)
    }

    // The caller's own naming, handed on: nothing else reads the field.
    fn token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        self.request.prompt.entry?.token_key(page)
    }

    fn text_key(&self) -> Option<TextKey<'_>> {
        self.request.prompt.entry?.text_key()
    }

    // The walk's own read of a target, made ahead of the walk for the
    // write of where the prompt went, a lent tree's, a lent placement
    // map's or the record's: each worker of the target ready, and admitted
    // by the route's rule, which is asked of a worker that is ready and of
    // no other. A single request's target is its one worker, and a pair's
    // is its prefill and its decode, in a pair's two lists or an encode
    // request's.
    //
    // A rule that panics here panics inside a decision, where the engine's
    // own catch would answer it as a decision that faulted. It is the
    // caller's rule, and its panic is the caller's: the panic is kept, no
    // later target is asked or stored, and the call raises it again behind
    // the decision ([`raise`]). The walk catches the rule's panic the same
    // way where it asks ([`walk`]).
    //
    // Each answer is kept ([`Sent`]), a pair's by its side: the call's pick
    // takes it, so a worker is read and its rule asked once a decision. A
    // pair's targets share workers, their prefill first of all: one that
    // an earlier target was asked of answers as it did.
    fn sends_to(&self, target: &Target) -> bool {
        match self.request.lists {
            WorkerLists::None => true,
            WorkerLists::Single(list) => self.asks(list, target.position, &self.sent),
            WorkerLists::Pair(lists) | WorkerLists::Encode(EncodeLists { pair: lists, .. }) => {
                let side = |list: LentList<'_>, place: u32, kept: &Cell<Sent>| {
                    let held = kept.get().answer(place);
                    held.unwrap_or_else(|| self.asks(list, place, kept))
                };
                target.pair.is_some_and(|pair| {
                    (self.decode_alone || side(lists.prefill, target.position, &self.sent))
                        && side(lists.decode, pair.decode_position, &self.decodes)
                })
            }
        }
    }

    // The call's own read of an encoder a decision placed, made ahead of
    // that read for the write of where the prompt went: ready, on one read
    // of its state. The route's rule is asked of no encoder. The answer is
    // kept ([`Answered`]) and the call takes it, so an encoder is read once
    // a decision, however many the request's items are placed on.
    fn sends_to_encoder(&self, position: u32) -> bool {
        let WorkerLists::Encode(lists) = &self.request.lists else {
            return true;
        };
        let kept = self.encoders.borrow().answer(position);
        kept.unwrap_or_else(|| {
            let worker = lists.encoders.workers.get(position as usize);
            let sendable = worker.is_some_and(|worker| ready(worker.as_ref()));
            self.encoders.borrow_mut().0.push((position, sendable));
            sendable
        })
    }
}

/// A controller's answer to one request, on a build with no client of a
/// controller (the feature `follower` off). No call makes one there, and
/// the type has no value: it stands so that a host writes its placing
/// path once ([`InProcess::place_by`]). Where a client is built, this name
/// is the answer `InProcess::place_asked` waits for, and a build with one
/// holds everything this one declares.
#[cfg(not(feature = "follower"))]
pub struct Asked<'k, G> {
    /// No value of this type exists.
    never: Infallible,
    /// What the built type borrows of its host.
    borrows: PhantomData<&'k G>,
}

#[cfg(not(feature = "follower"))]
impl<G> fmt::Debug for Asked<'_, G> {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.never {}
    }
}

#[cfg(not(feature = "follower"))]
impl<G: Generation> Asked<'_, G> {
    /// Whether the controller's answer is its own refusal of the request.
    /// Never called: no answer stands on this build.
    #[must_use]
    pub fn refused(&self) -> bool {
        match self.never {}
    }
}

/// Whether the route's own rule admits `worker` ([`PlaceRequest::admits`]):
/// every worker, for a request that states none.
fn admitted(request: &PlaceRequest<'_>, worker: &dyn Worker) -> bool {
    request.admits.is_none_or(|admits| admits(worker))
}

/// Whether `request` can be sent to `worker` now: the worker is ready
/// ([`ready`]) and its route's own rule admits it. The rule is asked of a
/// worker that is ready, and of no other.
pub(super) fn sendable(request: &PlaceRequest<'_>, worker: &dyn Worker) -> bool {
    ready(worker) && admitted(request, worker)
}

/// The refusal of a request this call does not place, by name: the shed a
/// decision answers for what no stage of it runs.
const fn declined(stated: &'static str) -> Unplaced {
    Unplaced::Shed {
        reason: ShedReason::PolicyDeclined,
        emptied_by: stated,
        retry_after_secs: 1,
        side: None,
    }
}

/// The engine's one decision for `made` ([`InProcess::decide_at`]): the
/// place it answers, or `None` with its whole decision written into
/// `whole`, the room its caller keeps ([`Loaded::decide_into`]); and the
/// instant it was dated at. A place dates nothing: no clock is read for
/// it, but for the record of one that is kept as a sample
/// ([`InProcess::explained`]). A single's ask and a pair's decide here,
/// three lists with no item
/// stated among the pairs. An encode request's items are decided with its
/// pair in one call ([`Loaded::decide_encode_into`]), and a decode decided
/// again is asked through its guard ([`decode_again`]).
///
/// `plain` is what the ask found the request to state ([`plain_of`]),
/// where the decision is to ask one pick for the request's place first.
/// `None` asks no such pick: the request is not plain, its ask picked for
/// the place ahead of this decision ([`place_ahead`]), or it is a pair's,
/// whose place no one pick decides. A request held ahead to the workers
/// its route's rule takes is not plain: the decision asks `made` of the
/// hold, and picks among those workers ([`Made::held`]). A retry is not
/// plain either: on the call's first ask the decision asks `made` what
/// the retry states, and picks among the workers its rule takes, off the
/// workers it tried ([`Made::retried`]).
///
/// The engine's catch is built into each ask of the call
/// ([`InProcess::caught`]), and the decision's pass stands behind it in
/// one function of its own ([`decide_pass`]), which takes its words as a
/// function's arguments. Where the catch held the pass as its closure,
/// the compiler's own count of the pass's size said where the pass
/// stood. Built into this function it kept the catch's words beside its
/// own: 11 to 18 instructions more on a decision the call placed. A pass
/// that grew past the count stood out of line as the closure and read its
/// words out of its ask's frame: 18 to 34 instructions more. Both are
/// counted with Callgrind.
#[inline]
pub(super) fn decide(
    engine: Loaded<'_, '_>,
    made: &Made<'_, '_>,
    plain: Option<Plain>,
    whole: &mut Option<(DecideOutcome, bool)>,
) -> Result<(Option<AlonePick>, Option<Instant>), DecisionRefused> {
    let dated = Cell::new(None);
    let alone = engine.caught(|| decide_pass(engine, made, plain, &dated, whole))?;
    Ok((alone, dated.get()))
}

/// The pass of [`decide`] behind its catch ([`Loaded::placed_or`]), over
/// the request as the engine's own call made it. `dated` takes the instant
/// the decision is dated at, where the pass reads the clock.
///
/// Out of line, whatever its size: the one function the call's asks
/// share.
#[inline(never)]
fn decide_pass(
    engine: Loaded<'_, '_>,
    made: &Made<'_, '_>,
    plain: Option<Plain>,
    dated: &Cell<Option<Instant>>,
    whole: &mut Option<(DecideOutcome, bool)>,
) -> Result<Option<AlonePick>, DecisionRefused> {
    let clock = || {
        let now = Instant::now();
        dated.set(Some(now));
        now
    };
    engine.placed_or(made, Some(made), || plain, clock, whole)
}

/// The pick of a whole decision, or why the decision placed nothing: its
/// shed, with the reason and the stage that left nobody, or its queue. A
/// queue is answered as queued whatever number it names. A controller's
/// answer is read here, and the asked call's second half reads its queue
/// again for a host that holds requests. A decision of this engine's own
/// is read by [`picked_own`].
pub(super) fn picked(decision: &Decision) -> Result<&Pick, Unplaced> {
    match decision {
        Decision::Pick(pick) => Ok(pick),
        Decision::Shed(shed) => Err(Unplaced::Shed {
            reason: shed.reason,
            emptied_by: shed.emptied_by,
            retry_after_secs: shed.retry_after_secs,
            side: shed.side,
        }),
        Decision::Queue(_) => Err(Unplaced::Queued),
    }
}

/// [`picked`] of a decision this engine made itself, as its own walk of a
/// decision's targets reads it. A queue there is the hold of an admission
/// of the engine's own spec: it hands the ticket on ([`Unplaced::Held`]),
/// and the engine's calls of a ticket know it.
fn picked_own(decision: &Decision) -> Result<&Pick, Unplaced> {
    match decision {
        Decision::Pick(pick) => Ok(pick),
        Decision::Queue(queue) => Err(Unplaced::Held(Ticket {
            id: queue.ticket,
            max_wait_micros: queue.max_wait_micros,
        })),
        Decision::Shed(_) => picked(decision),
    }
}

/// The two verdicts of a routing key that `decision` carries, and `None`
/// where it placed nobody. The first is the profile of the pick where the
/// pick's own verdict, its first side's, is one of the key. The second
/// says whether the pair of the pick's first target carries one for the
/// decode side.
#[inline(always)]
fn key_verdicts(decision: &Decision) -> Option<(Option<u16>, bool)> {
    let pick = decision.pick()?;
    let first = (pick.session_verdict != SessionVerdict::None).then_some(pick.trace.profile);
    let decode = pick.targets.first().and_then(|target| target.pair);
    let decode = decode.is_some_and(|pair| pair.decode_verdict != DecodeVerdict::NONE);
    Some((first, decode))
}

/// States what the placement of a pair or of an encode request states of
/// its request's routing key ([`Placement::key_read`]) into the guard its
/// walk made for it ([`Placement::taken`]): where the last making derived
/// the key from a source, the kind of that source for each side whose
/// decision carries a verdict of the key under a picker of the profile's
/// own ([`key_read_into`]).
///
/// `from` is the maker's own cell, read here and not ahead of the walk: a
/// request with no key pays one test of it, and its ask carries nothing
/// across the walk for the word. A keyed request pays that one test too
/// under a document no sessions rule of which can override a picker: its
/// making kept no source.
///
/// A single request's walk states nothing here: its guard is told the
/// cell's kind beside its profile's word
/// ([`DecisionGuard::tell_key_from`]), and its placement reads the
/// decision's verdict where it is asked.
#[inline(always)]
fn states_key_read(
    engine: Loaded<'_, '_>,
    request: &PlaceRequest<'_>,
    held: &mut DecisionGuard<&'static InProcess>,
    from: &Cell<KeyRead>,
) {
    let from = from.get();
    if from != KeyRead::NONE {
        key_read_into(engine, request.model, held, from);
    }
}

/// [`states_key_read`] of a request whose key came `from` a source: the
/// word of the decision `held` holds, written into it. A side states
/// `from` where its decision carries a verdict of the key
/// ([`key_verdicts`]), so its sessions rule read it, and the side's picker
/// picks by itself, so the rule stands over it as an override
/// ([`Engine::placed_by_rule`](crate::engine::Engine::placed_by_rule) says
/// which pickers leave the placement to the rule). A decision that placed
/// nobody is stated nothing: its guard was made with no word.
///
/// Out of line: a request with no key holds nothing of it. A pair's
/// decode side is judged one call further out
/// ([`decode_key_read_into`]), so a request whose decode side carries no
/// verdict saves no register for that side's lookup.
#[inline(never)]
fn key_read_into(
    engine: Loaded<'_, '_>,
    model: &str,
    held: &mut DecisionGuard<&'static InProcess>,
    from: KeyRead,
) {
    let Some((first, decode)) = key_verdicts(held.decision()) else {
        return;
    };
    let framework = engine.document.spec.engine();
    let first = first.is_some_and(|position| !framework.placed_by_rule(position));
    let first = if first { from } else { KeyRead::NONE };
    if decode {
        return decode_key_read_into(engine, model, held, from, first);
    }
    held.set_key_read(KeyReads::of([first, KeyRead::NONE]));
}

/// [`key_read_into`] of a pair whose decode side carries a verdict of the
/// key: that side is judged under the profile that ran it, and both
/// sides' words are written, `first` as its caller judged it. The profile
/// is the one the model's lookup answers, the lookup that labels the side
/// first ([`pair::decode_label_under`]): the one the binding of `model`
/// names for the side
/// ([`Engine::decode_profile_of`](crate::engine::Engine::decode_profile_of)),
/// and the canary's for a pair the binding's canary decided
/// ([`Engine::canary_decode`](crate::engine::Engine::canary_decode)): one
/// test under a spec no pair binding of which names a canary.
///
/// Where that lookup answers none, a request's facts choose among the
/// model's pair bindings, and the walk borrows what a lookup by the
/// request reads. The side states nothing here then: the call states its
/// word behind the walk, where it labels the side by the request.
#[inline(never)]
fn decode_key_read_into(
    engine: Loaded<'_, '_>,
    model: &str,
    held: &mut DecisionGuard<&'static InProcess>,
    from: KeyRead,
    first: KeyRead,
) {
    let framework = engine.document.spec.engine();
    let named = framework.seat_flags() & PAIR_CANARIES != 0;
    let pair = || held.decision().pick()?.targets.first()?.pair;
    let canary = named && pair().is_some_and(|pair| pair.decode_placing.under_canary());
    let position = if canary {
        framework.canary_decode(model)
    } else {
        framework.decode_profile_of(model)
    };
    let overrides = position.is_some_and(|position| !framework.placed_by_rule(position));
    let decode = if overrides { from } else { KeyRead::NONE };
    held.set_key_read(KeyReads::of([first, decode]));
}

/// The workers of one target, as its caller's lists hold them: the worker
/// the request goes to, and a pair's decode.
pub(super) type Sides = (Arc<dyn Worker>, Option<Arc<dyn Worker>>);

/// One walk of a whole decision's targets, best first: the first target
/// that holds is taken. `sides` answers a target's workers where each can
/// be sent to, or the ids of those that cannot: a single request's worker,
/// or each side of a pair by its own id. `states` is handed the guard of
/// the placement a leased walk makes, where it is made
/// ([`Placement::taken`]): the call's word on the request's routing key.
/// A pair's and an encode request's judge their sides there
/// ([`states_key_read`]), and a single request's joins the kind of its
/// key's source to what the guard was told
/// ([`DecisionGuard::tell_key_from`]).
///
/// `None` where no target holds. The decision is then given up by name
/// ([`give_up`]), and the ids `sides` named join `missed`, each once: the
/// next decision is told to leave them out. A document's `not-tried`
/// filter does so while another worker is left, and steps aside where
/// none is.
///
/// What `sides` asks can panic, a route's own rule among it. A decision
/// that is leased is then given up by name, and the panic goes on to the
/// caller: a walk leaves no lease behind. A decision that is not leased
/// owes nothing, and its targets are asked with nothing between.
///
/// `owes` answers the placement's encoders for the rank of the target
/// taken ([`Placement::taken`]): the send it owes under no lease
/// ([`owing`]), and no encoder for a decision of which nothing is owed. It
/// is asked once, where a target is taken of a decision that is not
/// leased, and never of one that is: a leased walk pays nothing for it. A
/// walk that takes no target owes none: nothing was sent.
///
/// The decision is read in the room its call keeps it in. A walk writes it
/// nowhere but into a lease's guard: the placement's, or the one a
/// decision given up is released through.
///
/// # Errors
///
/// The decision's shed or its queue ([`picked`]).
///
/// [`owing`]: single::owing
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "a decision as its call holds it, what the placement owes under no lease and what states its word under one"
)]
pub(super) fn walk<'a>(
    engine: Loaded<'static, '_>,
    decided: &DecideOutcome,
    later: bool,
    now: Instant,
    missed: &mut Vec<WorkerId>,
    owes: impl FnOnce((WorkerId, u16)) -> Encoders,
    states: impl FnOnce(&mut DecisionGuard<&'static InProcess>),
    sides: impl Fn(&Target) -> Result<Sides, [Option<WorkerId>; 2]>,
) -> Result<Option<Placement<'a>>, Unplaced> {
    walk_naming_side(
        engine, decided, later, now, missed, None, owes, states, sides,
    )
}

/// [`walk`], which names a side too. Where no target holds, `unsent` is
/// told the side the walk could not send to ([`Call::unsent`]): the decode
/// side where a target lost its decode alone, its prefill being one that
/// could be sent to, and the prefill side otherwise. A pair's ask hands
/// it. A walk that takes a target writes nothing, and a walk handed no
/// `unsent` names no side.
///
/// # Errors
///
/// The decision's shed or its queue ([`picked`]).
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "a decision as its call holds it, the call's records of a miss and what the placement owes under no lease"
)]
pub(super) fn walk_naming_side<'a>(
    engine: Loaded<'static, '_>,
    decided: &DecideOutcome,
    later: bool,
    now: Instant,
    missed: &mut Vec<WorkerId>,
    unsent: Option<&mut Option<PairSide>>,
    owes: impl FnOnce((WorkerId, u16)) -> Encoders,
    states: impl FnOnce(&mut DecisionGuard<&'static InProcess>),
    sides: impl Fn(&Target) -> Result<Sides, [Option<WorkerId>; 2]>,
) -> Result<Option<Placement<'a>>, Unplaced> {
    // The decision is the engine's own: the asked road places a
    // controller's pick by its own reads, and comes here for none.
    let pick = picked_own(&decided.decision)?;
    let mut failed = [[None; 2]; MAX_TARGETS];
    let mut ask = || {
        for (index, target) in pick.targets.iter().enumerate() {
            match sides(target) {
                Ok(sides) => return Some((index, sides)),
                Err(ids) => failed[index] = ids,
            }
        }
        None
    };
    let held = if decided.lease.is_some() {
        match catch_unwind(AssertUnwindSafe(ask)) {
            Ok(held) => held,
            Err(panic) => {
                give_up(engine.object, decided, later, now);
                resume_unwind(panic)
            }
        }
    } else {
        ask()
    };
    let Some((index, (worker, decode))) = held else {
        give_up(engine.object, decided, later, now);
        // A target that lost its decode alone had a prefill that could be
        // sent to. The rows are read once: for the side, and for the ids
        // the next decision is told.
        let mut decode_alone = false;
        for ids in failed {
            decode_alone |= matches!(ids, [None, Some(_)]);
            for id in ids.into_iter().flatten() {
                if !missed.contains(&id) {
                    missed.push(id);
                }
            }
        }
        if let Some(unsent) = unsent {
            *unsent = Some(if decode_alone {
                PairSide::Decode
            } else {
                PairSide::Prefill
            });
        }
        return Ok(None);
    };
    Ok(Placement::taken(
        engine, decided, later, now, index, worker, decode, owes, states,
    ))
}

/// Gives up a whole decision none of whose targets can be sent to. A lease
/// its pick was issued is released by name, and the stages that take a
/// release hear it. A decision that is not leased owes nothing.
pub(super) fn give_up(
    engine: &'static InProcess,
    decided: &DecideOutcome,
    later: bool,
    now: Instant,
) {
    if decided.lease.is_some() {
        DecisionGuard::holding(engine, GatewayId::LOCAL, decided.copied(), later, now)
            .released(ReleaseReason::CommitFailed, now);
    }
}

/// Holds the later asks of a call to the workers of `list` its route's
/// rule takes: a single request's one list, or one of a pair's two, a
/// list at a time. An encode request's pair is a pair here, with the items
/// the request carries or with none, and its encoders' list never comes
/// here. The rule is asked of every worker of `list`, ready or not, in the
/// list's order, among the places its caller states for the list
/// (`stated`, and every place for `None`). The places it takes are kept in
/// `held`, ascending, each once: a single request's in its call
/// ([`Call::admitted`]), and each of a pair's two beside the asks that are
/// lent them ([`pair`]). It is asked of a list once a call, while the call
/// holds no decision: behind the call's first decision none of whose
/// targets can be sent to, whether it refused them or they were not ready,
/// and behind a pair's or an encode request's first decision that sheds
/// the request: as saturated, or with no endpoint or for a wait where the
/// pair's own test sends it to the rule ([`pair::goes_to_the_rule`]). A
/// request that
/// states no rule keeps no places: its later asks are made over its lists
/// whole. A rule that panics here leaves no lease behind. Out of line: a
/// request whose first decision takes a target runs none of it. A single
/// request under a picker that takes turns, or under a scorer that orders
/// by its rows, is held ahead of its first
/// ask ([`hold_ahead`]): where that hold kept places, this one finds them
/// and asks nothing. Where it kept none and a decision named a worker,
/// the rule took every worker then, and this hold asks it of the list a
/// second time.
///
/// A worker that is not ready is asked too. A rule that takes no worker
/// is so told from a rule whose workers are not ready: the first is the
/// rule's own answer, and the second is the decision's, by the filter
/// that left nobody.
///
/// Here the rule's workers are found behind the call's first ask that
/// takes no target, so the two asks the call has left are made among
/// them ([`ASKS`]). A call held ahead of its first ask makes all three
/// among them ([`hold_ahead`]).
///
/// # Errors
///
/// The shed of a request whose rule takes no worker of the list
/// ([`ShedReason::NoEndpoints`], under `admits`): a single request is
/// asked no further decision. A pair's routine answers its first
/// decision's shed in its place where that shed stands, or the shed of
/// one decision more over the rule's prefills ([`pair::again`]).
///
/// [`ASKS`]: super::call::ASKS
#[cold]
#[inline(never)]
fn hold_to_rule(
    request: &PlaceRequest<'_>,
    list: Option<LentList<'_>>,
    stated: Option<&[u32]>,
    held: &mut Option<Vec<u32>>,
) -> Result<(), Unplaced> {
    if held.is_some() || request.admits.is_none() {
        return Ok(());
    }
    let workers = list.map_or(&[][..], |list| &list.workers[..]);
    let takes = |worker: &Arc<dyn Worker>| admitted(request, worker.as_ref());
    let places: Vec<u32> = match stated {
        None => (0..)
            .zip(workers)
            .filter_map(|(place, worker)| takes(worker).then_some(place))
            .collect(),
        // A place past the list's end names no worker: the caller's
        // places may be those of an older list.
        Some(stated) => stated
            .iter()
            .copied()
            .filter(|&place| workers.get(place as usize).is_some_and(takes))
            .collect(),
    };
    if places.is_empty() {
        return Err(shed_under_admits());
    }
    *held = Some(places);
    Ok(())
}

/// The shed of a request whose route's rule takes no worker of its list:
/// with no endpoint, under `admits`.
const fn shed_under_admits() -> Unplaced {
    Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: ADMITS,
        retry_after_secs: 1,
        side: None,
    }
}

/// Whether the rule that refused a pick is asked on of the pick's list
/// ([`asked_on`]): under the crate's own `passthrough`
/// ([`Engine::picks_in_order`](crate::engine::framework::Engine::picks_in_order)),
/// under a document that keeps no sample and takes no word on a lease, and
/// for a call that holds no places. The call goes on as before under any
/// other picker, under a host's own picker in an engine built in code,
/// under a document that keeps a sample or takes a word on a lease, whose
/// record of the pick stands, and for a call that holds places already. In
/// line: a pick refused under another picker pays this test and no call.
///
/// A pick among the workers that carry a binding's labels is not asked
/// on: the walk reads the list in its order and no label, so it would
/// pass on to a worker the labels leave out. The call goes on as before
/// for it, held to the rule's workers, and its next decision meets them
/// with the labels. A model's pick is such a pick where the binding that
/// takes its requests lists a label
/// ([`Engine::holds_labels_for`](crate::engine::framework::Engine::holds_labels_for)),
/// one read under a document that lists none.
#[inline]
fn asks_on(engine: Loaded<'static, '_>, model: &str, pick: AlonePick, call: &Call) -> bool {
    let document = engine.document;
    let rules = document.spec.engine();
    rules.picks_in_order(pick.profile)
        && !document.leases_or_samples
        && call.admitted.is_none()
        && !rules.holds_labels_for(model, Phase::Single)
}

/// Behind a pick its route's rule refused ([`ask`]), where the rule is
/// asked on ([`asks_on`]): the rule asked on of `list` in its order, from
/// the place behind the pick. The first worker it takes whose read is
/// eligible is the request's place. It is the worker the call's next
/// decision would name: held to the rule's workers, that decision takes
/// the first row of the list's order that its filters keep, and a place
/// one pick decides has no filter but a worker's own test of its health.
/// No hold is kept for such a request, and no decision is made again.
///
/// A retry's pick comes here where its rule took the worker at the pick
/// and refuses it at the call's ask. Its profile may list the filter of
/// the workers tried, which this walk does not read: such a pick stands
/// with each worker the retry tried ahead of it
/// ([`super::single::alone_retried`]), so the walk reads none of them.
///
/// The rule is asked ahead of a worker's read, of a worker ready or not,
/// as the hold asks it ([`hold_to_rule`]). Where it takes no worker that
/// is eligible, what it answered here is that hold: the places it took are
/// kept in the call ([`Call::admitted`]) behind the ones ahead of the
/// pick, which are asked then, and the call decides again among them as
/// before. So the rule is asked of each worker of the list once.
///
/// `None` where the rule takes no worker that is eligible: the call holds
/// the places it took and goes on as before.
///
/// A rule that panics here leaves no lease behind: a place holds none. Out
/// of line: a request whose pick its rule admits runs none of it.
///
/// The time the rule takes is the request's. A request that states a
/// budget has it counted where a worker is found, as the call's next ask
/// counted it ([`Call::left`]).
///
/// # Errors
///
/// The shed of a request whose rule takes no worker of the list
/// ([`shed_under_admits`]), as [`hold_to_rule`] answers it. The shed of a
/// request none of whose budget is left behind the rule
/// ([`ShedReason::Deadline`], under `budget`).
///
/// [`ask`]: single::ask
#[cold]
#[inline(never)]
fn asked_on<'l>(
    request: &PlaceRequest<'_>,
    list: LentList<'l>,
    pick: AlonePick,
    call: &mut Call,
) -> Result<Option<&'l Arc<dyn Worker>>, Unplaced> {
    let workers = &list.workers[..];
    let refused = pick.place as usize;
    let takes = |worker: &Arc<dyn Worker>| admitted(request, worker.as_ref());
    // The places behind the pick whose worker the rule takes and the read
    // does not: the hold's, where the walk finds nobody.
    let mut behind = Vec::new();
    for (place, worker) in (pick.place + 1..).zip(workers.iter().skip(refused + 1)) {
        if takes(worker) {
            if worker.routing_state().eligible() {
                // The time the rule took is the request's, as it was the
                // call's next ask's to count.
                call.left(request)?;
                return Ok(Some(worker));
            }
            behind.push(place);
        }
    }
    let ahead = (0..).zip(workers.iter().take(refused));
    let mut places: Vec<u32> = ahead
        .filter_map(|(place, worker)| takes(worker).then_some(place))
        .collect();
    places.append(&mut behind);
    if places.is_empty() {
        return Err(shed_under_admits());
    }
    call.admitted = Some(places);
    Ok(None)
}

/// [`hold_to_rule`] ahead of a single request's first ask (`ruled`):
/// the places of `list` whose worker the request's rule takes, kept in
/// `call` where the rule refuses a worker of the list. The rule is asked
/// of every worker, ready or not, in the list's order, each once. A rule
/// that takes every worker keeps no places and allocates nothing: its
/// request takes its list's turn, as one with no rule does, and the rule
/// is asked of its pick. A rule that refuses a worker and takes another
/// has its places kept in a list of their own, sized once for the list
/// less the worker refused and filled as the rule answers. `rotation`
/// says whether the request is held by the crate's own rotation, and by
/// no other picker's word or a scorer's
/// ([`Engine::turns_for`](crate::engine::framework::Engine::turns_for)):
/// the call is marked with it ([`Call::held_by_rotation`]). A list of no
/// worker has none to refuse: its request goes on to a decision.
///
/// # Errors
///
/// What [`taken_by_none`] answers for a request whose rule takes no
/// worker of a list that holds one: its shed under the rule's name, or a
/// fault of the read of the list's records.
fn hold_ahead(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
    call: &mut Call,
    rotation: bool,
) -> Result<(), Unplaced> {
    let Some(places) = taken_ahead(request, list, None) else {
        return Ok(());
    };
    if places.is_empty() {
        return taken_by_none(engine, request, list);
    }
    call.admitted = Some(places);
    call.held_by_rotation = rotation;
    Ok(())
}

/// The places of `list` whose worker `request`'s rule takes, where the
/// rule refuses a worker: the one read of a list ahead of a call's first
/// ask, for a single request ([`hold_ahead`]) and for each of a pair's two
/// lists ([`pair::Ahead`]). The rule is asked among the places `stated`
/// for the list, in their order, and of every place for `None`: of each
/// worker once, ready or not. `None` where it refuses none of them:
/// nothing is allocated, and the list stands as it is lent. The places it
/// takes are else kept in a list of their own, sized once for the places
/// asked less the one refused and filled as the rule answers, and a list
/// of no place says a rule that takes none. A stated place past the
/// list's end names no worker: the rule is not asked of it, and it is no
/// place the rule takes, as behind a first decision ([`hold_to_rule`]).
///
/// Inlined into each caller: a single request's hold then runs the scan
/// as its own lines, with no stated place to test.
#[inline(always)]
fn taken_ahead(
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
    stated: Option<&[u32]>,
) -> Option<Vec<u32>> {
    let takes = |worker: &Arc<dyn Worker>| admitted(request, worker.as_ref());
    let Some(stated) = stated else {
        let mut asked = (0..).zip(&list.workers[..]);
        // The first place the rule refuses: every place ahead of it is
        // one the rule took.
        let (refused, _) = asked.by_ref().find(|(_, worker)| !takes(worker))?;
        // One worker is refused: the list less that one holds every place
        // the rule can take, so no place kept grows it.
        let mut places = Vec::with_capacity(list.workers.len() - 1);
        places.extend(0..refused);
        places.extend(asked.filter_map(|(place, worker)| takes(worker).then_some(place)));
        return Some(places);
    };
    let takes = |place: &&u32| list.workers.get(**place as usize).is_some_and(takes);
    let mut asked = stated.iter();
    let refused = asked.by_ref().position(|place| !takes(&place))?;
    // The same bound over the places stated: one of them is refused.
    let mut places = Vec::with_capacity(stated.len() - 1);
    places.extend(stated.iter().take(refused));
    places.extend(asked.filter(takes));
    Some(places)
}

/// The answer of [`hold_ahead`] for a request whose rule takes no worker
/// of a list that holds one: its shed ahead of a decision, under the
/// rule's name, as [`hold_to_rule`] answers it. The request is asked no
/// decision. So a list lent with a fault, which a decision would report,
/// is not reported for a request that states no demand: no record of the
/// list is read for it. For one that states a demand the records are
/// read, and their fault is reported (below).
///
/// A request whose hard demands no worker of the list meets is the
/// exception, and is not shed here. A host's rule is its whole test of a
/// worker, so it refuses every worker for such a request, and the cause
/// is the demand: the request goes on to its first decision, which
/// refuses it by its own word, as it refuses one with no rule. The
/// demands are judged by the decision's own judgement, over the list
/// whole
/// ([`PoolRecords::meeting`](crate::engine::records::PoolRecords::meeting)):
/// a single request's list is held to them as they are stated. A request
/// that states none reads no record. Neither road reaches a pick, so the
/// request takes no turn.
///
/// The read may be the list's first, and so the fill of its cell: it
/// stands under the engine's catch, as a decision's does. Out of line: a
/// request whose rule takes a worker runs none of it.
///
/// # Errors
///
/// The shed under the rule's name ([`shed_under_admits`]). A fault
/// ([`DecisionRefused::Faulted`]), counted as a decision's is, where the
/// read of the list's records panicked.
#[cold]
#[inline(never)]
fn taken_by_none(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'_>,
    list: LentList<'_>,
) -> Result<(), Unplaced> {
    let demands = request.demands;
    if !demands.is_none() {
        let spec = &engine.document.spec;
        let none_meets = engine
            .caught(|| {
                let records = engine.members_of(list).records(spec, &engine.clock);
                let mut meeting = Vec::new();
                let unmet = records.meeting(demands, None, &mut meeting);
                Ok(unmet.is_some() && meeting.is_empty())
            })
            .map_err(Unplaced::Refused)?;
        if none_meets {
            return Ok(());
        }
    }
    Err(shed_under_admits())
}

/// The id the list's records name the worker at `place` by: the id a
/// decision's filters compare. The engine's value of the list holds the
/// records, and the ask's decision filled the list's cell, so this ask of
/// the cell fills nothing.
fn named(engine: Loaded<'_, '_>, list: Option<LentList<'_>>, place: u32) -> Option<WorkerId> {
    let records = engine
        .members_of(list?)
        .records(&engine.document.spec, &engine.clock);
    records.ids().get(place as usize).copied()
}

/// Raises again the panic of a route's rule that was asked inside a
/// decision ([`RequestMaker::sends_to`]), behind the decision that asked
/// it. That decision stored the prompt for no worker. A lease it was
/// issued is given up by name first, as the walk gives one up behind a
/// rule that panics there. Out of line: a rule that panics is no request's
/// path.
#[cold]
#[inline(never)]
fn raise(
    engine: &'static InProcess,
    panic: Box<dyn Any + Send>,
    whole: Option<(DecideOutcome, bool)>,
    decided: Result<(Option<AlonePick>, Option<Instant>), DecisionRefused>,
) -> ! {
    if let (Some((outcome, later)), Ok((_, dated))) = (whole, decided) {
        give_up(engine, &outcome, later, dated.unwrap_or_else(Instant::now));
    }
    resume_unwind(panic)
}

/// The worker at the place `pick` names in `list`, the list its ask was
/// lent: `None` where the list holds no worker there. The engine picked
/// the place on the read of the worker that found it eligible: the worker
/// is not read again here, under any document.
#[inline]
fn worker_picked<'l>(
    engine: Loaded<'_, '_>,
    list: Option<LentList<'l>>,
    pick: AlonePick,
) -> Option<&'l Arc<dyn Worker>> {
    let worker = list?.workers.get(pick.place as usize)?;
    // A caller of this call states no worker id of its own: where its
    // list's records stand, they name the worker by its address, as the
    // placement of a place does. The pick filled the list's cell, so a
    // debug build's ask fills nothing.
    debug_assert!(
        list.and_then(|list| engine.members_of(list).records.get())
            .is_none_or(|rows| rows.ids()[pick.place as usize] == worker_id(&**worker)),
        "a caller of `place` states no worker id of its own"
    );
    Some(worker)
}

/// [`charged_ahead`] for a request the call made: the charge and the pick
/// of a plain request at a charged place, inside the decision's pass and
/// under its catch ([`Loaded::placed_or`]). That road is a spec's that
/// mixes such a place with a place of another kind. The list's word named
/// the place, and it is read again here for the profile.
///
/// `Some` is the pass's answer: the request's pick, with none made, or no
/// place behind the shed of a limit in `enforce`, which is written into
/// `whole` and takes no turn of the list. The charge is the step's own,
/// under its own rules ([`admitted::charge`](super::admitted::charge)).
///
/// `None` leaves the request to its making. Its pick kept nobody, and
/// its call is marked as one that asked again ([`ASKED_AGAIN`]): the
/// whole decision charges nothing more. Or it carries a ticket, or no
/// call made it: nothing was charged.
///
/// Under a document that takes a word on a lease and keeps no sample
/// ([`FirstAsk::notes_charged`](super::first_ask::FirstAsk::notes_charged))
/// the pass asks it too, and answers the pick as it answers a pick of no
/// limit there: its place, or the pick noted with its lease.
///
/// Out of line and cold: a request of any other place runs none of it.
///
/// [`charged_ahead`]: single::charged_ahead
#[cold]
#[inline(never)]
pub(super) fn charged_made(
    engine: Loaded<'_, '_>,
    made: &Made<'_, '_>,
    members: &super::PoolMembers,
    whole: &mut Option<(DecideOutcome, bool)>,
) -> Option<Option<AlonePick>> {
    let word = members.alone(&engine.document.spec, made.request.model);
    let Some((profile, AloneAsks::Charged)) = word else {
        return None;
    };
    charged_then(engine, made, whole, || {
        super::single::charged(engine, profile, members)
    })
}

/// [`charged_made`] at a labelled place under a limit: the charge, and
/// then the pick among the workers that carry the binding's labels, by
/// the labelled pick's own body
/// ([`single::labelled_charged`](super::single::labelled_charged)).
/// The decision's pass asks it behind a labelled pick that named nobody,
/// under a document that names such a place, and the list's word of such
/// a place says whether this is one. The word is read once: the pick
/// takes it from here.
///
/// `None` charges nothing where the word names no such place, and for a
/// request that states a wire a worker of the list is not dialed on: the
/// whole pass declines such a list by name.
///
/// Out of line and cold: a request of any other place runs none of it.
#[cold]
#[inline(never)]
pub(super) fn labelled_made(
    engine: Loaded<'_, '_>,
    made: &Made<'_, '_>,
    plain: Plain,
    members: &super::PoolMembers,
    whole: &mut Option<(DecideOutcome, bool)>,
) -> Option<Option<AlonePick>> {
    if !plain.wires.is_empty() && !plain.wires.contains(members.wires()) {
        return None;
    }
    let word = members.labelled_charged(&engine.document.spec, made.request.model)?;
    charged_then(engine, made, whole, || {
        super::single::labelled_charged(engine, word, members)
    })
}

/// The one body of [`charged_made`] and [`labelled_made`]: the charge of
/// a request the call made, and then `pick`.
#[inline]
fn charged_then(
    engine: Loaded<'_, '_>,
    made: &Made<'_, '_>,
    whole: &mut Option<(DecideOutcome, bool)>,
    pick: impl FnOnce() -> Option<AlonePick>,
) -> Option<Option<AlonePick>> {
    let (request, call) = (made.request, made.of_call?);
    if request.ticket.is_some() {
        return None;
    }
    let (facts, size) = (matched_of(request), request.body_tokens);
    let now = Instant::now();
    // The call's own request: no asker's word.
    let refused = super::admitted::charge(engine, &facts, size, FIRST, Some(made), None, now);
    if let Some(refused) = refused {
        // The limit's shed, as a whole decision answers it.
        super::single::unleased(refused, false, whole);
        return Some(None);
    }
    let pick = pick();
    if pick.is_none() {
        call.spent.set(call.spent.get() | ASKED_AGAIN);
    }
    pick.map(Some)
}

/// A charged pick that the pass could not note ([`Loaded::placed_or`]):
/// the list holds no worker at the place picked, and the request is made.
/// It was charged ahead of the pick ([`charged_made`]), so its call is
/// marked as one that asked again ([`ASKED_AGAIN`]), as behind a charged
/// pick that kept nobody: the whole decision charges nothing more. The
/// list's word says whether the place is a charged one, and a pick of any
/// other place marks nothing.
///
/// Out of line and cold: a pick that is noted runs none of it.
#[cold]
#[inline(never)]
pub(super) fn unnoted(engine: Loaded<'_, '_>, made: &Made<'_, '_>, members: &super::PoolMembers) {
    let word = members.alone(&engine.document.spec, made.request.model);
    if let (Some((_, AloneAsks::Charged)), Some(call)) = (word, made.of_call) {
        call.spent.set(call.spent.get() | ASKED_AGAIN);
    }
}

/// The first ask of a call for a single request over `list`, under a
/// document that asks neither a decision first nor a pick: the worker the
/// request names ([`SingleFirst::Target`], [`target::single`]), the
/// request's draw ([`SingleFirst::Drawn`], [`drawn_ahead`]), or whether
/// the request states a key ([`SingleFirst::Key`], [`key_ahead`]), or the
/// place that owes its send ([`SingleFirst::Owing`], [`owing_ahead`]).
/// `first` is the document's word, one of those four
/// ([`asked_out_of_line`]).
///
/// The word is compared with the key's, the second of the four in the
/// order the words are declared in, and that comparison is read three
/// ways: a named target stands below it, the key's ask is it, and the
/// two last words stand above it. A named target pays what three words
/// cost it, and the key's ask no more than they cost it. The draw and the
/// place that owes its send are told apart by one comparison more, which
/// a draw pays for: four instructions. A match of the words is built as
/// a table of jumps, which costs a named target more than these
/// comparisons. The order is held where the crate is built, by the
/// assertion behind this function.
///
/// Out of line, behind one arm of the call's test of that word: a request
/// that is asked a decision first, or its place, pays nothing for any.
#[inline(never)]
fn first_ahead<'a>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: LentList<'_>,
    first: SingleFirst,
) -> Result<Placement<'a>, Unplaced> {
    debug_assert!(asked_out_of_line(first), "one of the four words");
    let (word, key) = (first as u8, SingleFirst::Key as u8);
    if word < key {
        return target::single(engine, request, list);
    }
    if word != key {
        // The two words above the key's, behind one comparison more.
        if word == SingleFirst::Drawn as u8 {
            return drawn_ahead(engine, request, list);
        }
        return owing_ahead(engine, request, list);
    }
    key_ahead(engine, request, list)
}

/// Whether the call's test of what a document asks first hands `first` to
/// [`first_ahead`]: the four words behind its last arm. Every word is
/// named here, so one added later builds only once it is said where the
/// call asks it. A debug build's assertion reads it, and no request.
const fn asked_out_of_line(first: SingleFirst) -> bool {
    match first {
        SingleFirst::Decision | SingleFirst::Place => false,
        SingleFirst::Target | SingleFirst::Drawn | SingleFirst::Key | SingleFirst::Owing => true,
    }
}

// The four words `first_ahead` is handed stand in the order it reads them
// by: the named target, the key, the draw, the place that owes its send. A
// word moved among them builds only where this holds.
const _: () = assert!(
    (SingleFirst::Target as u8) < (SingleFirst::Key as u8)
        && (SingleFirst::Key as u8) < (SingleFirst::Drawn as u8)
        && (SingleFirst::Drawn as u8) < (SingleFirst::Owing as u8)
);

impl InProcess {
    /// Places one request: decides it, and answers the worker it goes to
    /// as a [`Placement`] its caller keeps with the request.
    ///
    /// The engine makes the request of what `request` states, decides it,
    /// and takes the first target of the decision that can be sent to:
    /// ready, let through by its circuit breaker, and admitted by its
    /// route's own rule ([`PlaceRequest::admits`]). A request a place
    /// answers is placed on the worker at that place, which the pick itself
    /// read: the rule alone is asked of it.
    /// The placement names the request's routing value where the document
    /// derived one that leaves in the clear, and none for a request a place
    /// answers: no fact of such a request is made.
    ///
    /// Where no target of a decision can be sent to, the engine decides
    /// again with their workers excluded ([`Constraints::excluded`], which
    /// a profile's `not-tried` filter honours while another worker
    /// remains), three decisions a call. A first decision that names one
    /// worker alone, the first a routing key reaches on its ring, is none
    /// of the three: three follow it. The first is given the request's
    /// whole budget ([`PlaceRequest::budget_micros`]), less the time of a
    /// rule asked of the list ahead of it (below), and each later one
    /// what the call has left of it: a request none of whose budget is
    /// left when a decision is due is shed ([`ShedReason::Deadline`],
    /// under `budget`). Once the excluded workers and the tried ones cover
    /// the list, the filter keeps them all, and a later decision can name
    /// an excluded worker again.
    ///
    /// A worker the rule refuses is left out like one that is not ready.
    /// Under a profile that holds no request to its rule, the rule is
    /// asked of a
    /// decision's picks first: a request whose first pick it admits pays
    /// one call of it, inside the decision where that stores the prompt
    /// for a worker. Under a picker that takes turns, or a scorer that
    /// orders by its rows
    /// ([`Scorer::orders_by_its_rows`](crate::engine::Scorer::orders_by_its_rows)),
    /// a single request's
    /// rule is asked of its whole list first, but for the exceptions
    /// the rule's own doc names ([`PlaceRequest::admits`]): a draw of two
    /// workers asks it of the workers drawn. Behind the
    /// first decision
    /// none of whose picks can be sent to, whether the rule refused them
    /// or they were not ready, it is given up and the rule is asked of
    /// every worker of the list, ready or not, once a call: of a single
    /// request's list, and of each of a pair's two, among the places its
    /// caller states for that side. The call's later decisions are held
    /// to the places of the workers it takes ([`Constraints::places`], and
    /// a pair's a side each,
    /// [`PairLists::prefill_places`](crate::engine::PairLists::prefill_places)
    /// and [`PairLists::decode_places`](crate::engine::PairLists::decode_places)):
    /// the one such worker of a long list is
    /// found, one over its overload thresholds is answered by the
    /// binding's rule for a list wholly over them, and one an earlier
    /// attempt tried is handed again where no other is left. The call's
    /// two later decisions are made among them: three decisions a call.
    /// Under the crate's own `passthrough` a single request whose one
    /// pick the rule refuses is not decided again: the rule is asked on
    /// of the list in its order, and the first worker it takes that is
    /// eligible is the request's place, the worker that second decision
    /// would name. Where it takes none that is eligible, the call goes
    /// on as above, among the workers the rule took. A retry whose place
    /// one pick decides is picked among the workers the rule takes, off
    /// the workers it tried: the rule is asked at the pick, of a few
    /// workers at the most, and of the pick once more. A retry whose
    /// pick keeps nobody is decided as above.
    /// A request whose rule takes no worker of a list is shed
    /// with no endpoint, under `admits`. A pair whose first decision shed
    /// it with no endpoint keeps that shed there but in the last case
    /// below, under the stage that
    /// decision named and with no side. A pair held to its named prefill
    /// alone is shed under `target-worker` in both, on that list's side
    /// ([`Unplaced::Shed::side`]). Where no prefill of its lists
    /// pairs with a decode, or the request hands three lists and states a
    /// hard demand, that shed answers with its side and the rule is not
    /// asked behind it. Behind a hard demand such a request's decision is
    /// handed the workers that meet it, a part of each list, and its shed
    /// is not judged by the count of a list: it is saturated where the
    /// overload veto left a pass nobody, and else has no endpoint. A
    /// pair's own request that states a hard demand is decided, and its
    /// rule asked, among the workers that meet the demand: it is held to
    /// no part. A pair held to no part, whose host states no places of
    /// the prefills or the decodes
    /// ([`PairLists::prefill_places`](crate::engine::PairLists::prefill_places),
    /// [`PairLists::decode_places`](crate::engine::PairLists::decode_places)),
    /// is answered otherwise in three cases, under a document that sheds
    /// a list wholly over its thresholds. Two stand behind a first
    /// decision that shed it as saturated and said the list it shed over.
    /// That shed is its answer where the rule takes no prefill
    /// and the decision shed over the prefills. It is its answer too where
    /// the rule takes a prefill and no decode: where one of its prefills
    /// can take the request and the decision shed over the decodes, and
    /// where none can, one is ready and every ready one is over its
    /// thresholds. In the third the rule takes a prefill and no decode,
    /// and no such shed stands: one decision more is held to the rule's
    /// prefills, with no decode lent, and its shed as saturated over
    /// those of them that pair with a decode is the answer, for the
    /// prefill side. One whose rule takes workers
    /// none of which is ready, or
    /// workers of a pair's two lists no two of which pair, is answered by
    /// the decision held to them, which names what left nobody. Behind a
    /// shed made over the prefills, a rule whose every prefill pairs with
    /// no decode is answered as one that takes no prefill. An encode
    /// request is held so over its pair's two lists, with the items it
    /// carries or with none: the rule is asked of no encoder, and the
    /// encoders' list is decided as its caller lent it. One that states an
    /// item, or holds its decode to the ones that take images, is not
    /// answered so behind a rule whose every prefill pairs with no decode:
    /// its decodes are asked too, and where the rule takes one a decision
    /// among the rule's workers answers. Nor is the third case's decision
    /// made for it: with no such shed standing it keeps the answer it had,
    /// under `admits` or by its first decision's shed with no endpoint.
    ///
    /// A decision that is given up has written what its stages write as
    /// they decide, and its release takes none of that back: the tokens a
    /// `bucket` profile books on a worker a prefill decision listed, a new
    /// session's claim of its worker, the move of a session's pin at its
    /// cap. A decision whose later target is taken has written for its
    /// first target all the same.
    ///
    /// Where a prompt went is written otherwise, in the record of sent
    /// prefixes a `cache_aware` profile keeps and in a tree or a placement
    /// map the caller lends ([`Prompt::entry`]). A decision that writes one
    /// asks, ahead of the write, which of its targets this call can send
    /// to ([`RequestMaker::sends_to`]): ready, and admitted by the route's
    /// rule. The prompt is stored for the first such target, and the call
    /// takes that target by the same answer: a worker is read, and its
    /// rule asked, once a decision. Where there is none the prompt is
    /// stored for no worker: a decision that is given up leaves no holder
    /// behind.
    ///
    /// A request with a pair's two lists is placed over both, a target at
    /// a time. The first target both of whose workers can be sent to is
    /// taken, the rule asked of each of the two: the placement names the
    /// prefill as its worker and the decode beside it. Where no target
    /// holds, the sides that could not be sent to are excluded, each by
    /// its own id, and a side that held stays a candidate of the next
    /// decision, which is given what the call has left of the request's
    /// budget, as a single request's is. Behind the first decision no
    /// target of which holds, or that sheds the request as
    /// saturated, the later decisions of a pair that states a rule are
    /// held to the workers the rule takes on each of its two lists, as a
    /// single request's are to those of its one: three decisions a call.
    /// Which workers pair is the caller's word, in the classes its lists
    /// carry: no pair is tested here again. Where the prefill side's
    /// filters leave its run nobody and a prefill with an open partner
    /// stands but for the caller's limit, the answer is
    /// [`Unplaced::PrefillsFull`], on which the caller waits for room and
    /// places the request again: another call, for which its caller
    /// states the request's budget anew. So it is where the pair's
    /// default takes a prefill at that limit, under a profile that lists
    /// it as a hard filter. Behind a first decision that answers so, a
    /// pair that names no worker has its rule asked before the call
    /// waits, and its
    /// later decisions are held to the rule's workers too. A call none
    /// of whose budget is left behind the rule's calls does not wait:
    /// its request is shed under `budget`.
    ///
    /// A request with an encode request's three lists is decided over the
    /// three ([`InProcess::decide_encode_at`]), with the items it
    /// carries. Its pair's targets are tried as a pair's are, and the
    /// placement names each item's encoder beside the pair
    /// ([`Placement::encoders`]). An item has one encoder: where it cannot
    /// be sent to, the decision is given up and the engine decides again
    /// with that encoder excluded, and with each side of the pair that
    /// could not be sent to either. Behind a decision given up its call
    /// makes three decisions at most, each later one given what the call
    /// has left of the request's budget. Behind the first of them, and
    /// behind a first decision that
    /// sheds the request as saturated over a list of its pair, the rule
    /// is asked of the pair's two lists, and the later decisions are
    /// made among the workers it takes on each, as a pair's are. Its
    /// first shed with no endpoint for a side of its pair goes to the
    /// rule as a pair's does, with an item and with none, and so does
    /// the wait its first decision says. A shed made for the encoders
    /// stands, and no rule is asked behind it: the rule narrows nothing of
    /// them. An encoder is read by its state alone:
    /// the route's rule is asked of the pair's two workers and of its two
    /// lists. With no item the three lists are placed as their pair.
    ///
    /// Where a picker that may decide a side of its pair takes turns, a
    /// pair or an encode request that states a rule and names no worker
    /// is held ahead of its first decision ([`PlaceRequest::admits`]).
    /// Where the rule refuses a worker of a list and takes another,
    /// every decision of the call is made among the workers it takes on
    /// that list, the first too: three decisions a call still. The first
    /// then judges the lists among the rule's workers for every such
    /// request. A first decision's shed with no endpoint answers a
    /// request that states a hard demand, as under every document. For
    /// a held request that decision judged the rule's workers alone.
    ///
    /// A single request may name its worker. Under a document whose
    /// binding names a target source
    /// ([`KeySourceSpec::target`](crate::document::spec::KeySourceSpec::target)),
    /// the header's number counts, from 0 and in the list's order, the
    /// workers of the request's list it can be sent to when the call reads
    /// them: available by the worker's own test, and taken by the route's
    /// rule, which is asked of each available worker up to the one the
    /// number reaches. So a number names another worker while one ahead of
    /// it is down, and a worker over its overload thresholds is not
    /// counted. The call's one decision is held to the place of the worker
    /// the number reaches ([`Constraints::places`]), ahead of the
    /// request's routing value and of every other rule of the document:
    /// its filters read the worker, and a retry is handed the worker it
    /// tried. The request goes to that worker or to none. It is shed with
    /// no endpoint, under `target-worker`, where the header's text is no
    /// number, fewer workers can be sent to, the decision names no worker
    /// because of the worker, or the worker cannot be sent to after all.
    /// Where no worker of the list can be sent to, there is none to count:
    /// the request is placed as one that names no worker, by the binding's
    /// rule for workers that are all vetoed, and with no routing value,
    /// which a named worker outranks. A header that is absent, empty or
    /// not text names no worker.
    ///
    /// A pair may name its worker too, a side at a time. A pair's binding
    /// names one list of sources for its two sides, and its target source
    /// is the side's whose profile is the hash ring keyed by no prefix.
    /// The prefill's number counts, in the prefill list's order, the
    /// prefills that can be sent to and have a partner that can, at the
    /// places the caller states for each side: those with such a partner
    /// among their first partners alone, where there is one. Where the
    /// decode's side is the ring's too, its number counts those partners
    /// of the prefill reached, and the call's one decision is held to the
    /// two places
    /// ([`PairLists::prefill_places`](crate::engine::PairLists::prefill_places),
    /// [`PairLists::decode_places`](crate::engine::PairLists::decode_places)).
    /// Where it is not, the decision is
    /// held to the prefill's place and the decode is its own profile's
    /// pick. A named prefill at the caller's admission limit is waited
    /// for where that decision says so ([`Unplaced::PrefillsFull`]), a
    /// named decode with no free room is taken, and a retry is handed
    /// the pair again. A number that
    /// reaches no worker on a side, and a pair the held decision cannot
    /// place, shed the request under `target-worker`. Where no decode can
    /// be sent to and the binding steers decodes that are all over their
    /// thresholds, one over them alone counts as a partner, and the decode
    /// goes by load. Under a binding that sheds them no decode counts so.
    /// Where no prefill is counted, the pair is placed as one that names
    /// no worker, with its routing value. A pair held to the two workers
    /// it names books its decode with its prefill under every document
    /// ([`PlaceRequest::decode_again`]): a decode asked again behind its
    /// prefill ([`Placement::decode_again`]) is refused as one that never
    /// stood chosen, and that decode stands.
    ///
    /// Where the decode's side alone is such a ring, the prefill is its
    /// own profile's pick, which a decision alone knows. The call lends
    /// the places of the decodes that can be sent to, and each of its
    /// decisions counts the decode's number among the partners there of
    /// the prefill it picks: its first partners where the pair is made
    /// among those. A number that reaches none sheds the request under
    /// `target-worker`, and so does a decode the decision cannot name or
    /// the call cannot send to. Such a pair books its decode with its
    /// prefill too. Where no prefill opens the pair, the header is not
    /// read and the pair is placed as one that names no worker. A prefill
    /// opens it where a decode that can be sent to partners it, and it
    /// can be sent to itself or, under a profile that weighs load itself
    /// and a binding that steers, is over its thresholds alone.
    ///
    /// An encode request may name its worker too: the number names the
    /// workers of its pair, on each side that reads it, and no encoder.
    /// One that names no worker is placed as under any other document: a
    /// target source its binding names costs it one lookup of that
    /// header. One that names a worker and that the encode pass is not
    /// laid for, with no item and its decode held to no images, is
    /// answered as a pair that names that worker is, by the pair's own
    /// entry. For any other the pair is counted
    /// as a pair's is, by the same lines, and the call then asks as an
    /// encode request's does, lent its three lists with the pair held to
    /// the places the number reached. Each side is counted among the
    /// workers that meet its part of the request's hard demands: where
    /// the request carries an item, the media's part is its encoders' to
    /// meet. The count asks no encoder. The route's rule
    /// ([`PlaceRequest::admits`]) says which workers an encoder serves,
    /// and which decodes take the images a request holds its decode to.
    /// Under no rule the number can reach a worker the encode pass
    /// refuses beside one it takes: the decision held to its place names
    /// no worker, and the request is shed under `target-worker`. Where a
    /// prefill is counted, a number that reaches no worker is said so
    /// ahead of that decision, whatever it would answer. Where the count
    /// reaches a pair, what the call answers for its encoders stands as
    /// it is: a shed made for them or over the lists whole, and its answer
    /// of no worker where its last ask was given up for an encoder alone.
    /// A pair held on its prefill alone asks again as any pair's does:
    /// the rule is asked of the named worker's place behind the first ask
    /// given up. Its refusal there is the pair's, and the request is shed
    /// under `target-worker`. A pair held on both sides is asked again
    /// behind an ask given up for an encoder alone, held as it was: the
    /// rule is asked of no list there. It books its decode with
    /// its prefill, as a pair's own does. Under a binding whose decode
    /// side alone is such a ring, a request the pass is laid for that
    /// names a worker goes to the decode at its number, behind the
    /// prefill its profile picks: its decision counts the number among
    /// the decodes its encode pass admits. A number that reaches none of
    /// them sheds the request under `target-worker` for the decode's
    /// side. Under a binding that lists labels it goes on counting those
    /// decodes, whatever their labels, and takes the one it reaches only
    /// where that decode carries them.
    ///
    /// Declined by name ([`ShedReason::PolicyDeclined`]): a request that
    /// carries encode items over other lists than an encode request's
    /// three (`encode-items`). A request that states a demand is held to
    /// the workers of each list that meet it ([`PlaceRequest::demands`]):
    /// a list the demand leaves nobody sheds it with no endpoint
    /// ([`ShedReason::NoEndpoints`]), under that demand's stage.
    ///
    /// Its caller counts each request it sends under the placement's
    /// routing value on the request's worker, as that worker's load guard
    /// does. The decision is told that the count stands
    /// ([`RequestFacts::session_counted`]), so a sessions rule with an
    /// in-flight cap keeps a session on its worker below the cap. A stage
    /// is shown the headers of the document's view that the request
    /// carries ([`AppliedSpec::view_headers`]), each named by its place in
    /// that list.
    ///
    /// Its caller lends each list with the cell beside it and asks the
    /// engine for no value of a list. It lends no load snapshot: a
    /// decision that reads load reports reads the newest snapshot the
    /// engine's own task keeps at hand ([`InProcess::run`]), of the
    /// channel its host handed ([`InProcess::set_loads`]), and no report
    /// until its host has done both.
    ///
    /// The overload test is the engine's. The decision leaves out a worker
    /// over its overload thresholds (the `not-overloaded` filter), and the
    /// binding's own rule answers a list whose every worker is over them.
    /// This call asks it of no worker a decision picked again, so a caller
    /// that asks this call for every request keeps no overload test of its
    /// own. Behind a pair's saturated shed the call reads the rule's own
    /// prefills once more, to say which shed is its answer.
    ///
    /// A program that asks this call states no worker id of its own
    /// ([`FixedFacts::id`](crate::engine::FixedFacts::id)): a placement
    /// names its worker by the fingerprint of the worker's address
    /// ([`Placement::id`]), the id a next attempt states as tried. A debug
    /// build fails a request placed on a worker its list's records name
    /// otherwise.
    ///
    /// A placement holds the lease of its decision where one was issued,
    /// and says what its host still owes of it
    /// ([`Placement::owes_events`]). Under a document where a count of
    /// sends is all that takes a word of a lease, and no sample is kept, a
    /// single request the call decides is issued no lease: one decided
    /// with no request made, and one the call made. Its placement owes
    /// its send, and counts it where the send is said
    /// ([`Placement::sent`]). A count that credits a send's remainder
    /// (`spill.uncached_credit`) takes that send less what its decision
    /// said the worker holds.
    ///
    /// Every decision of one call runs under the document in force where
    /// the call began. A document put in force during the call decides
    /// the next call ([`InProcess::apply`]).
    ///
    /// Under a document that states a tenant's highest band (`tenants`)
    /// the call decides the request in the lower of that band and the one
    /// it states ([`PlaceRequest::priority`]): the band is cut once, ahead
    /// of every read of it, and a first attempt whose band was cut is
    /// counted ([`Self::render_series`]).
    ///
    /// A call that answers a shed counts it, by its reason and by the name
    /// it is answered under ([`Self::render_series`]): once a call, whatever
    /// number of decisions the call made, and under the name the call
    /// answers. Every request pays one test of the call's answer for it,
    /// where the answer is final.
    ///
    /// # Errors
    ///
    /// [`Unplaced`]: why the request has no worker. Where a decision
    /// named workers and none can be sent to, a lease it was issued is
    /// given up at once, and the stages that take a release hear it, once
    /// a decision. A route's rule that panics passes its panic to the
    /// caller, behind the same release.
    ///
    /// [`Prompt::entry`]: super::request::Prompt::entry
    pub fn place<'a>(&'static self, request: &PlaceRequest<'a>) -> Result<Placement<'a>, Unplaced> {
        let placed = self.placed(request);
        // The call's answer is final here. A shed's two words are copied
        // out of the answer where it stands, and its count is owed until
        // the answer is handed on. No address of the answer is taken and
        // no call stands between its making and its hand-over, so it is
        // written once, into the host's room.
        let _owed = if let Err(Unplaced::Shed {
            reason, emptied_by, ..
        }) = placed
        {
            Some(Owed {
                engine: self,
                reason,
                name: emptied_by,
            })
        } else {
            None
        };
        placed
    }

    /// What [`Self::place`] answers, with nothing counted: the request's
    /// decision under the document in force where the call began. It has
    /// the one caller, which tests the answer as one value.
    fn placed<'a>(&'static self, request: &PlaceRequest<'a>) -> Result<Placement<'a>, Unplaced> {
        if request.encode.is_some() && !matches!(request.lists, WorkerLists::Encode(_)) {
            return Err(declined(ENCODE_ITEMS));
        }
        let document = self.in_force();
        placed_under(self.under(&document), request)
    }

    /// Waits for `ticket`'s turn. It ends at the turn, at the ticket's
    /// longest wait or at the close of the step
    /// ([`Self::close_admission`]). Dropped before it ends, it gives the
    /// ticket up, as a host does whose client left. The wait stands from
    /// this call: one dropped before its first poll gives the ticket up
    /// too. A ticket whose turn is never asked ends five seconds behind
    /// its turn or, with no turn, behind its longest wait. Until then a
    /// waiting ticket counts toward the hold's cap, and a turned one keeps
    /// the part its turn booked: [`Self::give_up`] is the host's word for
    /// it.
    ///
    /// The wait arms one timer, for the ticket's longest wait: a host
    /// polls it on a runtime that has one, and arms none of its own. A
    /// ticket that is on file no more has its turn at once: the request
    /// asked again with it is a new arrival.
    ///
    /// A ticket a controller issued waits here too. Its controller tells
    /// the turn on the host's session, and its longest wait runs on the
    /// host's clock, from the request's first answer. Where that wait
    /// passes the ticket is given up at its controller by name. Its wait
    /// ends as a turn does, with no turn told, where its host is to ask
    /// again: where a session stands on the host's link, and behind the
    /// pause of an ask that had no answer (`Asked::place`, under the
    /// feature `follower`).
    ///
    /// A ticket the host took for a request its controller gave no
    /// answer (`Asked::place`) waits here as well. No controller tells
    /// its turn: its wait ends for an ask to make again, at its band's
    /// longest wait, or at the close.
    pub fn turn(&'static self, ticket: Ticket) -> impl Future<Output = Turn> {
        self.turn_of(ticket.id)
    }

    /// Gives `ticket` up, by `reason`: its client left
    /// ([`ReleaseReason::ClientGone`]), or its host's wait was dropped
    /// ([`ReleaseReason::Abandoned`]). The ticket ends, a turn it held
    /// frees what it booked, and the tickets behind it move up. Its end
    /// is counted as `client`, whatever `reason` says
    /// ([`Self::render_series`]): a ticket holds no lease, and no count
    /// reads the reason. A ticket that is on file no more gives nothing
    /// up: a second call is safe. So is a call behind the close, which
    /// counted the ticket as `closed`. A ticket a controller issued is
    /// given up at that controller by name (`Released.ticket`): as its
    /// client's leaving under that reason, and as abandoned under any
    /// other.
    pub fn give_up(&self, ticket: Ticket, reason: ReleaseReason) {
        #[cfg(feature = "follower")]
        {
            let said = match reason {
                ReleaseReason::ClientGone => reason,
                _ => ReleaseReason::Abandoned,
            };
            if self.asked_ended(ticket.id, Some(said)) {
                return;
            }
        }
        let _ = reason;
        self.given_up(ticket.id);
    }

    /// Ends every ticket and holds no new one: the first step of a host's
    /// shutdown. Behind it [`Self::place`] sheds a request that would take
    /// a ticket, under [`ADMISSION_CLOSED`].
    /// A ticket whose turn came stands: its host places its request, or
    /// gives it up. It is counted as `closed` all the same, as every
    /// ticket on file is ([`Self::render_series`]). A second close ends
    /// nothing, and any thread may call it. A ticket a controller issued
    /// ends here too, and is given up at that controller by name. A queue
    /// a controller answers behind the close is given up at once: the
    /// asked call sheds its request under the same name.
    /// The close that closes the step writes one line of information to
    /// the log, with the tickets it ended: the requests their host
    /// refuses. It is written under a document that turns an admission
    /// on, and wherever the close ended a ticket. A close that ended none
    /// under a document with no admission is silent. The line counts a
    /// controller's tickets with the engine's own, and the tickets of
    /// requests whose ask got no answer.
    ///
    /// [`ADMISSION_CLOSED`]: crate::engine::decision::ADMISSION_CLOSED
    pub fn close_admission(&self) {
        self.close_tickets();
    }

    /// Places `request` by the controller's answer its host holds for it,
    /// and by this engine where it holds none: one placing call for a host
    /// that may run under a controller.
    ///
    /// With an answer it is the asked call's second half with its word,
    /// `Asked::place_saying`, to the letter: the placement by the answer,
    /// or the engine's own where the answer is given up, and why an answer
    /// that picked was given up ([`GivenUp`]). An answer keeps the engine
    /// it was asked of, and that engine decides where the answer is given
    /// up: a host asks and places by one engine. With `None` it is
    /// [`Self::place`], and it says no word.
    ///
    /// The answer's type is declared on every build of this engine. Where
    /// no client of a controller is built (the feature `follower` off) it
    /// has no value, so a host writes its placing path once and hands
    /// `None` there. A `None` written by hand names the answer's type,
    /// since the call is generic over the host's lists: a host that holds
    /// no such type calls [`Self::place`].
    ///
    /// # Errors
    ///
    /// [`Unplaced`], as [`Self::place`] answers it, or as the asked call's
    /// second half does where an answer is held.
    #[inline]
    pub fn place_by<'a, G: Generation>(
        &'static self,
        request: &PlaceRequest<'a>,
        answer: Option<Asked<'_, G>>,
    ) -> (Result<Placement<'a>, Unplaced>, Option<GivenUp>) {
        match answer {
            #[cfg(feature = "follower")]
            Some(asked) => asked.place_saying(request),
            #[cfg(not(feature = "follower"))]
            Some(asked) => match asked.never {},
            None => (self.place(request), None),
        }
    }
}

/// [`InProcess::place`] under the document `own` reads: the one in force,
/// or the one that document holds for the profile a request names
/// ([`InProcess::place_overriding`]).
///
/// Under a document that states a tenant's highest band (`tenants`) the
/// call goes on out of line, with a copy of the request cut to it
/// ([`placed_cut`]). A request under any other document pays this one
/// test, and so does such a copy.
#[inline(always)]
fn placed_under<'a>(
    own: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
) -> Result<Placement<'a>, Unplaced> {
    if own.cuts_bands() && !request.band_cut {
        return placed_cut(own, request);
    }
    match request.lists {
        // Whether a binding names a target source was decided when the
        // document was applied: under one that names none, a request
        // pays this test and no read of a header.
        WorkerLists::Pair(ref lists) if own.document.spec.names_target() => {
            target::pair(own, request, lists, None)
        }
        WorkerLists::Pair(ref lists) => pair::place(own, request, lists, &mut Call::default()),
        // What a single request over a list is asked first was decided
        // where the document was put in force: a request pays this one
        // test of it. A document held for a profile a request names says
        // its own.
        WorkerLists::Single(list) => match own.document.single_first {
            SingleFirst::Decision => single(own, request, Some(list), &mut Call::default()),
            // A request that states a rule of its route is asked a decision
            // under a document that asks a place first too: where its rule
            // is asked is its call's asks' to say. It pays this test of its
            // rule, which it paid inside that ask, and no frame of the ask.
            // The arm names the place's word alone: each ask that stands
            // out of line tests its own request's rule.
            SingleFirst::Place if request.admits.is_some() => {
                single(own, request, Some(list), &mut Call::default())
            }
            SingleFirst::Place => place_ahead(own, request, list),
            // The four other firsts stand out of line behind one arm: a
            // request that is asked a decision first, or its place, pays
            // the two tests of the word it paid. The arm names no word: one
            // that names its words is built as a test of their range ahead
            // of those two, three instructions more on every request asked
            // a decision first. `asked_out_of_line` names each of the four.
            first => first_ahead(own, request, list, first),
        },
        WorkerLists::None => single(own, request, None, &mut Call::default()),
        // A pair's lists and an encode request's are read where the
        // request holds them: a copy of either here costs every request
        // a larger frame.
        WorkerLists::Encode(ref lists) if own.document.spec.names_target() => {
            target::encode(own, request, lists)
        }
        WorkerLists::Encode(ref lists) => encode::three(own, request, lists),
    }
}

/// [`placed_under`] under a document that states a tenant's highest band
/// (`tenants`): the call goes on with a copy of `request` whose band is
/// cut to it (`Loaded::cut_copy`). Out of line and cold, with a body of
/// its own, so a request under a document that states no such band runs
/// none of it: no word of the copy stands in the body that places it.
#[cold]
#[inline(never)]
fn placed_cut<'a>(
    own: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
) -> Result<Placement<'a>, Unplaced> {
    placed_under(own, &own.cut_copy(request, true))
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/place/tests/mod.rs"]
mod tests;
