//! What a host's decisions stand on: the engine that makes a whole decision
//! and hears what its host says of the decision's lease.
//!
//! The engine decides over the worker objects its host lends and holds no
//! store. A [`DecisionGuard`](crate::tracking::DecisionGuard) holds a
//! decision of it. A host's own object asks it for a decision through
//! [`Decides`], and tells it of a lease through [`DecisionEngine`].
//!
//! **What a guard lends.** A guard lends its engine one view of the
//! decision it holds, with each word and with a pair's decode call
//! ([`HeldDecision`]): the pick, the lease as issued, the target its host
//! took and that target's place in the pick. An engine with a file of its
//! leases finds its record by the lease's id and reads nothing else. An
//! engine with none needs no table to find one: every fact a stage is told
//! of a request is in the view.
//!
//! **What an engine holds to**, whatever it decides over:
//!
//! - One clock. `now` is its host's reading of the clock a decision runs
//!   on. The request's clock value and the age of each sample a decision
//!   reads are counted from one origin.
//! - No count beside the workers' own. What the requests on their way book
//!   on a worker is read where its host counts them.
//! - A rule the document states is run or refused by name. An engine that
//!   is handed no overload verdict, no pins or no list for a rule the
//!   document states does not start under that document.
//! - No pick waits on another's. State every pick shares (the session
//!   table, the dispatch credit, a pool's turn) moves under an atomic or a
//!   lock no decision holds across its stages. One wait is a list's: the
//!   decisions that meet at a list's first ask wait for the one that fills
//!   its cell (`ListCell`).

use std::time::Instant;
#[cfg(feature = "in-process")]
use std::{borrow::Cow, fmt, sync::Arc};

#[cfg(feature = "in-process")]
use smg_worker::load::state::LoadSnapshot;

use super::{
    decision::{Decision, Pick, Survivors, Target, Targets, Trace},
    prompt_hashes::{HashSeeds, PromptHashes},
    sticky_sessions::SessionVerdict,
    view::{Constraints, Phase, RequestFacts, Session, SessionCountedUnder, WireModes, WorkerId},
};
use crate::{
    document::AppliedSpec,
    policies::consistent_hashing::LentRing,
    store::GatewayId,
    tracking::lease::{Lease, Said, Side},
};

/// A request its host makes under the document a decision is made under.
/// What the host reads of the applied document to state the request, the
/// sources of its routing key for one ([`AppliedSpec::key_sources_for`]),
/// is then of the same generation as the engine that decides.
///
/// Under a document that matches by a fact of the request, a maker asks
/// [`AppliedSpec::key_sources_of`] with the request's facts. For a model
/// whose first binding asks such a fact, [`AppliedSpec::key_sources_for`]
/// answers there only the sources that the bindings its requests can
/// take name alike. A host whose maker asks by the request says it on
/// its catalog
/// ([`StageRegistry::keying_by_binding`](crate::stages::StageRegistry::keying_by_binding)).
///
/// A request its host stated ahead is its own maker ([`Request`]).
///
/// The wire contract's `SnapshotRequest` is another thing: the operator's
/// call that reads the store's worker rows.
pub trait RequestMaker {
    /// The model of the request. An engine that keeps a seat for each
    /// model takes it by this, ahead of the load: the request
    /// [`RequestMaker::make`] makes names this model.
    fn model(&self) -> &str;

    /// The request, made under the document its decision is made under. An
    /// engine that keeps a seat makes it inside its hold of the seat: a
    /// maker that waits holds up the seat's other requests, and one that
    /// asks the engine again can wait on the seat it holds.
    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w>;

    /// The ring the request lends its binding's shadow profile and where
    /// the request stands on it, by the word of that profile alone: the
    /// profile `shadow` of the document. `None` from a maker that does not
    /// say, where the request is lent no ring and where it has no place
    /// on it: the shadow profile then reads the request as
    /// [`RequestMaker::make`] made it.
    ///
    /// An engine that runs a shadow asks this inside the shadow's own
    /// run, behind the live decision of that ask, and only where the
    /// shadow profile reads a ring, the profile that decides the request
    /// reads none and a worker stands to be placed. Under a pair's binding
    /// it asks this for a side's shadow profile, inside that side's run,
    /// where neither side's profile reads a ring and the shadow's filters
    /// kept a worker: one decision may ask a maker for its two sides' shadow
    /// profiles, which may read the ring by two words (a key's text and
    /// heads, or the heads of two rules): a maker answers each by the
    /// profile it names, and what it keeps of one answer is no answer for
    /// the other. A panic here is the shadow's fault, and the time it
    /// takes is the shadow's: spent, like the rest of a shadow's run,
    /// ahead of a later ask of the same call.
    ///
    /// There, for a side's shadow profile one of whose filters declares
    /// the ring need ([`Needs::ring`](crate::document::spec::Needs::ring)),
    /// it asks this ahead of the shadow's filters, which read the answer:
    /// it asks whether or not they keep a worker, and once a decision.
    /// Beside a pair the pair's default made, the decode's shadow makes no
    /// run of its own and follows the default's step: the engine asks
    /// this for such a profile there, and the filters that step asks read
    /// the answer.
    fn shadow_ring<'w>(
        &'w self,
        spec: &'w AppliedSpec,
        shadow: u16,
    ) -> Option<(&'w dyn LentRing, &'w [u64])> {
        let _ = (spec, shadow);
        None
    }

    /// What the request states where it is plain ([`Plain`]): `None` for
    /// every other request, and from a maker that does not say.
    ///
    /// An engine that decides over its host's lists asks this ahead of
    /// [`RequestMaker::make`], at its entry that issues a pick's lease. A
    /// place one pick of a picker decides reads no fact of a request, so a
    /// plain request of such a place is decided with none made: its routing
    /// key is not derived and no seed is drawn for it. The answer is cheap:
    /// it reads the document nowhere. That engine's entry that issues no
    /// lease never asks: it makes every request.
    ///
    /// A request held to places of its list
    /// ([`Constraints::places`](super::view::Constraints::places)) is not
    /// plain: that pick reads no constraint. A maker that states places
    /// answers `None` here. A retry is not plain either, by its number
    /// ([`RequestFacts::attempt`](super::view::RequestFacts::attempt)) or
    /// by a worker it names as tried: a pick that takes turns takes the
    /// list's turn there, and a retry takes none. A maker answers `None`
    /// for one.
    fn plain(&self) -> Option<Plain> {
        None
    }

    /// Whether the request states a value for the key of its place's
    /// sessions rule, as the request made would state it
    /// ([`RequestFacts::session_key`](super::view::RequestFacts::session_key)).
    /// `true` from a maker that does not say: its request may state one.
    ///
    /// An engine that decides over its host's lists asks this ahead of
    /// [`RequestMaker::make`], with the document, for a plain single
    /// request of a place whose sessions rule's assignment decides a
    /// request with no key by one pick, and of a place one pick decides
    /// under a rule that places no request without a key. It asks it of a
    /// place whose one scorer is the hash ring keyed by a key's own text
    /// too ([`RequestMaker::states_client_key`]), and nowhere else. A request
    /// that states no key is then decided by that pick where the pick
    /// finds its worker, with none made, as a plain request of a place one
    /// pick of a picker decides is: a pick that finds none leaves the
    /// request to its whole decision, which makes it. One that states a
    /// key, and one whose maker does not say, is made and decided as
    /// before.
    ///
    /// The answer is the making's own. A maker that reads the key of the
    /// document's sources answers by the rule that derives it
    /// ([`KeySources::derive`](crate::document::KeySources::derive)): a
    /// request answered `false` here and made with a key would have
    /// stepped past its pin.
    fn states_session_key(&self, spec: &AppliedSpec) -> bool {
        let _ = spec;
        true
    }

    /// Whether the request states a client's value, as the request made
    /// would state it
    /// ([`RequestFacts::client_key`](super::view::RequestFacts::client_key)):
    /// what a hash ring places a request by where it states no session's
    /// key. `true` from a maker that does not say: its request may state
    /// one.
    ///
    /// An engine that decides over its host's lists asks this ahead of
    /// [`RequestMaker::make`], with the document, for a plain single
    /// request of a place whose one scorer is the hash ring keyed by a
    /// key's own text, behind a [`RequestMaker::states_session_key`] that
    /// said the request states none, and nowhere else. The ring ranks no
    /// row for a request that states neither, and its picker draws such a
    /// request a worker among the ones the filters keep. So that request
    /// is decided by one pick where the pick finds its worker, with none
    /// made. One that states either value, and one whose maker does not
    /// say, is made and placed by the ring as before.
    ///
    /// The answer is the making's own. A maker that reads the value of the
    /// document's sources answers by the rule that derives it
    /// ([`KeySources::derive_client`](crate::document::KeySources::derive_client)):
    /// a request answered `false` here and made with a client's key would
    /// have left the worker the ring places it on.
    fn states_client_key(&self, spec: &AppliedSpec) -> bool {
        let _ = spec;
        true
    }

    /// The length of the request's text in characters, as the request made
    /// would state it
    /// ([`RequestFacts::prompt_chars`](super::view::RequestFacts::prompt_chars)):
    /// zero for a request of token ids or of no text, and from a maker
    /// that does not say.
    ///
    /// An engine that decides over its host's lists asks this where it
    /// issues the lease of a plain request's pick, which states the
    /// length, and nowhere else. So [`RequestMaker::plain`] stays cheap,
    /// and a text is passed over once a request: here for a pick that is
    /// leased ahead of the request's making, and at the making otherwise.
    fn prompt_chars(&self) -> u32 {
        0
    }

    /// The length of the request's text in bytes, as the request made
    /// would state it
    /// ([`RequestFacts::prompt_bytes`](super::view::RequestFacts::prompt_bytes)):
    /// zero for a request of token ids or of no text, and from a maker
    /// that does not say. Asked where [`RequestMaker::prompt_chars`] is,
    /// for the same lease. It costs no pass over the text.
    fn prompt_bytes(&self) -> u32 {
        0
    }

    /// The request's id, as the request made would state it
    /// ([`Request::id`]): empty for a request that states none.
    ///
    /// An engine that decides over its host's lists asks this under a
    /// document that keeps a sample of its decisions (`explain.sample`),
    /// for a plain request one pick decided, and under no other document.
    /// A kept decision is found by its request's id. A request that states
    /// none is found by the id its host states for it
    /// ([`Self::explain_id`]), and is not counted and not kept where it
    /// has neither.
    ///
    /// The trait's answer makes the request to read its id. A maker that
    /// holds the id answers with no making, as the call that places a
    /// request does.
    fn request_id<'w>(&'w self, spec: &'w AppliedSpec) -> &'w [u8] {
        self.make(spec).id
    }

    /// The id a kept decision of the request is found by where the request
    /// states no id of its own: its host's name for it. Empty from a maker
    /// that states none, as a served controller's is: its frame's id is the
    /// request's own.
    ///
    /// It is no id of the request made. An id of the request made is a
    /// source of its routing value and stands on its lease, so a host's
    /// name stated there would key a request that states no id. Asked
    /// under a document that keeps a sample, of a request that states no
    /// id of its own, and nowhere else.
    fn explain_id(&self) -> &[u8] {
        &[]
    }

    /// Where a worker's object counts the requests of the request's
    /// session key ([`SessionCountedUnder`]). The trait's answer is the
    /// key's own text, where the caller's own guard counts each request it
    /// sends. A host that serves no request counts by the decisions it
    /// holds on file, and answers the session's number.
    ///
    /// An engine that decides over its host's lists asks this for a
    /// document with a stage that reads the count
    /// ([`Needs::session_in_flight`](crate::document::spec::Needs::session_in_flight)),
    /// and reads each worker's count under the name it gives
    /// ([`SessionCountedUnder::name`]). It asks under no other document.
    fn session_counted_under(&self) -> SessionCountedUnder {
        SessionCountedUnder::KeyText
    }

    /// The load reports of the host's workers, as the host holds them for
    /// this decision: its load monitor's snapshot, borrowed once. An engine
    /// that decides over its host's lists reads each worker's report there,
    /// and every record of one decision in the one snapshot. A host hands
    /// it where the document reads reports
    /// ([`Needs::loads`](crate::document::spec::Needs::loads)) or a named
    /// signal
    /// ([`Needs::signal_cells`](crate::document::spec::Needs::signal_cells)),
    /// whose values the same reports state. Where it hands none, a decision
    /// reads the newest snapshot the engine's own task keeps at hand
    /// ([`InProcess::run`](super::in_process::InProcess::run));
    /// under no snapshot a record carries no report and a signal reads no
    /// value. A host whose document holds a stage that keeps load reports
    /// ([`Lifecycle::keeps_loads`](crate::stages::Lifecycle::keeps_loads))
    /// hands none: the task tells such a stage a report ahead of the
    /// snapshot it keeps, and a snapshot handed here is outside that order.
    #[cfg(feature = "in-process")]
    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        None
    }

    /// The entry of the request's prompt in the host's token tree of sent
    /// prefixes ([`CacheIndexes::token_tree`]), as its host names it
    /// ([`TokenKey`]): `None` from a host that names the prompt no entry,
    /// and from a maker that does not say. A host that holds no token id
    /// of the prompt can still name one, by ids of its own making
    /// ([`TokenKey::tokens`]). `page` is the tree's page in ids, which
    /// the marker of a cache partition fills whole.
    ///
    /// Under a hash index it is the request's entry in the placement map
    /// the host lends ([`CacheIndexes::placement_map`]), asked for at a
    /// page of one token: the marker is then the partition's two ids.
    ///
    /// Asked at most once a decision, and only where the host lends the
    /// request's place such a tree or map: never by a place one pick
    /// decides, and never by an engine that reads its own rows. A pair's
    /// decision asks once for its two sides, by the page of the first
    /// side whose list holds a tree, the prefills' ahead of the decodes':
    /// the other side walks its tree by the same entry where its page is
    /// the same.
    ///
    /// [`CacheIndexes::token_tree`]: crate::engine::CacheIndexes::token_tree
    /// [`CacheIndexes::placement_map`]: crate::engine::CacheIndexes::placement_map
    #[cfg(feature = "in-process")]
    fn token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        let _ = page;
        None
    }

    /// The entry of the request's prompt in the host's string tree of sent
    /// prefixes ([`CacheIndexes::string_tree`]), as its host names it
    /// ([`TextKey`]): `None` from a host that holds the prompt's token ids,
    /// whose request is decided by them, from one that holds no text of it,
    /// and from a maker that does not say.
    ///
    /// Asked at most once a decision, of a request hashed by its text, and
    /// only where the host lends the request's place such a tree. A host
    /// that makes the key (a partition's marker ahead of the text) makes it
    /// here, for such a decision alone.
    ///
    /// [`CacheIndexes::string_tree`]: crate::engine::CacheIndexes::string_tree
    #[cfg(feature = "in-process")]
    fn text_key(&self) -> Option<TextKey<'_>> {
        None
    }

    /// Whether the request's caller sends it to `target`, a target of the
    /// decision's pick. A decision that stores where its prompt went, in
    /// the host's token tree or placement map ([`Self::token_key`]), in
    /// its string tree ([`Self::text_key`]) or in the engine's record of
    /// sent prefixes, asks it of the pick's targets, best first,
    /// and stores the prompt for the first one answered `true`: for none
    /// where each is answered `false`, so neither names a worker the
    /// request was not sent to. A pair's decode decided again asks it of
    /// each target, and its maker answers for the target's decode alone:
    /// the prefill a target names was sent already.
    ///
    /// It is asked behind the pick and ahead of the decision's lease,
    /// inside the decision: an answer asks the engine nothing. No other
    /// decision asks it.
    ///
    /// `true` from a maker that does not say: its caller sends to the
    /// first target of a decision. A maker whose caller may send to a
    /// later target answers it, or the first target is named for a prompt
    /// that went to another.
    #[cfg(feature = "in-process")]
    fn sends_to(&self, target: &Target) -> bool {
        let _ = target;
        true
    }

    /// Whether the request's caller sends to the encoder at `position` of
    /// its encoders' list, one an encode request's decision placed an item
    /// on. A caller that cannot send to such an encoder sends the request
    /// to no target of that pick. So a decision that stores where its
    /// prompt went asks it of the placed encoders first, a place once, and
    /// stores the prompt for no target where one is answered `false`: it
    /// asks of no encoder behind that answer.
    ///
    /// It is asked where [`Self::sends_to`] is, ahead of that question:
    /// inside the decision, where an answer asks the engine nothing.
    ///
    /// `true` from a maker that does not say. The call that places a
    /// request answers by whether the encoder can be sent to now, and
    /// keeps the answer for its own read of that encoder. It asks its
    /// route's rule of no encoder.
    #[cfg(feature = "in-process")]
    fn sends_to_encoder(&self, position: u32) -> bool {
        let _ = position;
        true
    }
}

impl RequestMaker for Request<'_> {
    fn model(&self) -> &str {
        self.facts.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        *self
    }

    fn plain(&self) -> Option<Plain> {
        let (facts, cx) = (&self.facts, &self.constraints);
        // A first attempt by each of a retry's two signs: its number, and
        // the workers it names as tried. A retry whose tried worker left
        // its list names none and states its number alone.
        let plain = facts.attempt == 0
            && facts.tried.is_empty()
            && cx.excluded.is_empty()
            && cx.subset_hint.is_none()
            && cx.demands.is_none()
            && !cx.overload_lifted
            && !cx.decode_later
            && cx.stalled.is_empty()
            && cx.places.is_none();
        plain.then_some(Plain {
            phase: facts.phase,
            wires: cx.wire_modes,
            prompt_tokens: facts.prompt_tokens,
        })
    }

    // The request is made: its facts state the key or none.
    fn states_session_key(&self, _: &AppliedSpec) -> bool {
        !self.facts.session_key.is_none()
    }

    // And its client's key or none.
    fn states_client_key(&self, _: &AppliedSpec) -> bool {
        self.facts.client_key != 0
    }

    fn prompt_chars(&self) -> u32 {
        self.facts.prompt_chars
    }

    fn prompt_bytes(&self) -> u32 {
        self.facts.prompt_bytes
    }

    fn request_id<'w>(&'w self, _: &'w AppliedSpec) -> &'w [u8] {
        self.id
    }
}

/// What a plain request states ([`RequestMaker::plain`]): all that a pick
/// which reads no fact of a request still needs of it.
///
/// A request is plain where it is a first attempt that asks nothing beyond
/// a worker of its list: it states no attempt past its first
/// ([`RequestFacts::attempt`](super::view::RequestFacts::attempt)), names
/// no worker tried or just missed, states no subset hint, no hard demand,
/// no later decode and no places of its list, lifts no veto, and no
/// standing veto of its host masks a row. A retry is not plain by either
/// of its signs, its number or a worker it names as tried: a pick that
/// takes turns gives a retry no turn of its list.
///
/// A lease issued for a plain request that was never made states no
/// session: a place one pick decides has no sessions rule, or its request
/// states no key of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Plain {
    /// The request's phase
    /// ([`RequestFacts::phase`](super::view::RequestFacts::phase)).
    pub phase: Phase,
    /// The wires its host dials for it
    /// ([`Constraints::wire_modes`](super::view::Constraints::wire_modes)).
    pub wires: WireModes,
    /// The size of its prompt in tokens, as the request made would state it
    /// ([`RequestFacts::prompt_tokens`](super::view::RequestFacts::prompt_tokens)):
    /// a lease issued for it states the size. Its text's two lengths are
    /// asked apart, where that lease is issued
    /// ([`RequestMaker::prompt_chars`], [`RequestMaker::prompt_bytes`]).
    pub prompt_tokens: u32,
}

impl Plain {
    /// A plain request's phase, its wires and its prompt's size in tokens. It
    /// takes every field whose silence would change an answer with no word, as
    /// a size left out would be told to the stages as zero, and a later field
    /// with a true neutral value joins by assignment. It checks nothing. Code
    /// outside this crate starts here: the record gains fields, so no literal
    /// of it builds there.
    #[inline]
    #[must_use]
    pub const fn of(phase: Phase, wires: WireModes, prompt_tokens: u32) -> Self {
        Self {
            phase,
            wires,
            prompt_tokens,
        }
    }
}

/// The entry of a request's prompt in its host's token tree of sent
/// prefixes, named by the request's host ([`RequestMaker::token_key`]).
///
/// The naming is the host's, as it is for a prompt's hashes
/// ([`HashSeeds`]). A host that partitions its workers' caches hands the
/// prompt's ids behind a marker of the partition, so two partitions part
/// within the marker, and says how long the marker is. The engine keeps two
/// partitions apart exactly as well as these ids do.
///
/// Under a hash index it is the prompt's entry in the placement map the
/// host lends ([`CacheIndexes::placement_map`]), asked for at a page of one
/// token. The marker is then two ids, which are hashed ahead of each head,
/// or none: an entry with a marker of any other length names nobody.
/// The map is keyed by token ids, so an entry that states a unit for its
/// pages ([`TokenKey::page_tokens`]) names nobody there either.
///
/// It is never a field of a request's facts: no stage, trace or kept
/// sample holds a client's tokens. Its `Debug` prints sizes alone.
///
/// [`CacheIndexes::placement_map`]: crate::engine::CacheIndexes::placement_map
#[cfg(feature = "in-process")]
#[non_exhaustive]
pub struct TokenKey<'a> {
    /// The ids the tree is matched and written by, or the placement map
    /// read and written by: the prompt's token ids, behind the partition's
    /// marker where the request has one. A host that holds no token id of
    /// the prompt can name it by ids of its own making, and says how many
    /// tokens a page of them stands for ([`Self::page_tokens`]). The
    /// crate's controller writes each block's hash as one page, behind one
    /// page of the partition's seed that it states as the marker, and
    /// states the block's size as the unit. A match then holds the whole
    /// blocks two prompts share from their start, and no block more. It
    /// names a request hashed by its text the same way, a page a window.
    pub tokens: Cow<'a, [u32]>,
    /// How many of the leading ids are the marker and no part of the
    /// prompt: a match's length has them taken off. Zero with no partition.
    pub marker: usize,
    /// How many tokens one page of the lent tree stands for, for a host
    /// whose ids are no token ids. Zero says that an id is a token.
    ///
    /// Under a unit the engine counts a match by the tree's whole pages
    /// behind the marker, each as this many tokens, and the entry's size
    /// by the same rule: the pages its ids fill, less the marker's. The
    /// marker is then a whole number of pages: one that ends inside a page
    /// takes that page off with it. A last page the entry's ids do not
    /// fill is no page: the tree holds none of it. A count past what 32
    /// bits hold is read as the most they hold.
    ///
    /// For a request hashed by its text the unit is the tokens one window
    /// stands for, its bytes over
    /// [`TEXT_BYTES_PER_TOKEN`](crate::engine::TEXT_BYTES_PER_TOKEN), and
    /// the engine states that request's match in bytes
    /// ([`TreeMatch`](crate::engine::TreeMatch)).
    ///
    /// A placement map has no page, and its boundaries count token ids: an
    /// entry that states a unit names nobody there.
    pub page_tokens: u32,
}

#[cfg(feature = "in-process")]
impl<'a> TokenKey<'a> {
    /// An entry's ids and its marker's length. It takes every field whose
    /// silence would change an answer with no word, as a marker left out would
    /// move a match's length, and a later field with a true neutral value
    /// joins by assignment. A host with no partition states the marker zero.
    /// The unit of a page is such a later field ([`Self::page_tokens`]):
    /// zero from here, an id a token.
    /// It checks nothing. Code outside this crate starts here: the record
    /// gains fields, so no literal of it builds there.
    #[inline]
    #[must_use]
    pub const fn of(tokens: Cow<'a, [u32]>, marker: usize) -> Self {
        Self {
            tokens,
            marker,
            page_tokens: 0,
        }
    }
}

#[cfg(feature = "in-process")]
impl fmt::Debug for TokenKey<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TokenKey")
            .field("tokens", &self.tokens.len())
            .field("marker", &self.marker)
            .field("page_tokens", &self.page_tokens)
            .finish()
    }
}

/// The entry of a request's prompt in its host's string tree of sent
/// prefixes, named by the request's host ([`RequestMaker::text_key`]): the
/// text's counterpart of [`TokenKey`], for a request that holds no token
/// ids.
///
/// The naming is the host's. A host that partitions its workers' caches
/// hands the prompt's text behind a marker of the partition and says how
/// long the marker is, in characters, the unit its tree matches by.
///
/// It is never a field of a request's facts: no stage, trace or kept
/// sample holds a client's text. Its `Debug` prints sizes alone.
#[cfg(feature = "in-process")]
#[non_exhaustive]
pub struct TextKey<'a> {
    /// The text the tree is matched and written by: the prompt's text,
    /// behind the partition's marker where the request has one.
    pub text: Cow<'a, str>,
    /// How many of the leading characters are the marker and no part of
    /// the prompt: a match's length has them taken off. Zero with no
    /// partition.
    pub marker: usize,
}

#[cfg(feature = "in-process")]
impl<'a> TextKey<'a> {
    /// An entry's text and its marker's length in characters. It takes every
    /// field whose silence would change an answer with no word, as a marker
    /// left out would move a match's length, and a later field with a true
    /// neutral value joins by assignment. A host with no partition states the
    /// marker zero. It checks nothing. Code outside this crate starts here:
    /// the record gains fields, so no literal of it builds there.
    #[inline]
    #[must_use]
    pub const fn of(text: Cow<'a, str>, marker: usize) -> Self {
        Self { text, marker }
    }
}

#[cfg(feature = "in-process")]
impl fmt::Debug for TextKey<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextKey")
            .field("text", &self.text.len())
            .field("marker", &self.marker)
            .finish()
    }
}

/// What a guard holds of its decision, lent to its engine for one word
/// ([`DecisionEngine::say`]) or for a pair's decode call
/// ([`Decides::decide_decode_under`]). It is read before the word
/// moves the guard.
///
/// An engine that keeps no file of its leases tells its stages of a request
/// from this alone, by one rule: a side's later word is told under the
/// lease that side was issued under, field for field, but for the two a
/// dispatch moves, its `target_index` and the worker it books. The lease
/// here is a single's or the prefill side's. The decode side's differs
/// from it in its side, in the worker it books (the decode of the pick's
/// first target where the side was issued with its prefill, the decode of
/// the target taken where it stood chosen), in its session
/// ([`HeldDecode::session`]) and, behind a decode call, in its three sizes
/// ([`HeldDecode::tokens`], [`HeldDecode::chars`] and
/// [`HeldDecode::bytes`]). A decode issued later is dated at its
/// issue, the decode call's instant or its dispatch's, and its later words
/// bear the first decision's instant, which is this lease's
/// ([`Lifecycle::on_decision_issued`](crate::stages::Lifecycle::on_decision_issued)).
///
/// The record gains fields: this crate alone builds it, in a guard and for a
/// lease a store holds, and a pattern of it outside this crate ends with `..`.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct HeldDecision<'a> {
    /// The pick the guard holds: the first decision's, or a decode call's
    /// once one picked.
    pub decision: &'a Decision,
    /// The lease as its decision issued it: a single's, or the prefill
    /// side's of a pair.
    pub lease: &'a Lease,
    /// The place in the pick of the target taken. An end and a release
    /// carry no index of their own. Behind a decode call that picked, it is
    /// the place in that call's pick, for the prefill's later words too:
    /// the guard keeps one index for both sides, and the worker a side
    /// books stands.
    pub index: u8,
    /// The target its host took: the pick's first, or the one a take moved
    /// to. A pair's decode is in it.
    pub target: &'a Target,
    /// A pair's decode side, read under a pair's lease alone
    /// ([`Lease::side`] is [`Side::Prefill`]). A single's lease has none:
    /// its handle lends no session, the lease's own size and a side that
    /// never stood chosen, and no reader takes them.
    pub decode: HeldDecode,
}

/// What a guard holds of a pair's decode side ([`HeldDecision::decode`]):
/// what that side's lease does not share with the prefill side's, and
/// where the side stands as the word finds it.
///
/// The record gains fields: this crate alone builds it, in a guard and for a
/// lease a store holds, and a pattern of it outside this crate ends with `..`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct HeldDecode {
    /// The pair's session under the decode phase
    /// ([`DecideOutcome::decode_session`]): a value of the decode side's
    /// lease that the prefill side's does not give.
    pub session: Session,
    /// The prompt size the side's words state ([`Lease::tokens`]): the size
    /// the side was issued under. That is the first decision's where the
    /// side was issued with its prefill or goes out with no call, and a
    /// decode call's own once one picked the side.
    pub tokens: u32,
    /// The characters of the text the side's words state
    /// ([`Lease::chars`]), by the rule of [`Self::tokens`]: the first
    /// decision's, and a decode call's own once one picked the side.
    pub chars: u32,
    /// The bytes of that text ([`Lease::bytes`]), by the same rule.
    pub bytes: u32,
    /// The side stood chosen until this word: its request stated the later
    /// decode, no decode call picked it, and nothing was issued for it.
    /// The side's dispatch said under this is its issue too, dated at the
    /// word's instant.
    pub chosen: bool,
}

/// What the one entry answers its host ([`Decides::decide_under`]).
///
/// The answer is written where its host reads it and matched at once: it
/// is not kept, so the two forms differ in size freely. A whole decision in
/// a box would be an allocation a decision.
///
/// The enum is closed: a `match` that covers these two forms needs no arm
/// for the rest, and a third form would be a breaking change. Where a host
/// keeps an arm for the rest, an `else` or an `if let`, a third form would
/// be taken as the rest is.
#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "matched where it is returned; a boxed decision would allocate at each one"
)]
#[expect(
    clippy::exhaustive_enums,
    reason = "closed by its doc: a match that covers both forms needs no arm for the rest"
)]
pub enum Decided {
    /// A pick of which nothing is owed ([`AlonePick`]): the host sends to
    /// the worker at the place and tells the engine no more.
    Alone(AlonePick),
    /// A decision as a guard holds it
    /// ([`DecisionGuard::holding`](crate::tracking::DecisionGuard::holding)),
    /// and whether the request its maker made stated the later decode
    /// ([`Constraints::decode_later`](super::view::Constraints::decode_later)).
    Whole(DecideOutcome, bool),
}

impl Decided {
    /// The whole decision, for a host that handed no single list of its
    /// own. No place answers such a host ([`AlonePick`]), so `None` there
    /// is its engine's fault.
    #[must_use]
    pub fn whole(self) -> Option<(DecideOutcome, bool)> {
        match self {
            Self::Whole(decided, later) => Some((decided, later)),
            Self::Alone(_) => None,
        }
    }
}

/// A plain single request's pick, where the document decides the request's
/// place by one pick and no stage of the document takes a word on a lease
/// ([`Lifecycle::hears`](crate::stages::Lifecycle::hears)). The pick is
/// the profile's picker's, or its sessions rule's assignment's for a
/// request that states no key of the rule
/// ([`RequestMaker::states_session_key`]).
///
/// The worker is the one at `place` of the list its host handed
/// (`WorkerLists::Single`): the pick landed on it and read it eligible at
/// this call. No request was made for the pick, no lease is
/// issued, no id is taken and nothing is dated. The host sends to the
/// worker and owes the engine no word of the request.
///
/// Under a document that keeps a sample of its decisions the answer is the
/// same place. The engine keeps every Nth such pick as a decision of one
/// target ([`Self::decision`]), under the id its maker states
/// ([`RequestMaker::request_id`]) and dated for its record alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct AlonePick {
    /// The worker's place in the list.
    pub place: u32,
    /// The profile the pick was made under, by its position in the
    /// document: with `generation`, what a host counts the decision under.
    pub profile: u16,
    /// The document's generation.
    pub generation: u64,
}

impl AlonePick {
    /// The pick as a decision that names its one worker, by `id` and
    /// `dp_rank`: what a lease is issued for where a stage takes a word,
    /// and what a host's trace of the pick shows. The trace is a drawn
    /// pick's: no pass over the pool ran, so it counts no survivor, and no
    /// seed was drawn for it.
    #[must_use]
    pub fn decision(self, id: WorkerId, dp_rank: u16) -> Decision {
        let mut targets = Targets::new();
        targets.push(Target {
            position: self.place,
            id,
            dp_rank,
            pair: None,
        });
        let mut trace = Trace {
            profile: self.profile,
            survivors: Survivors::NOT_COUNTED,
            top_len: 1,
            generation: self.generation,
            ..Trace::default()
        };
        trace.top[0] = (id, 0.0);
        Decision::Pick(Pick {
            targets,
            trace,
            session_verdict: SessionVerdict::None,
        })
    }
}

/// An engine a host tells of each lease, and reads the document in force
/// of. What it decides for stands beside it ([`Decides`]).
pub trait DecisionEngine {
    /// What the host says of a lease at `now`: a side's dispatch, a side's
    /// end, or a release. `held` is the guard's view of the decision at the
    /// word. The word names its side. Whoever applies the word tells the
    /// stages of the engine that issued the lease, once. A decode that
    /// stood chosen ([`HeldDecode::chosen`]) goes out with no
    /// decode call: its dispatch tells the side's issue first.
    fn say(&self, gateway: GatewayId, held: &HeldDecision<'_>, said: Said, now: Instant);

    /// One pass of the engine's clock at `now`, about once a second: what
    /// lives past its end is ended, and what was told of it is said.
    fn sweep(&self, now: Instant);

    /// Reads the document in force. A host names a profile, reads a
    /// binding's key sources and a document's own rules here, under the
    /// generation a decision made at this instant would run.
    fn with_spec<R>(&self, read: impl FnOnce(&AppliedSpec) -> R) -> R;

    /// The block hashes of a request's prompt for `model`, as the
    /// generation in force reads them: its token blocks, its text blocks,
    /// or both, under `seeds`.
    fn prompt_hashes(
        &self,
        model: &str,
        tokens: Option<&[u32]>,
        text: Option<&str>,
        seeds: HashSeeds,
    ) -> PromptHashes;

    /// How many decisions panicked, a shadow's beside a live decision that
    /// stood among them.
    fn faults(&self) -> u64;
}

/// An engine that decides the requests a maker `M` makes. An engine says
/// by its implementations which makers it decides for: one that asks more
/// of a maker than a request names that as the bound of its own
/// implementation.
pub trait Decides<M: RequestMaker>: DecisionEngine {
    /// One decision for `gateway`'s request at `now`, on the calling
    /// thread: the binding, its rules, the plan and the profile, for the
    /// request `maker` makes under the document in force.
    ///
    /// The answer is whole ([`Decided::Whole`]) or a place alone
    /// ([`Decided::Alone`]). A whole pick comes with its lease where a
    /// stage of the document takes a word on one, issued before the answer
    /// leaves: the stages that take the issue have heard of the request,
    /// and its booking stands on the first target. The flag beside it says
    /// whether the request the maker made stated the later decode
    /// ([`Constraints::decode_later`](super::view::Constraints::decode_later)).
    /// A place answers only a maker that hands a single list and says its
    /// request plain ([`RequestMaker::plain`]).
    ///
    /// # Errors
    ///
    /// [`DecisionRefused`]: the engine made no decision for the request.
    fn decide_under(
        &self,
        gateway: GatewayId,
        maker: &M,
        now: Instant,
    ) -> Result<Decided, DecisionRefused>;

    /// A pair's decode, decided again behind its prefill's dispatch: among
    /// the decodes of the prefill the host holds, as they stand at `now`.
    /// `held` is the view of the guard that holds the first decision: the
    /// pair's lease as issued, and the target its host took, which names
    /// the held prefill. The guard asks only where its prefill is
    /// dispatched and not ended and its decode stands chosen. A pick
    /// issues the decode side under the lease's id.
    ///
    /// # Errors
    ///
    /// [`DecisionRefused`]: the engine made no decision for the call.
    fn decide_decode_under(
        &self,
        gateway: GatewayId,
        maker: &M,
        held: &HeldDecision<'_>,
        now: Instant,
    ) -> Result<DecideOutcome, DecisionRefused>;
}

/// A request and its constraints as the host holds them. A door reads
/// these facts in process. A link carries them to the controller.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Request<'a> {
    /// The request's id as the host states it: its lease keeps the id's
    /// fingerprint.
    pub id: &'a [u8],
    /// The request as the engine reads it. The deciding view supplies the
    /// clock value, affinity, named rows, lease counts and the key's count
    /// under a rule with an in-flight cap. A budget of 0 leaves a decision
    /// in process unbounded. Over a link it says the request's time is spent.
    pub facts: RequestFacts<'a>,
    /// What the host alone knows.
    pub constraints: Constraints<'a>,
}

impl<'a> Request<'a> {
    /// A request's id and its facts, under the constraints' default. It takes
    /// the facts: a request of default facts names no model, and the engine
    /// finds a request's binding by its model. A host that knows more assigns
    /// its constraints. It checks nothing. Code outside this crate starts
    /// here: the record gains fields, so no literal of it builds there.
    #[inline]
    #[must_use]
    pub fn of(id: &'a [u8], facts: RequestFacts<'a>) -> Self {
        Self {
            id,
            facts,
            constraints: Constraints::default(),
        }
    }
}

/// A decision as its host takes it.
#[derive(Debug)]
#[non_exhaustive]
pub struct DecideOutcome {
    /// The engine's decision.
    pub decision: Decision,
    /// The lease issued for a pick, with the target index it books. For
    /// a pair this is the prefill side. `None` for a decision that
    /// picks no worker, and for a pick that takes no lease: a single
    /// request's, or a pair's first, of which the engine is owed no word.
    pub lease: Option<Leased>,
    /// A pair's session under the decode phase: the decode side's lease
    /// carries it, and it cannot be told from the prefill side's. A guard
    /// lends it back with each word
    /// ([`HeldDecision`]).
    /// [`Session::NONE`] for a single, for a pair with no key or no lease,
    /// and from an engine whose file of leases holds the decode side whole.
    pub decode_session: Session,
}

impl DecideOutcome {
    /// Whether the lease is a pair's prefill side. The decode side's
    /// lease shares its id and dispatch span.
    #[must_use]
    pub fn pair(&self) -> bool {
        self.lease
            .is_some_and(|leased| leased.lease.side == Side::Prefill)
    }

    /// The outcome again, part by part: each of the three is a plain copy.
    /// For a caller that reads the outcome in the room its call keeps and
    /// holds it elsewhere: the value is then written once, into the place
    /// that holds it.
    ///
    /// The copy carries the same lease. One guard at most is made of an
    /// outcome: taken by value an outcome had one owner, and a second
    /// guard of it did not compile. The room a guard was made from is read
    /// as a value alone from then on: a second guard of it would say the
    /// lease's words twice.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) const fn copied(&self) -> Self {
        Self {
            decision: self.decision,
            lease: self.lease,
            decode_session: self.decode_session,
        }
    }
}

/// A pick's lease as its host receives it, with its dispatch deadline.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Leased {
    /// The lease issued for the pick.
    pub lease: Lease,
    /// When its dispatch span ends on the host's clock. The store ends
    /// leases whose dispatch span has passed and whose dispatch is still
    /// owed.
    pub due: Instant,
}

/// Why a door has no decision for a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecisionRefused {
    /// The request is a decode or encode side sent on its own. A pair is
    /// asked at its prefill, and that one request decides both sides.
    PairSide,
    /// The store filed no lease for the pick, at the second try too: its
    /// term mints no id, or another hand raised it under both tries.
    Unleased,
    /// The decision panicked. It cost this request alone: the next one
    /// decides on new buffers.
    Faulted,
    /// The store takes no decode side under the lease a decode call
    /// named, for the reason it carries.
    Decode(DecodeRefused),
}

/// Why a call could not issue the decode side of a pair's lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeRefused {
    /// No lease of the gateway under that id.
    NoLease,
    /// The lease was filed without a chosen decode side. The engine's own
    /// call on a handle held over a link is refused by this name too, past
    /// the names a file of leases would refuse it by.
    NotChosen,
    /// The prefill side is waiting for dispatch or has ended.
    PrefillNotHeld,
    /// The chosen side was already issued or dispatched, even if it has
    /// ended, or its host gave it up, or it took as many calls as one
    /// lease takes.
    DecodeStands,
}
