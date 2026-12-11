//! The traits a host decides through ([`Decides`]) and reports each decision's lease through
//! ([`DecisionEngine`]), with the request and answer types they carry.
//!
//! The engine reads the worker objects its host owns and keeps no store; a decision's guard
//! lends it a view of the decision with each lifecycle event ([`HeldDecision`]).
//!
//! # Invariants
//!
//! - One clock: `now` is the host's reading of the clock a decision runs on; the request's
//!   clock value and the age of each sample a decision reads count from one origin.
//! - No count beside the workers' own: what in-flight requests book on a worker is read where
//!   its host counts them.
//! - A rule the spec states is run or refused by name: an engine handed no overload verdict, no
//!   pins or no list for such a rule does not start under that spec.
//! - No pick waits on another's: state every pick shares (the session table, the dispatch
//!   credit, a pool's turn) moves under an atomic or a lock no decision holds across its stages.
//!   The one wait: decisions that meet at a list's first ask wait for the one that fills its
//!   cell (`ListCell`).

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

/// Makes a host's request under the spec the decision runs under, so what the host reads of
/// the spec, such as its routing key's sources ([`AppliedSpec::key_sources_for`]), is of the
/// deciding generation. Where a model's first binding matches by a request fact,
/// `key_sources_for` answers only the sources its possible bindings read alike; a maker asking
/// [`AppliedSpec::key_sources_of`] with the facts instead declares it on its stage registry
/// ([`StageRegistry::keying_by_binding`](crate::stages::StageRegistry::keying_by_binding)).
/// Where a method says when it is asked, that is the in-process engine (`InProcess`).
pub trait RequestMaker {
    /// The request's model: the one the request [`RequestMaker::make`] makes names. An engine
    /// that keeps a seat per model takes the seat by this, before the request is made.
    fn model(&self) -> &str;

    /// The request, made under the spec its decision runs under. An engine that keeps a seat
    /// makes it while holding the seat: a maker that waits holds up the seat's other requests,
    /// and one that asks the engine again can wait on the seat it holds.
    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w>;

    /// The ring lent to the binding's shadow profile `shadow` (its position in the spec) and
    /// the request's positions on it, for that profile alone; `None` by default. Asked only for
    /// a shadow, behind the live decision, where the shadow profile reads a ring and the
    /// deciding one none. A pair's two sides may ask with profiles that read the ring
    /// differently: answer each by its own. A panic or a delay here is the shadow's.
    fn shadow_ring<'w>(
        &'w self,
        spec: &'w AppliedSpec,
        shadow: u16,
    ) -> Option<(&'w dyn LentRing, &'w [u64])> {
        let _ = (spec, shadow);
        None
    }

    /// What the request states where it is plain ([`Plain`]); `None` otherwise and by default.
    /// Asked before [`RequestMaker::make`] at the entry that issues a pick's lease, so a plain
    /// request at a place one pick decides is decided unmade; it reads no spec, so it is cheap.
    /// Not plain: a retry, by its number or a worker it names as tried, and a request held to
    /// places of its list ([`Constraints::places`](super::view::Constraints::places)).
    fn plain(&self) -> Option<Plain> {
        None
    }

    /// Whether the request, once made, states a session key
    /// ([`RequestFacts::session_key`](super::view::RequestFacts::session_key)); `true` by
    /// default, since it may.
    ///
    /// Asked before [`RequestMaker::make`] only for a plain single request at a place whose
    /// sessions rule assigns a keyless request by one pick, a place one pick decides under a
    /// rule that places no keyless request, or a place whose only scorer is a hash ring keyed by
    /// a key's text. One answered `false` is decided by that pick where it finds a worker,
    /// without being made. Answer as the making would
    /// ([`KeySources::derive`](crate::document::KeySources::derive)): a request answered `false`
    /// and made with a key would have bypassed its pin.
    fn states_session_key(&self, spec: &AppliedSpec) -> bool {
        let _ = spec;
        true
    }

    /// Whether the request, once made, states a client key
    /// ([`RequestFacts::client_key`](super::view::RequestFacts::client_key)), which a hash ring
    /// places a request by where it states no session key; `true` by default, since it may.
    ///
    /// Asked before [`RequestMaker::make`] only for a plain single request at a place whose only
    /// scorer is a hash ring keyed by a key's text, after [`RequestMaker::states_session_key`]
    /// answered `false`; one that states neither is decided by one pick where it finds a worker,
    /// without being made. Answer as the making would
    /// ([`KeySources::derive_client`](crate::document::KeySources::derive_client)): a request
    /// answered `false` and made with a client key would have left the ring's worker.
    fn states_client_key(&self, spec: &AppliedSpec) -> bool {
        let _ = spec;
        true
    }

    /// The request text's length in characters, as the made request would state it
    /// ([`RequestFacts::prompt_chars`](super::view::RequestFacts::prompt_chars)); zero for token
    /// ids or no text, and by default. Asked only where the engine issues the lease of a plain
    /// request's pick, so [`RequestMaker::plain`] stays cheap and a text is passed over once.
    fn prompt_chars(&self) -> u32 {
        0
    }

    /// The request text's length in bytes
    /// ([`RequestFacts::prompt_bytes`](super::view::RequestFacts::prompt_bytes)): zero as
    /// [`RequestMaker::prompt_chars`] is, and asked with it. It costs no pass over the text.
    fn prompt_bytes(&self) -> u32 {
        0
    }

    /// The request's id, as the made request would state it ([`Request::id`]); empty where it
    /// states none. The default makes the request to read it. Asked only under a spec that keeps
    /// a sample (`explain.sample`), for a plain request one pick decided: a kept decision is found
    /// by this id, else by [`Self::explain_id`]; with neither it is not counted or kept.
    fn request_id<'w>(&'w self, spec: &'w AppliedSpec) -> &'w [u8] {
        self.make(spec).id
    }

    /// The id a kept decision of the request is found by where the request states no id: the
    /// host's own name for it. Empty by default, as from a controller, whose frame's id is the
    /// request's own. It is not the made request's id, which feeds the routing key and stays on
    /// the lease. Asked only under a spec that keeps a sample, for a request that states no id.
    fn explain_id(&self) -> &[u8] {
        &[]
    }

    /// Under what name a worker's object counts the requests of this request's session key
    /// ([`SessionCountedUnder`]). The default is the key's text, where the caller's own guard
    /// counts each request it sends; a host that serves no request counts the decisions it
    /// holds, and answers the session's number. Asked only under a spec with a stage that reads
    /// the count ([`Needs::session_in_flight`](crate::document::spec::Needs::session_in_flight)).
    fn session_counted_under(&self) -> SessionCountedUnder {
        SessionCountedUnder::KeyText
    }

    /// The host's load reports for this decision: its load monitor's snapshot, borrowed once,
    /// so every record of one decision reads one snapshot. With none, a decision reads the
    /// newest snapshot the engine's own task keeps
    /// ([`InProcess::run`](super::in_process::InProcess::run)). A host whose spec holds a stage
    /// that keeps load reports ([`Lifecycle::keeps_loads`](crate::stages::Lifecycle::keeps_loads))
    /// hands none: that task notifies such a stage of a report before the snapshot it keeps.
    /// Under no snapshot a record carries no report and a signal reads no value.
    #[cfg(feature = "in-process")]
    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        None
    }

    /// The prompt's entry in the host's token tree of sent prefixes
    /// ([`CacheIndexes::token_tree`]), as the host names it ([`TokenKey`]); `None` where the
    /// host names none, and by default. `page` is the tree's page in ids, which a cache
    /// partition's marker fills whole. Under a hash index it is the entry in the host's
    /// placement map ([`CacheIndexes::placement_map`]), asked at a page of one token, with the
    /// partition's two ids as the marker.
    ///
    /// Asked at most once a decision, only where the host lends such a tree or map. A pair asks
    /// for both sides at the page of the first side whose list holds a tree, prefills first; the
    /// other side walks its tree by that entry only where its page is the same.
    ///
    /// [`CacheIndexes::token_tree`]: crate::engine::CacheIndexes::token_tree
    /// [`CacheIndexes::placement_map`]: crate::engine::CacheIndexes::placement_map
    #[cfg(feature = "in-process")]
    fn token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        let _ = page;
        None
    }

    /// The prompt's entry in the host's string tree of sent prefixes
    /// ([`CacheIndexes::string_tree`]), as the host names it ([`TextKey`]). `None` from a host
    /// that holds the prompt's token ids (the request is decided by them) or no text of it, and
    /// by default. Asked at most once a decision, for a request hashed by its text, only where
    /// the host lends its place such a tree; a host that builds the key builds it here.
    ///
    /// [`CacheIndexes::string_tree`]: crate::engine::CacheIndexes::string_tree
    #[cfg(feature = "in-process")]
    fn text_key(&self) -> Option<TextKey<'_>> {
        None
    }

    /// Whether the caller sends the request to `target`. A decision that stores where its
    /// prompt went asks it of the pick's targets, best first, and stores the prompt for the
    /// first answered `true`, or for none. For a pair's decode decided again, answer for the
    /// target's decode alone. Asked inside the decision, after the pick and before the lease:
    /// an answer calls nothing on the engine. `true` by default, which stores the first target:
    /// a maker whose caller may send to a later target must answer, or the first is stored for a
    /// prompt that went to another.
    #[cfg(feature = "in-process")]
    fn sends_to(&self, target: &Target) -> bool {
        let _ = target;
        true
    }

    /// Whether the caller sends to the encoder at `position` of its encoders' list, one an
    /// encode request's decision placed an item on. A caller that cannot send to it sends the
    /// request to no target of that pick: after a `false` the prompt is stored for no target and
    /// no further encoder is asked. Asked where [`Self::sends_to`] is, before it; `true` by
    /// default.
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
        // A first attempt by both of a retry's marks, its number and the workers it names as
        // tried: a retry whose tried worker left its list names none and states its number.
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

    fn states_session_key(&self, _: &AppliedSpec) -> bool {
        !self.facts.session_key.is_none()
    }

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

/// What a plain request states ([`RequestMaker::plain`]): all that a pick which reads no
/// request fact still needs.
///
/// A request is plain where it is a first attempt that asks for nothing beyond a worker of its
/// list: no worker named as tried or just missed, no subset hint, no hard demand, no later
/// decode, no places of its list, no veto it lifts, and no veto in force from its host masking
/// a row. A lease issued for a plain request never made states no session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Plain {
    pub phase: Phase,
    /// The wires its host dials for it
    /// ([`Constraints::wire_modes`](super::view::Constraints::wire_modes)).
    pub wires: WireModes,
    /// The prompt's size in tokens, as the made request would state it; a lease issued for the
    /// request states it. The text's two lengths are asked apart, where that lease is issued.
    pub prompt_tokens: u32,
}

impl Plain {
    /// A plain request from every field whose omission would change an answer silently: a size
    /// left out would reach the stages as zero. A later field with a neutral default is set by
    /// assignment. It checks nothing.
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

/// A prompt's entry in its host's token tree of sent prefixes, named by the host
/// ([`RequestMaker::token_key`]).
///
/// The engine keeps two cache partitions apart exactly as well as these ids do. Under a hash
/// index it is the entry in the host's placement map ([`CacheIndexes::placement_map`]), whose
/// marker is two ids or none: an entry with another marker, or with a page unit
/// ([`TokenKey::page_tokens`]), names no worker there. Never a field of a request's facts: no
/// stage, trace or kept sample holds a client's tokens, and its `Debug` prints sizes alone.
///
/// [`CacheIndexes::placement_map`]: crate::engine::CacheIndexes::placement_map
#[cfg(feature = "in-process")]
#[non_exhaustive]
pub struct TokenKey<'a> {
    /// The ids the tree or placement map is matched and written by: the partition's marker,
    /// where there is one, then the prompt's token ids, or ids of the host's own making where it
    /// holds none ([`Self::page_tokens`]).
    pub tokens: Cow<'a, [u32]>,
    /// How many leading ids are the marker and no part of the prompt: a match's length has them
    /// taken off. Zero with no partition.
    pub marker: usize,
    /// How many tokens one page of the lent tree stands for, for a host whose ids are no token
    /// ids; zero says an id is a token.
    ///
    /// With a unit, a match and the entry's size count whole pages after the marker, each this
    /// many tokens: a marker ending inside a page takes that page off, a last page the ids do
    /// not fill counts as none, and a count past `u32::MAX` reads as `u32::MAX`. For a request
    /// hashed by its text the unit is one window's bytes over
    /// [`TEXT_BYTES_PER_TOKEN`](crate::engine::TEXT_BYTES_PER_TOKEN), and its match is stated in
    /// bytes ([`TreeMatch`](crate::engine::TreeMatch)).
    pub page_tokens: u32,
}

#[cfg(feature = "in-process")]
impl<'a> TokenKey<'a> {
    /// An entry's ids and its marker's length (zero with no partition), [`Self::page_tokens`] zero,
    /// taken as [`Plain::of`] takes its fields: a marker left out would move a match's length.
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

/// A prompt's entry in its host's string tree of sent prefixes, named by the host
/// ([`RequestMaker::text_key`]): the text's counterpart of [`TokenKey`], for a request that
/// holds no token ids. A partition's marker comes before the text, its length in characters,
/// the unit the tree matches by. Never a field of a request's facts; `Debug` prints no text.
#[cfg(feature = "in-process")]
#[non_exhaustive]
pub struct TextKey<'a> {
    /// The partition's marker, where there is one, then the prompt's text.
    pub text: Cow<'a, str>,
    /// How many leading characters are the marker and no part of the prompt: a match's length
    /// has them taken off. Zero with no partition.
    pub marker: usize,
}

#[cfg(feature = "in-process")]
impl<'a> TextKey<'a> {
    /// An entry's text and its marker's length in characters (zero with no partition), taken as
    /// [`TokenKey::of`] takes its fields.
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

/// What a guard holds of its decision, lent to its engine for one lifecycle event
/// ([`DecisionEngine::say`]) or a pair's decode call ([`Decides::decide_decode_under`]), and
/// read before the event changes the guard.
///
/// An engine that keeps no file of its leases notifies its stages from this alone. A side's
/// later event is notified under the lease that side was issued under, but for the two fields a
/// dispatch moves: its `target_index` and the worker it books. The decode side's lease differs
/// from the one here in its side, its session, and after a decode call its three sizes
/// ([`HeldDecode`]), and books the decode of the pick's first target where it was issued with
/// its prefill, of the target taken where it was chosen. A decode issued later is dated at its
/// issue; its later events bear this lease's first-decision instant
/// ([`Lifecycle::on_decision_issued`](crate::stages::Lifecycle::on_decision_issued)).
///
/// Only this crate builds it, in a guard and for a lease a store holds.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct HeldDecision<'a> {
    /// The pick the guard holds: the first decision's, or a decode call's once one picked.
    pub decision: &'a Decision,
    /// The lease as its decision issued it: a single's, or a pair's prefill side.
    pub lease: &'a Lease,
    /// The position in the pick of the target taken; an end and a release carry none of their
    /// own. After a decode call that picked, the position in that call's pick, for the
    /// prefill's later events too: the guard keeps one index for both sides.
    pub index: u8,
    /// The target its host took: the pick's first, or the one the host moved to. A pair's
    /// decode is in it.
    pub target: &'a Target,
    /// A pair's decode side, read only under a pair's lease ([`Lease::side`] is
    /// [`Side::Prefill`]). Under a single's lease its values (no session, the lease's own size,
    /// never chosen) are read by nobody.
    pub decode: HeldDecode,
}

/// What a guard holds of a pair's decode side ([`HeldDecision::decode`]): what that side's lease
/// does not share with the prefill side's, and the side's state when the event finds it.
///
/// Only this crate builds it, in a guard and for a lease a store holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct HeldDecode {
    /// The pair's session under the decode phase ([`DecideOutcome::decode_session`]), which the
    /// prefill side's lease does not give.
    pub session: Session,
    /// The prompt size the side's events state ([`Lease::tokens`]): the first decision's where
    /// the side was issued with its prefill or goes out with no call, and a decode call's own
    /// once one picked the side.
    pub tokens: u32,
    /// The text's characters the side's events state ([`Lease::chars`]), by the rule of
    /// [`Self::tokens`].
    pub chars: u32,
    /// The text's bytes ([`Lease::bytes`]), by the same rule.
    pub bytes: u32,
    /// The side was chosen until this event: its request stated the later decode, no decode
    /// call picked it, and nothing was issued for it. The side's dispatch reported under this is
    /// also its issue, dated at the event's instant.
    pub chosen: bool,
}

/// What the one entry answers its host ([`Decides::decide_under`]). It is matched where it is
/// returned and never kept, so the two forms may differ in size.
///
/// Closed: a `match` that covers both forms needs no arm for the rest, and a third form would be
/// a breaking change that a host's catch-all arm, `else` or `if let` would take as the rest.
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
    /// A pick the engine is owed nothing of ([`AlonePick`]): the host sends to the worker at the
    /// place and reports nothing more.
    Alone(AlonePick),
    /// A decision as a guard holds it
    /// ([`DecisionGuard::holding`](crate::tracking::DecisionGuard::holding)), and whether the
    /// made request stated the later decode
    /// ([`Constraints::decode_later`](super::view::Constraints::decode_later)).
    Whole(DecideOutcome, bool),
}

impl Decided {
    /// The whole decision, for a host that handed no single list of its own. No place answers
    /// such a host ([`AlonePick`]), so `None` there is its engine's fault.
    #[must_use]
    pub fn whole(self) -> Option<(DecideOutcome, bool)> {
        match self {
            Self::Whole(decided, later) => Some((decided, later)),
            Self::Alone(_) => None,
        }
    }
}

/// A plain single request's pick, where the spec decides the request's place by one pick and
/// no stage of the spec listens to lease events
/// ([`Lifecycle::hears`](crate::stages::Lifecycle::hears)): the profile's picker's, or its
/// sessions rule's assignment's for a request that states no key of the rule
/// ([`RequestMaker::states_session_key`]).
///
/// The worker is the one at `place` of the host's single list (`WorkerLists::Single`), read
/// eligible by the pick at this call. No request was made, no lease issued, no id taken and
/// nothing dated: the host sends and owes the engine no event. Under a spec that keeps a sample
/// the answer is the same; the engine keeps every Nth such pick as a one-target decision
/// ([`Self::decision`]) under the maker's id ([`RequestMaker::request_id`]), dated for that record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct AlonePick {
    /// The worker's position in the list.
    pub place: u32,
    /// The profile's position in the spec: with `generation`, what a host counts the decision
    /// under.
    pub profile: u16,
    pub generation: u64,
}

impl AlonePick {
    /// The pick as a decision that names its one worker by `id` and `dp_rank`: what a lease is
    /// issued for where a stage listens to lease events, and what a host's trace shows. The
    /// trace counts no survivor (no pass over the pool ran), and no seed was drawn for it.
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

/// An engine its host reports each lease's events to, and reads the spec in force from.
/// Deciding is [`Decides`].
pub trait DecisionEngine {
    /// The host's event of a lease at `now`: a side's dispatch, a side's end, or a release.
    /// `held` is the guard's view at the event, which names its side. Whoever applies it
    /// notifies the stages of the engine that issued the lease, once. A chosen decode
    /// ([`HeldDecode::chosen`]) goes out with no decode call: its dispatch notifies the side's
    /// issue first.
    fn say(&self, gateway: GatewayId, held: &HeldDecision<'_>, said: Said, now: Instant);

    /// One pass of the engine's clock at `now`, about once a second: what lives past its end
    /// is ended.
    fn sweep(&self, now: Instant);

    /// Reads the spec in force, of the generation a decision made now would run under: where a
    /// host names a profile, and reads a binding's key sources and the spec's own rules.
    fn with_spec<R>(&self, read: impl FnOnce(&AppliedSpec) -> R) -> R;

    /// The block hashes of a prompt for `model` as the generation in force reads them: its
    /// token blocks, its text blocks, or both, under `seeds`.
    fn prompt_hashes(
        &self,
        model: &str,
        tokens: Option<&[u32]>,
        text: Option<&str>,
        seeds: HashSeeds,
    ) -> PromptHashes;

    /// How many decisions panicked, a shadow's beside a live decision that went through among
    /// them.
    fn faults(&self) -> u64;
}

/// An engine that decides the requests a maker `M` makes. Its implementations say which makers
/// it decides for: one that needs more of a maker than [`RequestMaker`] names puts that in its
/// implementation's bound.
pub trait Decides<M: RequestMaker>: DecisionEngine {
    /// One decision for `gateway`'s request at `now`, on the calling thread: the binding, its
    /// rules, the plan and the profile, for the request `maker` makes under the spec in force.
    ///
    /// The answer is whole ([`Decided::Whole`]) or a place alone ([`Decided::Alone`]). A whole
    /// pick comes with its lease where a stage listens to lease events, issued before the
    /// answer returns: the stages that hear the issue have heard of the request, and its
    /// booking is on the first target. A place answers only a maker that hands a single list
    /// and says its request is plain ([`RequestMaker::plain`]).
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

    /// A pair's decode decided again after its prefill's dispatch, among the decodes of the
    /// held prefill as they are at `now`. `held` is the view of the guard that holds the first
    /// decision: the pair's lease as issued, and the target taken, which names the prefill. The
    /// guard asks only while its prefill is dispatched and not ended and its decode is chosen.
    /// A pick issues the decode side under the lease's id.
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

/// A request and its constraints as the host holds them: read in process, or carried over a
/// link to the controller.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Request<'a> {
    /// The request's id as the host states it; its lease keeps the id's fingerprint.
    pub id: &'a [u8],
    /// The request as the engine reads it. The deciding view supplies the clock value, the
    /// affinity, named rows, lease counts and the key's count under a rule with an in-flight
    /// cap. A budget of 0 leaves a decision in process unbounded; over a link it says the
    /// request's time is spent.
    pub facts: RequestFacts<'a>,
    /// What the host alone knows.
    pub constraints: Constraints<'a>,
}

impl<'a> Request<'a> {
    /// A request's id and facts, under default constraints a host that knows more assigns. It
    /// takes the facts because the engine finds the binding by their model. It checks nothing.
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
    pub decision: Decision,
    /// The lease issued for a pick, with the target index it books; for a pair, the prefill
    /// side. `None` for a decision that picks no worker, and for a pick that takes no lease: a
    /// single request's, or a pair's first, of which the engine is owed no event.
    pub lease: Option<Leased>,
    /// A pair's session under the decode phase: the decode side's lease carries it, and it
    /// cannot be told from the prefill side's. A guard lends it back with each event
    /// ([`HeldDecision`]). [`Session::NONE`] for a single, for a pair with no key or no lease,
    /// and from an engine whose file of leases holds the decode side whole.
    pub decode_session: Session,
}

impl DecideOutcome {
    /// Whether the lease is a pair's prefill side; the decode side's lease shares its id and
    /// dispatch span.
    #[must_use]
    pub fn pair(&self) -> bool {
        self.lease
            .is_some_and(|leased| leased.lease.side == Side::Prefill)
    }

    /// A copy, part by part, for a caller that keeps the outcome elsewhere than where its call
    /// put it, so the value is written once. It carries the same lease: make one guard of an
    /// outcome at most (no type holds a caller to it), as a second would report events twice.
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
    pub lease: Lease,
    /// When its dispatch span ends on the host's clock. The store ends leases whose dispatch
    /// span has passed and whose dispatch is still owed.
    pub due: Instant,
}

/// Why the engine has no decision for a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecisionRefused {
    /// The request is a decode or encode side sent on its own: a pair is asked at its prefill,
    /// and that one request decides both sides.
    PairSide,
    /// The store filed no lease for the pick, at the second try too: its term mints no id, or
    /// another writer raised it during both tries.
    Unleased,
    /// The decision panicked. It cost this request alone: the next one decides on new buffers.
    Faulted,
    /// The store takes no decode side under the lease a decode call named, for the reason it
    /// carries.
    Decode(DecodeRefused),
}

/// Why a call could not issue the decode side of a pair's lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeRefused {
    /// No lease of the gateway under that id.
    NoLease,
    /// The lease was filed without a chosen decode side. The engine's own call on a handle held
    /// over a link is refused by this name too, beyond the cases a file of leases refuses.
    NotChosen,
    /// The prefill side is waiting for dispatch or has ended.
    PrefillNotHeld,
    /// The chosen side was already issued or dispatched (even if it has ended), its host gave
    /// it up, or it took as many calls as one lease takes.
    DecodeStands,
}
