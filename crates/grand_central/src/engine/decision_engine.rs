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

/// Makes a host's request under the spec its decision runs under, so what the host reads of the
/// spec is of the deciding generation.
pub trait RequestMaker {
    /// The model of the request returned by [`RequestMaker::make`].
    fn model(&self) -> &str;

    /// The request, made under the spec its decision runs under.
    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w>;

    /// The ring lent to the binding's shadow profile `shadow` (its position in the spec) and the
    /// request's positions on it, for that profile alone; `None` by default.
    fn shadow_ring<'w>(
        &'w self,
        spec: &'w AppliedSpec,
        shadow: u16,
    ) -> Option<(&'w dyn LentRing, &'w [u64])> {
        let _ = (spec, shadow);
        None
    }

    /// The ring lent to the binding's canary profile `canary` (its position in the spec) and the
    /// request's positions on it, for that profile alone; `None` by default.
    fn canary_ring<'w>(
        &'w self,
        spec: &'w AppliedSpec,
        canary: u16,
    ) -> Option<(&'w dyn LentRing, &'w [u64])> {
        let _ = (spec, canary);
        None
    }

    /// A `Some` is decided without `make`, so answer `None` for a retry, a tried, excluded or
    /// stalled worker, a subset hint, a demand, a lifted veto, a later decode or places.
    fn plain(&self) -> Option<Plain> {
        None
    }

    /// One answered `false` and made with a key would bypass its pin, so answer as
    /// [`KeySources::derive`](crate::document::KeySources::derive) would.
    fn states_session_key(&self, spec: &AppliedSpec) -> bool {
        let _ = spec;
        true
    }

    /// One answered `false` and made with a client key would leave the ring's worker, so answer as
    /// [`KeySources::derive_client`](crate::document::KeySources::derive_client) would.
    fn states_client_key(&self, spec: &AppliedSpec) -> bool {
        let _ = spec;
        true
    }

    /// The request text's length in characters, as the made request would state it; zero for token
    /// ids, for no text and by default.
    fn prompt_chars(&self) -> u32 {
        0
    }

    /// The request text's length in bytes, as the made request would state it; zero where
    /// [`RequestMaker::prompt_chars`] is zero.
    fn prompt_bytes(&self) -> u32 {
        0
    }

    /// The request's id, as the made request would state it ([`Request::id`]); empty where it
    /// states none.
    fn request_id<'w>(&'w self, spec: &'w AppliedSpec) -> &'w [u8] {
        self.make(spec).id
    }

    /// The host's own name for the request, by which its kept decision is found when the request
    /// states no id.
    fn explain_id(&self) -> &[u8] {
        &[]
    }

    /// How a worker counts the requests of this request's session key ([`SessionCountedUnder`]);
    /// by the key's own text by default.
    fn session_counted_under(&self) -> SessionCountedUnder {
        SessionCountedUnder::KeyText
    }

    /// A host whose spec holds a stage that keeps load reports hands none: `InProcess::run`
    /// notifies such a stage of a report before keeping it.
    #[cfg(feature = "in-process")]
    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        None
    }

    /// The host's name ([`TokenKey`]) for the prompt's entry in its token tree of sent prefixes
    /// (under a hash index, its placement map), or `None` (the default).
    #[cfg(feature = "in-process")]
    fn token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        let _ = page;
        None
    }

    /// The host's name ([`TokenKey`]) for the prompt's prefill-side token tree entry and prefill
    /// predictor hashes when it differs from [`Self::token_key`], or `None` (the default).
    #[cfg(feature = "in-process")]
    fn prefill_token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        let _ = page;
        None
    }

    /// The token-block event seed ([`HashSeeds::event`]) used to hash [`Self::prefill_token_key`]
    /// for the prefill predictor; [`HashSeeds::PLAIN`]'s event seed by default.
    #[cfg(feature = "in-process")]
    fn event_seed(&self) -> u64 {
        HashSeeds::PLAIN.event
    }

    /// The host's name ([`TextKey`]) for the prompt's entry in its string tree of sent prefixes, or
    /// `None` (the default).
    #[cfg(feature = "in-process")]
    fn text_key(&self) -> Option<TextKey<'_>> {
        None
    }

    /// The default `true` stores the prompt for the first target, so a maker whose caller may send
    /// to a later target must answer.
    #[cfg(feature = "in-process")]
    fn sends_to(&self, target: &Target) -> bool {
        let _ = target;
        true
    }

    /// After a `false` the prompt is stored for no target and no further encoder is asked.
    #[cfg(feature = "in-process")]
    fn sends_to_encoder(&self, position: u32) -> bool {
        let _ = position;
        true
    }

    /// Precomputed identity for [`Constraints::stalled`] built for the active list snapshot.
    #[cfg(feature = "in-process")]
    fn stalled_mask(&self) -> Option<&super::records::StalledMask> {
        None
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

/// What a plain request states ([`RequestMaker::plain`]): all that a pick which reads no request
/// fact still needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Plain {
    pub phase: Phase,
    pub wires: WireModes,
    pub prompt_tokens: u32,
}

impl Plain {
    /// A plain request from every field whose omission would change an answer silently: a size left
    /// out would reach the stages as zero.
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
#[cfg(feature = "in-process")]
#[non_exhaustive]
pub struct TokenKey<'a> {
    pub tokens: Cow<'a, [u32]>,
    /// Leading ids that are the partition marker, taken off a match; zero with no partition.
    pub marker: usize,
    /// How many tokens one page of the lent tree stands for; zero says an id is a token.
    pub page_tokens: u32,
}

#[cfg(feature = "in-process")]
impl<'a> TokenKey<'a> {
    /// A key from an entry's ids and its marker's length (zero with no partition), with
    /// `page_tokens` zero.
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
/// ([`RequestMaker::text_key`]), for a request that holds no token ids.
#[cfg(feature = "in-process")]
#[non_exhaustive]
pub struct TextKey<'a> {
    pub text: Cow<'a, str>,
    /// Leading chars (not bytes) that are the partition marker, taken off a match; zero with none.
    pub marker: usize,
}

#[cfg(feature = "in-process")]
impl<'a> TextKey<'a> {
    /// A key from an entry's text and its marker's length in characters (zero with no partition).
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

/// What a guard holds of its decision, lent to its engine for one lease event
/// ([`DecisionEngine::say`]) or a pair's decode call ([`Decides::decide_decode_under`]).
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct HeldDecision<'a> {
    pub decision: &'a Decision,
    pub lease: &'a Lease,
    pub index: u8,
    pub target: &'a Target,
    /// A pair's decode side, read only where [`Lease::side`] is [`Side::Prefill`]; under a single's
    /// lease its values (no session, the lease's own size, never chosen) are read by nobody.
    pub decode: HeldDecode,
}

/// What a guard holds of a pair's decode side ([`HeldDecision::decode`]): what that side's lease
/// does not share with the prefill side's, and the side's state when the event finds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct HeldDecode {
    pub session: Session,
    pub tokens: u32,
    pub chars: u32,
    pub bytes: u32,
    pub chosen: bool,
}

/// Closed: a `match` that covers both forms needs no arm for the rest.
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
    Alone(AlonePick),
    Whole(DecideOutcome, bool),
}

impl Decided {
    /// The whole decision, or `None` for an [`AlonePick`].
    #[must_use]
    pub fn whole(self) -> Option<(DecideOutcome, bool)> {
        match self {
            Self::Whole(decided, later) => Some((decided, later)),
            Self::Alone(_) => None,
        }
    }
}

/// A plain single request's pick, made where the spec places it by one pick and no stage listens
/// to lease events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct AlonePick {
    pub place: u32,
    pub profile: u16,
    pub generation: u64,
}

impl AlonePick {
    /// The pick as a decision that names its one worker by `id` and `dp_rank`: what a lease is
    /// issued for where a stage listens to lease events, and what a host's trace shows.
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
pub trait DecisionEngine {
    /// The host's event of a lease at `now`: a side's dispatch, a side's end, or a release.
    fn say(&self, gateway: GatewayId, held: &HeldDecision<'_>, said: Said, now: Instant);

    /// One pass of the engine's clock at `now`, about once a second: what lives past its end is
    /// ended.
    fn sweep(&self, now: Instant);

    /// Reads the spec in force, of the generation a decision made now would run under: where a host
    /// names a profile, and reads a binding's key sources and the spec's own rules.
    fn with_spec<R>(&self, read: impl FnOnce(&AppliedSpec) -> R) -> R;

    /// The block hashes of a prompt for `model` as the generation in force reads them: its token
    /// blocks, its text blocks, or both, under `seeds`.
    fn prompt_hashes(
        &self,
        model: &str,
        tokens: Option<&[u32]>,
        text: Option<&str>,
        seeds: HashSeeds,
    ) -> PromptHashes;

    /// How many decisions panicked, counting a shadow decision that panicked beside a live one.
    fn faults(&self) -> u64;
}

/// An engine that decides the requests a maker `M` makes.
pub trait Decides<M: RequestMaker>: DecisionEngine {
    /// One decision for `gateway`'s request at `now`, on the calling thread, under the spec in
    /// force: [`Decided::Whole`] or [`Decided::Alone`].
    fn decide_under(
        &self,
        gateway: GatewayId,
        maker: &M,
        now: Instant,
    ) -> Result<Decided, DecisionRefused>;

    /// A pair's decode decided again among the held prefill's decodes as they are at `now`.
    fn decide_decode_under(
        &self,
        gateway: GatewayId,
        maker: &M,
        held: &HeldDecision<'_>,
        now: Instant,
    ) -> Result<DecideOutcome, DecisionRefused>;
}

/// A request and its constraints as the host holds them: read in process, or carried over a link to
/// the controller.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Request<'a> {
    pub id: &'a [u8],
    /// A budget of 0 is no bound in process, no time left on a link.
    pub facts: RequestFacts<'a>,
    pub constraints: Constraints<'a>,
}

impl<'a> Request<'a> {
    /// A request of `id` and `facts` under default constraints, which a host that knows more
    /// replaces.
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
    pub lease: Option<Leased>,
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

    /// The copy carries the same lease: make one guard of an outcome at most, as a second would
    /// report events twice.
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
    pub due: Instant,
}

/// Why the engine has no decision for a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecisionRefused {
    PairSide,
    Faulted,
    Decode(DecodeRefused),
}

/// Why a call could not issue the decode side of a pair's lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeRefused {
    NoLease,
    NotChosen,
    PrefillNotHeld,
    DecodeStands,
}
