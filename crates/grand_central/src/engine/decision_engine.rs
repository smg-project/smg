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

pub trait RequestMaker {
    fn model(&self) -> &str;

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w>;

    fn shadow_ring<'w>(
        &'w self,
        spec: &'w AppliedSpec,
        shadow: u16,
    ) -> Option<(&'w dyn LentRing, &'w [u64])> {
        let _ = (spec, shadow);
        None
    }

    /// Not plain, so answer `None`: a retry, by its number or a worker it names as tried, and a
    /// request held to places of its list.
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

    fn prompt_chars(&self) -> u32 {
        0
    }

    fn prompt_bytes(&self) -> u32 {
        0
    }

    fn request_id<'w>(&'w self, spec: &'w AppliedSpec) -> &'w [u8] {
        self.make(spec).id
    }

    fn explain_id(&self) -> &[u8] {
        &[]
    }

    fn session_counted_under(&self) -> SessionCountedUnder {
        SessionCountedUnder::KeyText
    }

    /// A host whose spec holds a stage that keeps load reports hands none: that task notifies such
    /// a stage of a report before keeping it.
    #[cfg(feature = "in-process")]
    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        None
    }

    #[cfg(feature = "in-process")]
    fn token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        let _ = page;
        None
    }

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Plain {
    pub phase: Phase,
    pub wires: WireModes,
    pub prompt_tokens: u32,
}

impl Plain {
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

#[cfg(feature = "in-process")]
#[non_exhaustive]
pub struct TokenKey<'a> {
    pub tokens: Cow<'a, [u32]>,
    pub marker: usize,
    /// How many tokens one page of the lent tree stands for; zero says an id is a token.
    pub page_tokens: u32,
}

#[cfg(feature = "in-process")]
impl<'a> TokenKey<'a> {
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

#[cfg(feature = "in-process")]
#[non_exhaustive]
pub struct TextKey<'a> {
    pub text: Cow<'a, str>,
    pub marker: usize,
}

#[cfg(feature = "in-process")]
impl<'a> TextKey<'a> {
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
    #[must_use]
    pub fn whole(self) -> Option<(DecideOutcome, bool)> {
        match self {
            Self::Whole(decided, later) => Some((decided, later)),
            Self::Alone(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct AlonePick {
    pub place: u32,
    pub profile: u16,
    pub generation: u64,
}

impl AlonePick {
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

pub trait DecisionEngine {
    fn say(&self, gateway: GatewayId, held: &HeldDecision<'_>, said: Said, now: Instant);

    fn sweep(&self, now: Instant);

    fn with_spec<R>(&self, read: impl FnOnce(&AppliedSpec) -> R) -> R;

    fn prompt_hashes(
        &self,
        model: &str,
        tokens: Option<&[u32]>,
        text: Option<&str>,
        seeds: HashSeeds,
    ) -> PromptHashes;

    fn faults(&self) -> u64;
}

pub trait Decides<M: RequestMaker>: DecisionEngine {
    fn decide_under(
        &self,
        gateway: GatewayId,
        maker: &M,
        now: Instant,
    ) -> Result<Decided, DecisionRefused>;

    fn decide_decode_under(
        &self,
        gateway: GatewayId,
        maker: &M,
        held: &HeldDecision<'_>,
        now: Instant,
    ) -> Result<DecideOutcome, DecisionRefused>;
}

#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Request<'a> {
    pub id: &'a [u8],
    /// A budget of 0 is no bound in process, no time left on a link.
    pub facts: RequestFacts<'a>,
    pub constraints: Constraints<'a>,
}

impl<'a> Request<'a> {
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

#[derive(Debug)]
#[non_exhaustive]
pub struct DecideOutcome {
    pub decision: Decision,
    pub lease: Option<Leased>,
    pub decode_session: Session,
}

impl DecideOutcome {
    #[must_use]
    pub fn pair(&self) -> bool {
        self.lease
            .is_some_and(|leased| leased.lease.side == Side::Prefill)
    }

    /// It carries the same lease: make one guard of an outcome at most, as a second would report
    /// events twice.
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

#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Leased {
    pub lease: Lease,
    pub due: Instant,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecisionRefused {
    PairSide,
    Faulted,
    Decode(DecodeRefused),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeRefused {
    NoLease,
    NotChosen,
    PrefillNotHeld,
    DecodeStands,
}
