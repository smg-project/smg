pub(crate) mod issued;

use std::{
    cell::Cell,
    fmt,
    sync::{Arc, OnceLock},
};

use smg_worker::identity::basic::Worker;

use self::issued::IssuedSession;
use super::{
    place::target::numbered_under, refusal::RefusalBlock, short_eq, InProcess, WorkerLists,
};
use crate::{
    document::spec::{
        routing_key::{issued_under, KeptName, SourceRead},
        AppliedSpec,
    },
    engine::{
        decision::{LiftedVeto, LimitAmount},
        decision_engine::{Plain, TextKey, TokenKey},
        demands::Demands,
        framework::{EncodeItems, MatchedTaker, SingleTakers},
        prompt_hashes::{prompt_bytes_of, prompt_tokens_of, HashSeeds},
        view::{
            tokens_or_text, Header, Identity, MediaCounts, Phase, RequestFacts, WireModes, WorkerId,
        },
    },
    fresh_seed,
    policies::consistent_hashing::LentRing,
    Draw,
};

/// Combined-phase admissibility rule for local overflow targets (`Sync` so `Request` stays shareable).
pub type LocalWorkerRule<'a> = &'a (dyn Fn(&dyn Worker) -> bool + Sync);

/// Caller opt-in and combined-phase context for single-worker `pd-pair` local overflow.
#[derive(Clone, Copy, Default)]
#[non_exhaustive]
pub struct LocalOverflow<'a> {
    /// Combined-phase admissibility filter for local overflow targets.
    pub admits: Option<LocalWorkerRule<'a>>,
    /// Explicit prompt token budget for `P→D` overflow (e.g. batch total).
    pub prompt_tokens: Option<u32>,
}

/// A request's headers as the engine reads them: only the spec's routing, client, target, priority
/// and view headers, plus host-named headers for decision lookup and profile selection.
pub trait HeaderRead {
    /// Return the value if present. The caller supplies a lowercase name.
    fn header(&self, name: &str) -> Option<&[u8]>;

    /// The value of the header `name`, parsed once at spec application; the default asks
    /// [`Self::header`] with its lowercase text.
    fn header_by(&self, name: &http::HeaderName) -> Option<&[u8]> {
        self.header(name.as_str())
    }
}

impl HeaderRead for () {
    fn header(&self, _: &str) -> Option<&[u8]> {
        None
    }

    fn header_by(&self, _: &http::HeaderName) -> Option<&[u8]> {
        None
    }
}

/// Use lowercase names. The first duplicate wins.
impl<const N: usize> HeaderRead for [(&str, &str); N] {
    fn header(&self, name: &str) -> Option<&[u8]> {
        let (_, value) = self
            .iter()
            .find(|(held, _)| short_eq::outlined(held, name))?;
        Some(value.as_bytes())
    }
}

impl HeaderRead for http::HeaderMap {
    fn header(&self, name: &str) -> Option<&[u8]> {
        self.get(name).map(http::HeaderValue::as_bytes)
    }

    fn header_by(&self, name: &http::HeaderName) -> Option<&[u8]> {
        self.get(name).map(http::HeaderValue::as_bytes)
    }
}

/// Unlike a view, a key source can name an issued id. Resolve that synthetic
/// name only through [`PlaceRequest::issued_session`], never as a request header.
#[derive(Clone, Copy)]
pub(super) struct ByKeptName<'a>(&'a dyn HeaderRead, Option<&'a IssuedSession<'a>>);

impl<'a> ByKeptName<'a> {
    pub(super) const fn of(request: &PlaceRequest<'a>) -> Self {
        Self(request.headers, request.issued_session)
    }
}

/// The copies that a `shadow` asks for one request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Copied {
    /// The binding, by its place in the document.
    pub binding: u32,
    /// Whether the `shadow` names its workers by `labels`: one copy, and else one for each set of
    /// workers with the label `smg.ai/shadow`.
    pub by_labels: bool,
    /// Where it is some, a request gets a copy only if one of so many live workers serves it.
    pub live_workers: Option<u32>,
}

impl InProcess {
    /// What the `shadow` of `request`'s binding asks for it. Ask at the first send, with the
    /// request as it was placed: one over a pair's lists and a retry get none. A request with no
    /// routing key is drawn anew at each call.
    #[must_use]
    pub fn copied_under(&self, request: &PlaceRequest<'_>) -> Option<Copied> {
        if !matches!(request.lists, WorkerLists::Single(_)) || request.is_retry() {
            return None;
        }
        let spec = &self.in_force().spec;
        let (at, shadow) = spec.copied_under(request.model)?;
        let asked = Copied {
            binding: at,
            by_labels: !shadow.labels.is_empty(),
            live_workers: shadow.live_workers,
        };
        let percent = shadow.percent.unwrap_or(100);
        if percent < 100 {
            let sources = spec.key_sources_at(at);
            let read = ByKeptName::of(request);
            let key = sources.and_then(|sources| sources.session_found(&read, request.request_id));
            let key = key.map_or(0, |(found, _)| found.key.hash);
            let opened = if key == 0 { fresh_seed() } else { key };
            let drawn = Draw::for_stage(opened, "shadow").next_u64() % 100;
            return (drawn < u64::from(percent)).then_some(asked);
        }
        Some(asked)
    }

    /// Whether a target entry holds `request` to one worker by its number. That counts the live
    /// workers, so a set of shadow workers has no place for its copy.
    #[must_use]
    pub fn names_a_worker(&self, request: &PlaceRequest<'_>) -> bool {
        let spec = &self.in_force().spec;
        let at = spec
            .engine()
            .binding_position(request.model, request.phase());
        // A binding with a `shadow` has no canary to ask.
        spec.names_target() && at.is_some_and(|at| numbered_under(spec, at, request, |_| false))
    }
}

impl<'a> SourceRead<'a> for ByKeptName<'a> {
    fn by_name(&self, name: &str) -> Option<&'a [u8]> {
        match issued_under(name) {
            Some(under) => self.1?.asked(under),
            None => self.0.header(name),
        }
    }

    fn by_parsed(&self, name: &http::HeaderName) -> Option<&'a [u8]> {
        self.0.header_by(name)
    }
}

pub(super) struct ShownRead<'r, 'a>(
    pub(super) &'r AppliedSpec,
    pub(super) Option<&'r ShownHeaders<'a>>,
    pub(super) ByKeptName<'a>,
);

impl<'a> ShownRead<'_, 'a> {
    #[inline]
    fn shown(&self, name: &str) -> Option<Option<&'a [u8]>> {
        let shown = self.1?;
        let at = u8::try_from(self.0.view_headers().position(|n| short_eq::eq(n, name))?).ok()?;
        let found = shown.as_slice().iter().find(|h| h.name == at);
        Some(found.map(|h| h.value.as_bytes()).or_else(|| {
            ((shown.1[(at >> 6) as usize] & (1 << (at & 63))) != 0).then_some(&[0xFF][..])
        }))
    }
}

impl<'a> SourceRead<'a> for ShownRead<'_, 'a> {
    #[inline]
    fn by_name(&self, name: &str) -> Option<&'a [u8]> {
        self.shown(name).unwrap_or_else(|| self.2.by_name(name))
    }

    #[inline]
    fn by_parsed(&self, name: &http::HeaderName) -> Option<&'a [u8]> {
        self.shown(name.as_str())
            .unwrap_or_else(|| self.2.by_parsed(name))
    }
}

impl<'a> SourceRead<'a> for &'a dyn HeaderRead {
    fn by_name(&self, name: &str) -> Option<&'a [u8]> {
        self.header(name)
    }

    fn by_parsed(&self, name: &http::HeaderName) -> Option<&'a [u8]> {
        self.header_by(name)
    }
}

#[inline(always)]
pub(super) fn shown<'a>(
    spec: &AppliedSpec,
    read: &'a dyn HeaderRead,
    own: Option<(u8, &'a str)>,
) -> ShownHeaders<'a> {
    let mut bad = [0u64; 4];
    let stated = |((name, kept), at): ((&str, &KeptName), u8)| {
        let value = match own {
            Some((from, text)) if from == at => text,
            _ => std::str::from_utf8(kept.read(name, &read)?)
                .ok()
                .or_else(|| {
                    bad[usize::from(at >> 6)] |= 1 << (at & 63);
                    None
                })?,
        };
        Some(Header { name: at, value })
    };
    let listed = spec.view_headers_kept().zip(0..=u8::MAX);
    ShownHeaders(listed.filter_map(stated).collect(), bad)
}

const HEADERS_KEPT_INLINE: usize = 4;

#[derive(Debug)]
pub(super) struct ShownHeaders<'a>(ShownList<'a>, [u64; 4]);

#[derive(Debug)]
enum ShownList<'a> {
    Inline {
        len: usize,
        headers: [Header<'a>; HEADERS_KEPT_INLINE],
    },
    Spilled(Vec<Header<'a>>),
}

impl<'a> ShownHeaders<'a> {
    pub(super) fn as_slice(&self) -> &[Header<'a>] {
        match &self.0 {
            ShownList::Inline { len, headers } => &headers[..*len],
            ShownList::Spilled(headers) => headers,
        }
    }
}

impl<'a> FromIterator<Header<'a>> for ShownList<'a> {
    #[inline(always)]
    fn from_iter<I: IntoIterator<Item = Header<'a>>>(found: I) -> Self {
        let mut found = found.into_iter();
        let mut headers = [Header::default(); HEADERS_KEPT_INLINE];
        for (len, slot) in headers.iter_mut().enumerate() {
            match found.next() {
                Some(header) => *slot = header,
                None => return Self::Inline { len, headers },
            }
        }
        let Some(past_inline) = found.next() else {
            let len = HEADERS_KEPT_INLINE;
            return Self::Inline { len, headers };
        };
        let mut spilled = Vec::with_capacity(2 * HEADERS_KEPT_INLINE);
        spilled.extend_from_slice(&headers);
        spilled.push(past_inline);
        spilled.extend(found);
        Self::Spilled(spilled)
    }
}

/// The caller's lookup keys for a borrowed tree or placement map.
pub trait PromptEntry {
    /// The lookup key of the prompt's token ids in pages of `page` tokens; `None` without token
    /// ids.
    fn token_key(&self, page: usize) -> Option<TokenKey<'_>>;

    /// The lookup key of the prompt's token ids for the prefill side when it differs from
    /// [`Self::token_key`]; `None` by default.
    fn prefill_token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        let _ = page;
        None
    }

    /// The lookup key of the prompt's text in a borrowed string tree; `None` by default.
    fn text_key(&self) -> Option<TextKey<'_>> {
        None
    }
}

/// A request's prompt for the engine; build it between awaits, as it is neither `Send` nor `Sync`.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct Prompt<'a> {
    pub tokens: Option<&'a [u32]>,
    pub text: Option<&'a str>,
    /// The caller must distinguish cache partitions. Use [`HashSeeds::PLAIN`] without one.
    pub seeds: HashSeeds,
    pub entry: Option<&'a dyn PromptEntry>,
}

impl Prompt<'_> {
    /// A prompt with no field set: code outside the crate starts here and assigns the fields it
    /// has.
    pub const NONE: Self = Self {
        tokens: None,
        text: None,
        seeds: HashSeeds::PLAIN,
        entry: None,
    };
}

impl fmt::Debug for Prompt<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Prompt")
            .field("tokens", &self.tokens.map(<[u32]>::len))
            .field("text", &self.text.map(str::len))
            .field("seeds", &self.seeds)
            .field("entry", &self.entry.is_some())
            .finish()
    }
}

/// At first placement the rule must be read-only; never call the engine inside a decision or retry
/// pick, and a rule panic there reaches the caller.
pub type WorkerRule<'a> = &'a dyn Fn(&dyn Worker) -> bool;

#[derive(Clone, Default)]
pub(crate) struct BandCell(Cell<(u32, i32)>);

impl BandCell {
    #[inline(always)]
    pub(crate) fn get(&self) -> Option<i32> {
        let (set, band) = self.0.get();
        (set != 0).then_some(band)
    }

    #[inline(always)]
    pub(crate) fn set(&self, band: Option<i32>) {
        self.0.set(band.map_or((0, 0), |band| (1, band)));
    }
}

/// Lend empty refusal cells per call; calls never clear them. `PlacementSide::decode_again` holds
/// the pair lock during callbacks, so sending or dropping either side from one deadlocks.
#[non_exhaustive]
#[repr(align(16))]
pub struct PlaceRequest<'a> {
    pub model: &'a str,
    pub lists: WorkerLists<'a>,
    pub prompt: Prompt<'a>,
    pub headers: &'a dyn HeaderRead,
    pub request_id: Option<&'a str>,
    pub explain_id: Option<&'a str>,
    pub explain_id_header: Option<&'a str>,
    pub issued_session: Option<&'a IssuedSession<'a>>,
    pub tenant: Option<&'a str>,
    pub tenant_hash: u64,
    pub priority: i32,
    pub streaming: bool,
    /// The most tokens the answer may hold. Zero states none.
    pub max_output_tokens: u32,
    /// For admission limits only. Zero charges no body tokens.
    pub body_tokens: u32,
    pub media: MediaCounts,
    pub demands: Demands,
    pub encode: Option<EncodeItems<'a>>,
    pub attempt: u8,
    pub tried: &'a [WorkerId],
    /// Decision budget in microseconds per call. Zero is unbounded and skips the budget clock.
    pub budget_micros: u32,
    pub asked_again: bool,
    #[cfg(feature = "follower")]
    pub without_controller: Option<super::series::ByHost>,
    /// A retry keeps a pair already chosen by number. Its headers still select the policy.
    pub pair_already_targeted: bool,
    pub decode_again: bool,
    pub counted_on_decode: bool,
    pub ring: Option<&'a dyn LentRing>,
    pub admits: Option<WorkerRule<'a>>,
    pub admits_kept: Option<&'a RuleCell>,
    /// Position-indexed membership matching `PairLists::decode_places` (`Some(&[])` allows none)
    /// for O(1) controller-answer checks; `None` checks `decode_places` directly.
    pub decode_place_flags: Option<&'a [bool]>,
    /// Whether `PairLists::decode_places` is fixed for the generation owning `admits_kept`.
    pub decode_places_kept: bool,
    /// Caller opt-in and combined-phase context for single-worker `pd-pair` local overflow.
    pub local_overflow: Option<&'a LocalOverflow<'a>>,
    pub ticket: Option<Ticket>,
    pub(crate) unjudged: bool,
    pub lifted_veto_kept: Option<&'a Cell<LiftedVeto>>,
    pub refusal_amount_kept: Option<&'a Cell<Option<LimitAmount>>>,
    pub would_refuse_kept: Option<&'a Cell<Option<LimitAmount>>>,
    pub refusal_block_kept: Option<&'a Cell<Option<RefusalBlock>>>,
    /// Admission name whose rate limits this request already paid; matching admissions skip
    /// charging while load limits, scheduler queues, preemption, and token settlement still run.
    /// The engine writes the name of each admission it charges back into the cell.
    pub paid_admission: Option<&'a Cell<Option<Arc<str>>>>,
    /// In a call that sets a capped band, copy with `made: request.made.clone()` to
    /// preserve it. Outside a call use `made: Default::default()`.
    pub(crate) made: BandCell,
    pub(crate) passed: bool,
}

impl<'a> PlaceRequest<'a> {
    /// A first attempt with only the resolved model and lists: everything else starts absent, false
    /// or zero.
    #[inline]
    #[must_use]
    pub fn of(model: &'a str, lists: WorkerLists<'a>) -> Self {
        Self {
            model,
            lists,
            prompt: Prompt::NONE,
            headers: &(),
            request_id: None,
            explain_id: None,
            explain_id_header: None,
            issued_session: None,
            tenant: None,
            tenant_hash: 0,
            priority: 0,
            streaming: false,
            max_output_tokens: 0,
            body_tokens: 0,
            media: MediaCounts::NONE,
            demands: Demands::default(),
            encode: None,
            attempt: 0,
            tried: &[],
            budget_micros: 0,
            asked_again: false,
            #[cfg(feature = "follower")]
            without_controller: None,
            pair_already_targeted: false,
            decode_again: false,
            counted_on_decode: false,
            ring: None,
            admits: None,
            admits_kept: None,
            decode_place_flags: None,
            decode_places_kept: false,
            local_overflow: None,
            ticket: None,
            unjudged: false,
            lifted_veto_kept: None,
            refusal_amount_kept: None,
            would_refuse_kept: None,
            refusal_block_kept: None,
            paid_admission: None,
            made: BandCell(Cell::new((0, 0))),
            passed: false,
        }
    }

    /// Without a cell this returns `None`. Reading preserves the block.
    #[must_use]
    pub fn refusal_block(&self) -> Option<RefusalBlock> {
        let kept = self.refusal_block_kept?;
        let block = kept.take();
        kept.set(block.clone());
        block
    }

    #[cfg(feature = "follower")]
    #[inline]
    pub(super) fn keep_refusal_block(&self, block: Option<RefusalBlock>) {
        if let (Some(kept), Some(block)) = (self.refusal_block_kept, block) {
            kept.set(Some(block));
        }
    }

    #[inline]
    pub(crate) fn band(&self) -> i32 {
        self.made.get().unwrap_or(self.priority)
    }

    /// A reused cell can retain an earlier amount until another limit refusal.
    #[must_use]
    pub fn refusal_amount(&self) -> Option<LimitAmount> {
        self.refusal_amount_kept.and_then(Cell::get)
    }

    /// The accepted placement's fallback, if the host lent a cell for it.
    #[must_use]
    pub fn lifted_veto(&self) -> LiftedVeto {
        self.lifted_veto_kept.map_or(LiftedVeto::None, Cell::get)
    }

    #[inline]
    pub(super) fn note_lifted(&self, lifted: LiftedVeto) {
        if lifted != LiftedVeto::None {
            if let Some(kept) = self.lifted_veto_kept {
                kept.set(lifted);
            }
        }
    }

    pub(super) fn note_decode(&self, first: LiftedVeto, encode_overload: bool, decode: LiftedVeto) {
        if decode != first && !(encode_overload && decode == LiftedVeto::Overload) {
            self.note_lifted(decode);
        }
    }

    #[inline]
    pub(super) fn would_refuse(&self, amount: LimitAmount) {
        if let Some(kept) = self.would_refuse_kept {
            would_refuse_into(kept, amount);
        }
    }

    pub(super) const fn phase(&self) -> Phase {
        match self.lists {
            WorkerLists::Pair(_) | WorkerLists::Encode(_) => Phase::Prefill,
            WorkerLists::None | WorkerLists::Single(_) => Phase::Single,
        }
    }

    pub(super) const fn is_retry(&self) -> bool {
        self.attempt != 0 || !self.tried.is_empty()
    }

    pub(super) const fn asks_decode_again(&self) -> bool {
        self.decode_again && matches!(self.lists, WorkerLists::Pair(_) | WorkerLists::Encode(_))
    }

    #[inline]
    fn plain_facts(&self) -> Plain {
        Plain {
            phase: self.phase(),
            wires: WireModes::NONE,
            prompt_tokens: prompt_tokens_of(self.prompt.tokens),
        }
    }

    #[inline]
    pub(super) fn retry_facts(&self) -> Option<(Plain, Retried<'a>)> {
        if self.encode.is_some() || self.asks_decode_again() {
            return None;
        }
        Some((
            self.plain_facts(),
            Retried {
                tried: self.tried,
                demands: self.demands,
                admits: self.admits,
            },
        ))
    }
}

/// For the same spec and request, host and controller cells must agree on
/// the `count-only` amount. Use [`LimitAmount`] order across limits.
#[inline(always)]
pub(super) fn would_refuse_into(kept: &Cell<Option<LimitAmount>>, amount: LimitAmount) {
    let first = kept.get().map_or(amount, |first| first.min(amount));
    kept.set(Some(first));
}

pub(super) fn tenant_of<'a>(request: &PlaceRequest<'a>) -> Identity<'a> {
    let hashed = || Identity::hashed(request.tenant_hash);
    request.tenant.map_or_else(hashed, Identity::plain)
}

impl PlaceRequest<'_> {
    #[inline(always)]
    pub(super) fn stated_band(&self, spec: &AppliedSpec) -> i32 {
        let engine = spec.engine();
        if !engine.cuts_bands() {
            return self.priority;
        }
        match self.made.get() {
            Some(band) => band,
            None => engine.asked_band(tenant_of(self), self.priority, &self.headers),
        }
    }

    /// Call only before making the band.
    #[inline]
    pub(super) fn made_band(&self, spec: &AppliedSpec) -> (i32, i32) {
        let tenant = tenant_of(self);
        spec.engine()
            .asked_and_cut_band(tenant, self.priority, &self.headers)
    }

    #[inline]
    pub(super) fn match_single(
        &self,
        spec: &AppliedSpec,
        takers: &SingleTakers,
        headers: &[Header<'_>],
    ) -> (Option<MatchedTaker>, usize) {
        let (tokens, text) = (self.prompt.tokens, self.prompt.text);
        let size = || tokens_or_text(prompt_tokens_of(tokens), prompt_bytes_of(tokens, text));
        let band = || {
            spec.engine()
                .cut_band(tenant_of(self), self.stated_band(spec))
        };
        takers.find(size, band, || tenant_of(self), headers)
    }
}

/// `priority` is the host's number until the call makes a band: a binding lookup before that
/// takes [`PlaceRequest::stated_band`].
#[inline]
pub(super) fn matched_of<'a>(request: &PlaceRequest<'a>) -> RequestFacts<'a> {
    let prompt = request.prompt;
    RequestFacts {
        model: request.model,
        phase: request.phase(),
        tenant: request
            .tenant
            .map_or_else(|| Identity::hashed(request.tenant_hash), Identity::plain),
        priority: request.band(),
        prompt_tokens: prompt_tokens_of(prompt.tokens),
        prompt_bytes: prompt_bytes_of(prompt.tokens, prompt.text),
        ..RequestFacts::default()
    }
}

#[inline(always)]
fn states_nothing_more(request: &PlaceRequest<'_>) -> bool {
    request.attempt == 0 && request.tried.is_empty() && request.demands.is_none()
}

#[inline]
pub(super) fn plain_of(
    request: &PlaceRequest<'_>,
    missed: &[WorkerId],
    places: Option<&[u32]>,
) -> Option<Plain> {
    let plain = states_nothing_more(request)
        && missed.is_empty()
        && places.is_none()
        && request.encode.is_none()
        && !request.asks_decode_again();
    plain.then(|| request.plain_facts())
}

#[inline]
pub(super) fn plain_single(request: &PlaceRequest<'_>) -> Option<Plain> {
    debug_assert!(
        matches!(request.lists, WorkerLists::Single(_)) && request.encode.is_none(),
        "plain_single is only called for single requests without encode items"
    );
    states_nothing_more(request).then(|| request.plain_facts())
}

#[derive(Clone, Copy)]
pub(super) struct Retried<'a> {
    pub(super) tried: &'a [WorkerId],
    pub(super) demands: Demands,
    pub(super) admits: Option<WorkerRule<'a>>,
}

/// Wait with `InProcess::turn` and return the ticket in [`PlaceRequest::ticket`], or give it up
/// with `InProcess::give_up`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Ticket {
    pub id: u64,
    /// Maximum remaining wait at issue, in microseconds.
    pub max_wait_micros: u32,
}

/// `None` means the rule rejected no worker.
pub(super) type Taken = Option<Box<[u32]>>;

/// Publish a fresh cell with each membership generation, one per rule and pair of lists; the rule
/// may depend only on worker construction.
#[derive(Default)]
pub struct RuleCell {
    pub(super) prefills: OnceLock<Taken>,
    pub(super) decodes: OnceLock<Taken>,
}

impl RuleCell {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            prefills: OnceLock::new(),
            decodes: OnceLock::new(),
        }
    }
}

impl fmt::Debug for RuleCell {
    /// `None` means unchecked. `Some(None)` means checked and no worker refused.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kept =
            |side: &OnceLock<Taken>| side.get().map(|taken| taken.as_deref().map(<[u32]>::len));
        f.debug_struct("RuleCell")
            .field("prefills", &kept(&self.prefills))
            .field("decodes", &kept(&self.decodes))
            .finish()
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/request/tests.rs"]
mod tests;
