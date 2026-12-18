//! Caller-supplied facts for [`InProcess::place`](super::InProcess::place).
//! Placement builds the engine request because it needs the deciders' lists.
//! [`matched_of`] and [`plain_of`] also work before that request exists.

pub(crate) mod issued;

use std::{cell::Cell, fmt, sync::OnceLock};

use smg_worker::identity::basic::Worker;

use self::issued::IssuedSession;
use super::{refusal::RefusalBlock, WorkerLists};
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
    policies::consistent_hashing::LentRing,
};

/// The engine reads only the spec's routing, client, target, priority and view
/// headers plus host-named headers for decision lookup and profile selection.
/// [`IssuedSession`] reads the host's request id through its own header reader.
pub trait HeaderRead {
    /// Return the value if present. The caller supplies a lowercase name.
    fn header(&self, name: &str) -> Option<&[u8]>;

    /// The engine parses HTTP header names once at spec application. Override this
    /// to avoid parsing again per request. The default calls [`Self::header`] with
    /// lowercase text. Non-HTTP names go directly to that method as written.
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
        let (_, value) = self.iter().find(|(held, _)| *held == name)?;
        Some(value.as_bytes())
    }
}

/// The map keeps lowercase names and returns the first value as bytes.
/// Sources that need text skip non-text values.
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

/// Reads view headers from a `ShownHeaders` snapshot, falling back to `ByKeptName` for others.
pub(super) struct ShownRead<'r, 'a>(
    pub(super) &'r AppliedSpec,
    pub(super) Option<&'r ShownHeaders<'a>>,
    pub(super) ByKeptName<'a>,
);

impl<'a> ShownRead<'_, 'a> {
    #[inline]
    fn shown(&self, name: &str) -> Option<Option<&'a [u8]>> {
        let shown = self.1?;
        let at = u8::try_from(self.0.view_headers().position(|n| n == name)?).ok()?;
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

/// A view lists real headers only, so it needs no issued-id lookup.
impl<'a> SourceRead<'a> for &'a dyn HeaderRead {
    fn by_name(&self, name: &str) -> Option<&'a [u8]> {
        self.header(name)
    }

    fn by_parsed(&self, name: &http::HeaderName) -> Option<&'a [u8]> {
        self.header_by(name)
    }
}

/// Index headers by position in the view (at most 256). Use `own` first,
/// falling back to the request header only if its value is UTF-8; non-UTF-8
/// presence is tracked in the bitset so [`ShownRead`] distinguishes invalid
/// UTF-8 from absence.
#[inline]
pub(super) fn shown<'a>(
    spec: &AppliedSpec,
    read: &'a dyn HeaderRead,
    own: impl Fn(&str) -> Option<&'a str>,
) -> ShownHeaders<'a> {
    let mut bad = [0u64; 4];
    let stated = |((name, kept), at): ((&str, &KeptName), u8)| {
        let value = match own(name) {
            Some(text) => text,
            None => std::str::from_utf8(kept.read(name, &read)?)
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

/// Keep view order. A spill moves all headers to the heap, with room for
/// twice [`HEADERS_KEPT_INLINE`] in the first allocation.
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

/// The caller's lookup keys for a borrowed tree or placement map. Use the same
/// cache partition as [`Prompt::seeds`]. One entry serves both sides of a pair.
/// Each decision that reads the tree or map asks once. With no stage reading
/// either, the entry is never asked. See [`InProcess::place`](super::InProcess::place)
/// for which target gets the prompt.
pub trait PromptEntry {
    /// Return `None` without token ids. The partition marker fills whole pages of
    /// `page` tokens. A hash index asks for the placement map key with a one-token
    /// page, so the marker is the partition's two ids.
    fn token_key(&self, page: usize) -> Option<TokenKey<'_>>;

    /// For a borrowed string tree. Keep the default `None` if you have token ids,
    /// lack text or lend no string tree.
    fn text_key(&self) -> Option<TextKey<'_>> {
        None
    }
}

/// Build between awaits. Even without an entry, a prompt is neither [`Send`] nor [`Sync`].
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct Prompt<'a> {
    pub tokens: Option<&'a [u32]>,
    /// Token ids take precedence over text.
    pub text: Option<&'a str>,
    /// The caller must distinguish cache partitions. Use [`HashSeeds::PLAIN`] without one.
    pub seeds: HashSeeds,
    /// Without an entry, a tree lookup can name workers only from the model's cache
    /// events. A hash lookup names none. See [`PromptEntry`] for the caller's duties.
    pub entry: Option<&'a dyn PromptEntry>,
}

impl Prompt<'_> {
    /// Start here outside the crate and assign the fields you have.
    pub const NONE: Self = Self {
        tokens: None,
        text: None,
        seeds: HashSeeds::PLAIN,
        entry: None,
    };
}

/// Sizes alone: a client's tokens and text reach no log line.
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

/// A route's per-request test. Put restrictions common to every request in the
/// worker list. At first placement the rule must be read-only. It may see any listed
/// worker, ready or not. Refusal at a ready pick overrides earlier approval. Only a later
/// decode decision may take resources on approval. It tests picks alone, best first,
/// through the first approval. Inside a decision or retry pick, never call the engine.
/// A rule panic there reaches the caller and prevents any prompt write it was checking.
///
/// # Invariants
/// - Count named pairs in list order at stated places meeting hard demands. Skip
///   masked places except for decodes when only the prefill reads the name.
/// - With only prefill named, check available prefills and each decode once,
///   even masked or unready decodes.
/// - With both named, check available workers. If no decode passes and the binding
///   steers a wholly overloaded pool, test decodes passing every veto but overload.
/// - With only decode named, check available decodes and available prefills through
///   the first that opens the pair. Once open, check every stated prefill, ready or not.
/// - If no available prefill opens a pair naming only its decode and the profile allows
///   overloaded prefills, repeat the search ignoring only overload. This can repeat checks.
pub type WorkerRule<'a> = &'a dyn Fn(&dyn Worker) -> bool;

/// Start with [`Self::of`] and set the facts you have. Build a fresh request per
/// call between awaits. The headers, rule and prompt entry need not be [`Sync`],
/// so the request is not [`Send`]. Lend empty refusal cells per call. Calls never
/// clear them, so reusing a cell can expose a previous answer.
///
/// `PlacementSide::decode_again` holds the pair lock while calling the rule, headers,
/// ring, list admission and workers. These callbacks must leave both sides alone.
/// Sending or dropping either side from a callback would deadlock.
#[non_exhaustive]
pub struct PlaceRequest<'a> {
    /// The model the request is for, as its caller resolved it.
    pub model: &'a str,
    /// One list, a pair with pairing classes, or three lists for an encode request.
    pub lists: WorkerLists<'a>,
    pub prompt: Prompt<'a>,
    pub headers: &'a dyn HeaderRead,
    /// A routing source when the spec names it. First choice for sample lookup
    /// (see [`InProcess::explained`](super::InProcess::explained)).
    pub request_id: Option<&'a str>,
    /// Host id read only for sampling when the request id is absent or empty.
    /// It supplies no routing value and no lease holds it.
    pub explain_id: Option<&'a str>,
    /// Lowercase header name for sampling. Read only when sampling is enabled,
    /// the request id is empty or absent and [`Self::explain_id`] is unset.
    pub explain_id_header: Option<&'a str>,
    /// With `issue_session_id`, try this last when no other source supplied a key.
    /// Without it a keyless request stays keyless. See [`IssuedSession`].
    pub issued_session: Option<&'a IssuedSession<'a>>,
    pub tenant: Option<&'a str>,
    /// [`fingerprint`](crate::engine::fingerprint) of the tenant id, or zero for none.
    /// Tenant text takes precedence.
    pub tenant_hash: u64,
    /// Host band (zero for none), shown to plugins if the spec neither sets nor reads priority.
    /// Else the tenant cap limits the first of mapped `view.priority`, host, tenant or default.
    pub priority: i32,
    pub streaming: bool,
    /// The most tokens the answer may hold. Zero states none.
    pub max_output_tokens: u32,
    /// All prompts in the body, in tokens, for admission limits only. Zero charges
    /// no body tokens. Stages, binding matches and send counts still use prompt size.
    pub body_tokens: u32,
    pub media: MediaCounts,
    pub demands: Demands,
    /// For [`WorkerLists::Encode`] only. With `None` place the pair. The call uses
    /// [`Self::ring`] for items and ignores any ring set in [`EncodeItems`].
    pub encode: Option<EncodeItems<'a>>,
    /// Zero on the first attempt. A failed pair adds two tried workers per attempt.
    pub attempt: u8,
    /// Workers sent failed attempts, by id on each side of a pair.
    pub tried: &'a [WorkerId],
    /// Decision budget in microseconds per call. Zero is unbounded and skips the budget clock.
    /// # Invariants
    /// - Singles, pairs and encodes get the full budget on the first decision unless
    ///   the call starts timing early for [`Self::admits`].
    /// - Start before checking an unnamed request's lists. Checks to count a named
    ///   worker precede the start. Later decisions deduct elapsed time including pick checks.
    /// - If time runs out before a decision, shed under `budget` with no side. This
    ///   also replaces a first `PrefillsFull` wait if rule checks exhaust the budget.
    /// - If the pending decision is restricted to a rule's prefills because it took
    ///   no decode, keep the rule's shed instead.
    pub budget_micros: u32,
    /// Set for another ask on the same attempt without a ticket, e.g. after waiting
    /// for prefill room. Skip limit charges, admission checks and counts, and holds.
    pub asked_again: bool,
    /// Why the controller did not place this request. Count a local placement at send.
    #[cfg(feature = "follower")]
    pub without_controller: Option<super::series::ByHost>,
    /// Ask for a new decode after prefill answers. With after-prefill selection the call
    /// then books only prefill, subject to the exceptions below. Clear for simultaneous sends.
    /// # Invariants
    /// - With one list or none this flag has no effect, even on the plain request test.
    /// - Book a named decode with prefill, whether one or both sides name workers.
    ///   A later decision would use the pair's routing value.
    /// - Book both if the decode must take images (`decode_images` or references with
    ///   images or video). A later decode decision lacks image facts.
    /// - Also book both when items leave vision or reference processing to encoders.
    ///   A later decision would impose that demand on the decode.
    pub decode_again: bool,
    /// Set when your guard counts this request in flight on the first decode during
    /// a later decode decision. Otherwise the counts stand. The first decision ignores it.
    /// # Invariants
    /// - Subtract one in flight only from that id in the current list. Leave its
    ///   session key count unchanged. See [`crate::engine::Constraints::counted_on_decode`].
    /// - Subtract one from that decode's count for the key only if the key matches the
    ///   guard's, assumed to be the first decision's key.
    /// - If your guard uses another key, pass it to `Placed::decode_again` for that key.
    /// - When `Placement::decode_again_keyed` returns a new key, raise its count before
    ///   lowering the old one, even if the decode stays put.
    pub counted_on_decode: bool,
    /// One model ring shared by both sides. See [`LentRing::head_position`] for prefix
    /// lookups and [`RequestFacts::decode_ring_positions`] for different rules per side.
    /// # Invariants
    /// - Only a profile using the ring asks for positions, by key text or prefix heads.
    ///   Without a position (including no heads for a prefix), that side uses its stage's ring.
    /// - Keep the ring while either side has a position, even with two prefix rules.
    /// - The encode profile alone determines whether and how to place an item's key
    ///   text on this ring, even when the request's own profile ignores it.
    pub ring: Option<&'a dyn LentRing>,
    /// See [`InProcess::place`](super::InProcess::place) for [`WorkerRule`] checks on
    /// picks, prompt writes and retries. For encode requests check the pair, never encoders.
    ///
    /// For unnamed singles under a turn-taking picker or a scorer ordering by its rows,
    /// check the whole list before deciding, except for the draw below. Include workers
    /// off the request's wire. Use the matched profile when binding depends on facts.
    /// If the rule rejects every worker on a nonempty list, shed under `admits` unless
    /// no worker meets the demands. In that case the decision supplies the refusal.
    /// Narrowing a list restricts turns and scores to the accepted places. Recheck the pick.
    /// See `place::single::ruled` for when round-robin can still use one pick.
    ///
    /// A plain first attempt without a budget may skip that list check if every single
    /// place draws two, the list has at least 16 workers and none has multiple ranks.
    /// Check drawn workers even if unready. Skip refusals and use a successful pick
    /// without rechecking. A draw that runs out falls back to the list. Earlier misses
    /// or selective rules on that list can lead to probes or skipped draws even for
    /// other rules. See `PoolMembers::ruled_draw_behind` and `ruled_draw_out` for the
    /// probe and backoff rules. These thresholds can change.
    ///
    /// After a refused single pick, built-in `passthrough` can continue in order through
    /// the first admitted eligible worker, checking each subsequent worker once, ready
    /// or not. Sampling, lease notifications, held places or binding labels preclude
    /// this shortcut (`place::asks_on`).
    ///
    /// For unnamed pairs, check stated prefills before decodes if any possible side
    /// profile (including a canary) takes turns or orders that side's rows under a
    /// picker that doesn't draw two. Respect hard demands and [`RuleCell`]. When the
    /// rule takes workers on both lists and a prefill can pair, a first shed or wait
    /// stands. If no first pick can be sent, recheck the accepted places.
    ///
    /// If the rule leaves no prefill with a partner or rejects every decode,
    /// decide on the original lists before rechecking both. This first decision
    /// takes no list turn, as when the rule alone leaves no prefill to count or
    /// open a named pair. Built-in round-robin uses a separate rotation here.
    /// A later placement among accepted workers takes a normal turn.
    pub admits: Option<WorkerRule<'a>>,
    /// Optional [`RuleCell`] for list checks before a decision. Without one each
    /// applicable request checks the lists afresh.
    pub admits_kept: Option<&'a RuleCell>,
    /// After the turn, repeat the same placement call with the ticket and remaining
    /// wait from [`RequestHold::stated`](crate::engine::RequestHold::stated).
    pub ticket: Option<Ticket>,
    /// Internal fallback when no controller answered and either another ask cannot
    /// help or the host keeps no ticket of its own.
    /// # Invariants
    /// - Judge and charge as an arrival because no controller judged it.
    /// - The host hears no load reports, so limits requiring reports cannot hold it.
    /// - Leave unset for the engine's own tickets. Their turns carry bookings.
    pub(crate) unjudged: bool,
    /// A host may lend a fresh cell to read the veto lifted for the accepted
    /// target. A later decode reports only a new fallback.
    pub lifted_veto_kept: Option<&'a Cell<LiftedVeto>>,
    /// Optional cell for [`Self::refusal_amount`]. Only a limit refusal writes it.
    pub refusal_amount_kept: Option<&'a Cell<Option<LimitAmount>>>,
    /// For `count-only` rate limits, keep the first insufficient amount in [`LimitAmount`]
    /// order without refusing. Load limits and limits with room leave the cell alone.
    pub would_refuse_kept: Option<&'a Cell<Option<LimitAmount>>>,
    /// Optional cell for [`Self::refusal_block`], including a scheduler's block on hold.
    pub refusal_block_kept: Option<&'a Cell<Option<RefusalBlock>>>,
    /// In a call that sets a capped band, copy with `made: request.made.clone()` to
    /// preserve it. Outside a call use `made: Default::default()`.
    pub(crate) made: Cell<Option<i32>>,
    /// Internal fallback after giving up a controller pick. The controller passed
    /// and charged it, so keep no local charge for token limits at completion.
    pub(crate) passed: bool,
}

impl<'a> PlaceRequest<'a> {
    /// A first attempt with only the resolved model and lists. All optional facts,
    /// flags, counters and output cells start absent, false or zero.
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
            decode_again: false,
            counted_on_decode: false,
            ring: None,
            admits: None,
            admits_kept: None,
            ticket: None,
            unjudged: false,
            lifted_veto_kept: None,
            refusal_amount_kept: None,
            would_refuse_kept: None,
            refusal_block_kept: None,
            made: Cell::new(None),
            passed: false,
        }
    }

    /// Status and headers from the host engine's rate limit or scheduler. With a
    /// fresh cell, only a refusal by either or a scheduler hold supplies a block.
    /// Without a cell this returns `None`. Reading preserves the block.
    ///
    /// For `Refusal::Limit`, [`Self::refusal_amount`] selects the block. Use the scheduler
    /// block for `Refusal::Full`. For `Turn::Waited`, keep the block from the call that held
    /// the request. A new hold under a later spec uses that spec's block.
    ///
    /// Controller refusals and tickets supply no local block. When the controller
    /// doesn't answer, a host ticket or shed at the admission cap supplies the
    /// host scheduler's block.
    #[must_use]
    pub fn refusal_block(&self) -> Option<RefusalBlock> {
        let kept = self.refusal_block_kept?;
        let block = kept.take();
        kept.set(block.clone());
        block
    }

    /// Until the call sets a band, this reads the host's number.
    #[inline]
    pub(crate) fn band(&self) -> i32 {
        self.made.get().unwrap_or(self.priority)
    }

    /// Read alongside `Refusal::Limit`, which carries no amount. Across refusing
    /// limits, the first insufficient amount in [`LimitAmount`] order wins.
    /// A controller refusal uses `Shed.amount`, absent on older controllers.
    ///
    /// Without a cell or with a fresh cell and no limit refusal, returns `None`.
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

    pub(super) fn note_decode(&self, first: LiftedVeto, decode: LiftedVeto) {
        if decode != first {
            self.note_lifted(decode);
        }
    }

    /// If the host lent a cell, record the local `count-only` amount or the one
    /// reported by the controller.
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

    /// Request construction and the plain test must agree on whether a later decode was requested.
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
    /// Use this band for decisions, matches and frames. Without a priority table
    /// use the host's number. Otherwise the placing call sets the capped band once
    /// and removes it on exit. Without a made band, state the requested band before
    /// the tenant cap, as on a frame asking the controller.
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

    /// Call only before making the band. Resolve requested and capped bands together
    /// so a configured header and the tenant need only one lookup each.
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

/// A lookup using these facts must agree with the made request. Measure prompt
/// size in token ids, otherwise bytes. Neither character counts nor block hashes
/// are needed for that size.
///
/// [`super::made::Made::matched`] adds view headers and, for uncached-token estimates,
/// inputs from the hashed prompt. Early draws and picks require a spec without estimate
/// matches; models whose bindings read view headers attach them on demand.
/// When priorities apply and no call made a band, substitute [`PlaceRequest::stated_band`].
/// Binding lookup applies the tenant cap.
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

/// The terms of plainness that a request's own fields decide, whatever its lists.
#[inline(always)]
fn states_nothing_more(request: &PlaceRequest<'_>) -> bool {
    request.attempt == 0 && request.tried.is_empty() && request.demands.is_none()
}

/// The made request and an early pick must agree on plainness and size.
/// `missed` lists unsendable targets from earlier asks in this call. Pass
/// `places` for restrictions on this ask, except when testing whether a request
/// held ahead by its route rule would otherwise be plain. Pass `None` then.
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

/// Plainness for a `Single` request whose encode items `InProcess::placed` already declined,
/// with no earlier miss or place restriction.
#[inline]
pub(super) fn plain_single(request: &PlaceRequest<'_>) -> Option<Plain> {
    debug_assert!(
        matches!(request.lists, WorkerLists::Single(_)) && request.encode.is_none(),
        "plain_single is only called for single requests without encode items"
    );
    states_nothing_more(request).then(|| request.plain_facts())
}

/// On a one-pick retry the route rule checks up to `MAX_TARGETS` eligible candidates,
/// skipping tried workers when filtered. Recheck the pick. A refusal then acts like
/// one on the first attempt. With a rule and an in-order picker avoiding tried workers,
/// all tried workers must precede the pick. The walk after refusal ignores the filter.
/// See [`super::PoolMembers::pick_retry`] for when a full decision is required.
#[derive(Clone, Copy)]
pub(super) struct Retried<'a> {
    pub(super) tried: &'a [WorkerId],
    pub(super) demands: Demands,
    pub(super) admits: Option<WorkerRule<'a>>,
}

/// Only the engine issues tickets, via `Unplaced::Held`. The host may read,
/// copy and compare them. Wait with `InProcess::turn` and return the ticket
/// in [`PlaceRequest::ticket`] or give it up with `InProcess::give_up`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Ticket {
    /// Unique among tickets issued by this process.
    pub id: u64,
    /// Maximum remaining wait at issue, in microseconds.
    pub max_wait_micros: u32,
}

/// `None` means the rule rejected no worker.
pub(super) type Taken = Option<Box<[u32]>>;

/// Cache places accepted by the route rule for checks before a pair
/// or encode decision. Use only when a profile requires that check, the request
/// names no worker and neither list specifies places. Fill each side on first use.
/// Reuse skips the initial list checks, subject to debug assertions. It changes
/// neither the pick checks nor the retry and turn rules in [`PlaceRequest::admits`].
///
/// # Invariants
/// - Publish a fresh cell with each membership generation, one per rule and
///   pair of lists. The rule may depend only on worker construction.
/// - Concurrent fills may both run the rule outside the cell. Neither waits
///   for the other's checks. One result per list stays.
/// - Debug assertions recheck each cached list on use and panic on a mismatch.
/// - Changing the rule can skew turns if it still admits a cached place. If
///   it admits none, placement can shed with no endpoint despite an uncached match.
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
