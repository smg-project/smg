//! A binding that asks more of a request than its model and its phase.
//!
//! A document's binding may state facts of the request in its `match`
//! beside the model and the phase: the prompt's size (`prompt_tokens`), the
//! tenant, the priority band and a header. Such a binding takes the
//! requests every field of it holds for, and the first binding in the
//! document's order that takes a request decides it.
//!
//! The engine of a document that states such a field holds a table with
//! no place in it ([`ByModel::asking`]). Every lookup of that engine misses
//! the table, as a lookup of a model no binding names does, and the miss
//! asks the bindings in the document's order here. The engine of any other
//! document keeps the lookup it had: a lookup that finds its binding in a
//! table or on a walk runs nothing of this file.
//!
//! Three questions are asked of such a document:
//!
//! - **By a request** ([`Engine::entry_of`]): the first binding that names
//!   the request's model and the phase and whose every field holds for it.
//! - **Of a model alone** ([`Engine::entry`]): the first binding that names
//!   the model and the phase, where that binding asks nothing of a request,
//!   so every request of the model is its own. Where it asks, no one
//!   binding answers for the model, and the question is answered as for a
//!   model no binding names. What a host must feed such a model is the
//!   union over the bindings its requests can take ([`Engine::reads_for`]),
//!   and no pick alone decides its place ([`Engine::place_for`]).
//! - **Of a pair's model alone** ([`Engine::first_taker`]): the first
//!   binding that names the model and the phase, whether it asks or not. A
//!   document's check holds the bindings one model's requests can take to
//!   one plan, and under a plan of several sides to one overload block
//!   ([`BesideAPair`]). So the first of them answers what a pair is asked
//!   ahead of its request's facts, where they state it alike: whether a
//!   phase is a side of a pair. Their decode profiles may differ under
//!   either plan, and so may their encode profiles: what a host asks of a
//!   model's decode side or of its encoders is answered for each of them
//!   ([`Engine::asked_pair_side`]). Their labels may differ under either
//!   plan too: each of a pair's decisions holds its sides to the labels of
//!   its request's own binding, and an encode request's holds its three
//!   lists to them. Each of a pair's decisions is found by its request, as
//!   a single request's is: the first one, and a decode decided again. So
//!   is the pass of an encode request.

use std::cell::Cell;

use super::{
    profile_index, slot, Binding, ByModel, Engine, Entry, HeadPlaces, Marks, NamedBy, Plan,
    Profile, RowTests, PAIR_SIDES, PHASES,
};
use crate::{
    document::spec::Needs,
    engine::view::{fingerprint, Identity, Phase, RequestFacts},
};

/// What a binding asks of a request beside its model and its phase: the
/// request fields of a document's `match`. A field left out asks nothing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RequestMatch {
    /// The closed range the prompt's size lies in (`match.prompt_tokens`):
    /// its least size and its greatest.
    pub(crate) prompt_size: Option<(u32, u32)>,
    /// The closed range the request's estimated uncached tokens lie in
    /// (`match.uncached_tokens`): the least and the greatest. The estimate
    /// is the one the engine's own placing call states
    /// (`RequestFacts::uncached_tokens`), so the validator hands the range
    /// over a catalog of that call alone.
    pub(crate) uncached: Option<(u32, u32)>,
    /// The tenant the request is of (`match.tenant`).
    pub(crate) tenant: Option<Tenant>,
    /// The closed range the request's priority band lies in
    /// (`match.priority`): its least band and its greatest.
    pub(crate) priority: Option<(i32, i32)>,
    /// The header the request carries (`match.header`).
    pub(crate) header: Option<HeaderAsked>,
}

/// A tenant a binding names, or the document's `tenants`: its id as the
/// document writes it, with the id's fingerprint. A request states its
/// tenant by the fingerprint, and by the text too where its host holds
/// the text ([`Identity`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Tenant {
    /// The table of a document's `tenants` keeps its ids in this order.
    pub(super) hash: u64,
    id: Box<str>,
}

impl Tenant {
    /// The tenant of the id `id`, as a document's `match.tenant` writes it.
    pub(crate) fn of(id: &str) -> Self {
        Self {
            hash: fingerprint(id.as_bytes()),
            id: id.into(),
        }
    }

    /// Whether `stated` is this tenant: by its fingerprint, and by its
    /// text where the request holds the text. A request that states no
    /// tenant is of none: a fingerprint is never the absent key's zero.
    pub(super) fn is(&self, stated: Identity<'_>) -> bool {
        stated.hash == self.hash && stated.plain.is_none_or(|plain| *plain == *self.id)
    }
}

/// A header a binding asks of a request: the header's place in the
/// document's `view.headers`, as a request's facts name it, and the values
/// that match. No value asks the header's presence alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HeaderAsked {
    /// The header's place in the view's list.
    at: u8,
    /// The values that match, each compared byte for byte.
    values: Box<[Box<str>]>,
}

impl HeaderAsked {
    /// The header at the place `at` of the view's list, with the `values`
    /// a document's `match.header` names.
    pub(crate) fn of(at: u8, values: &[String]) -> Self {
        let values = values.iter().map(|value| Box::<str>::from(value.as_str()));
        Self {
            at,
            values: values.collect(),
        }
    }

    /// Whether the request of `facts` carries the header, with one of the
    /// values where the binding names any. A request's facts hold a header
    /// whose value is text, and no other.
    pub(super) fn carried_by(&self, facts: &RequestFacts<'_>) -> bool {
        let mut carried = facts.headers.iter();
        carried
            .find(|header| header.name == self.at)
            .is_some_and(|header| {
                self.values.is_empty() || self.values.iter().any(|value| **value == *header.value)
            })
    }
}

// `asks_nothing` and `holds` each name every field of the struct in one
// pattern, so a field added later stops the build here until both have
// answered for it.
impl RequestMatch {
    /// Whether the binding asks nothing of a request: every request of its
    /// model and phase is its own.
    pub(crate) const fn asks_nothing(&self) -> bool {
        let Self {
            prompt_size,
            uncached,
            tenant,
            priority,
            header,
        } = self;
        prompt_size.is_none()
            && uncached.is_none()
            && tenant.is_none()
            && priority.is_none()
            && header.is_none()
    }

    /// Whether every field holds for the request of `facts`. The prompt's
    /// size is the one every stage reads ([`RequestFacts::prompt_size`]):
    /// the count of token ids, else the text's bytes over four. The
    /// estimate is that size less what the placing call stated a worker
    /// holds of the request, once a call
    /// ([`RequestFacts::uncached_tokens`]): it is asked last, of a request
    /// every other field holds for.
    ///
    /// Each fact read here is stated a second time where the placing call
    /// finds a binding with no request made (`Made::matched`, in the
    /// engine's `place` module): a field added here is stated there too.
    /// A debug build asserts at each making that the two find one binding.
    ///
    /// `ESTIMATED` says whether a binding of the document asks the
    /// estimate ([`ByModel::walk`]). Where none does the estimate is not
    /// asked and not read: the walk of the bindings that asks it reads its
    /// two facts once, ahead of the first binding, whatever each binding
    /// asks.
    ///
    /// `band` is the request's priority band as a match reads it: the one
    /// its facts state, cut to the highest band of its tenant under a
    /// document that states one ([`ByModel::walked`]).
    fn holds<const ESTIMATED: bool>(&self, facts: &RequestFacts<'_>, band: i32) -> bool {
        let Self {
            prompt_size,
            uncached,
            tenant,
            priority,
            header,
        } = self;
        let sized = |(least, most): (u32, u32)| (least..=most).contains(&facts.prompt_size());
        let left = |(least, most): (u32, u32)| (least..=most).contains(&facts.uncached_tokens());
        let banded = |(least, most): (i32, i32)| (least..=most).contains(&band);
        let (tenant, header) = (tenant.as_ref(), header.as_ref());
        prompt_size.is_none_or(sized)
            && priority.is_none_or(banded)
            && tenant.is_none_or(|tenant| tenant.is(facts.tenant))
            && header.is_none_or(|header| header.carried_by(facts))
            && (!ESTIMATED || uncached.is_none_or(left))
    }

    /// What a host feeds a request so that the fields can be asked of it:
    /// the prompt's size and the headers of the view. A request states its
    /// tenant and its priority band whatever the document reads. The
    /// estimate is taken of the prompt's size and of its block hashes of
    /// either kind, so a binding that asks it declares the three.
    const fn needs(&self) -> Needs {
        let mut needs = Needs::NONE;
        let estimated = self.uncached.is_some();
        needs.prompt_size = self.prompt_size.is_some() || estimated;
        needs.token_hashes = estimated;
        needs.text_hashes = estimated;
        needs.headers = self.header.is_some();
        needs
    }
}

impl ByModel {
    /// The table of an engine whose document states a request field: no
    /// place of a binding stands in it, so every lookup misses it, and
    /// `asked` says what each binding asks of a request, in the document's
    /// order. `decode_rings` holds the decode profile of each pair binding
    /// where that profile reads a ring, at the binding's place, and is
    /// empty where no such profile reads one. `bands` are the tenants'
    /// highest bands, where the document states them: a binding's match
    /// reads a request's band as cut to its tenant's.
    fn asking(
        asked: Box<[RequestMatch]>,
        decode_rings: Box<[Option<u16>]>,
        #[cfg(feature = "in-process")] bands: Option<
            std::sync::Arc<super::tenant_bands::TenantBands>,
        >,
    ) -> Self {
        let estimated = asked.iter().any(|asks| asks.uncached.is_some());
        Self {
            walk: if estimated {
                Self::walked::<true>
            } else {
                Self::walked::<false>
            },
            asked,
            decode_rings,
            #[cfg(feature = "in-process")]
            decode_by_first: true,
            #[cfg(feature = "in-process")]
            bands,
            ..Self::over(&[])
        }
    }

    /// Whether this table's document states a request field: a request's
    /// binding is then found by the request, on a miss of the table.
    fn asks_requests(&self) -> bool {
        !self.asked.is_empty()
    }

    /// Whether a binding asks a request's tenant, and whether one asks its
    /// priority band.
    fn asks_tenant_and_band(&self) -> (bool, bool) {
        let tenant = self.asked.iter().any(|asks| asks.tenant.is_some());
        let priority = self.asked.iter().any(|asks| asks.priority.is_some());
        (tenant, priority)
    }

    /// Takes the word that two pair bindings name a decode profile each
    /// for one request ([`Engine::decode_by_request`]): a miss then answers
    /// no decode profile by the first binding that names a model
    /// ([`Self::first_decoding`]).
    #[cfg(feature = "in-process")]
    fn decode_by_request(&mut self) {
        self.decode_by_first = false;
    }

    /// Takes the word that two pair bindings name a decode profile each
    /// for one request's pair that a canary took
    /// ([`Engine::canary_decode_by_request`]).
    #[cfg(feature = "in-process")]
    fn canary_decode_by_request(&mut self) {
        self.canary_decode_by_request = true;
    }

    /// What the binding at `at` asks of a request, where this table's
    /// document states a request field and that binding states one.
    fn asks(&self, at: usize) -> Option<&RequestMatch> {
        self.asked.get(at).filter(|asks| !asks.asks_nothing())
    }

    /// A miss's answer to a question asked of a model alone: the place of
    /// the first binding that names `model` and `phase`, where that
    /// binding asks nothing of a request. `None` where it asks, and under
    /// a document that states no request field: its table held every
    /// binding.
    ///
    /// Cold and out of line: a lookup that finds its binding never comes
    /// here.
    #[cold]
    #[inline(never)]
    pub(super) fn unasked(&self, bindings: &[Entry], model: &str, phase: Phase) -> Option<usize> {
        if self.asked.is_empty() {
            return None;
        }
        let at = first(bindings, model, phase)?;
        self.asks(at).is_none().then_some(at)
    }

    /// A miss's answer to a request: the place of the first binding that
    /// names the request's model and `phase` and whose every request field
    /// holds for `facts`. `None` where none does, and under a document
    /// that states no request field.
    ///
    /// The bindings are walked by the walk the table was made with
    /// ([`Self::walk`]): with the estimate where a binding asks it, and
    /// without it under every other document, whose request then reads
    /// neither of the estimate's facts. The miss stays one call, through
    /// that word.
    #[inline(always)]
    pub(super) fn taker(
        &self,
        bindings: &[Entry],
        facts: &RequestFacts<'_>,
        phase: Phase,
    ) -> Option<usize> {
        (self.walk)(self, bindings, facts, phase)
    }

    /// One walk of [`Self::taker`]: `ESTIMATED` says whether the bindings
    /// are asked the estimate too ([`RequestMatch::holds`]).
    ///
    /// Under a document that states a tenant's highest band (`tenants`)
    /// the bindings are asked by the request's band as cut to it, by one
    /// lookup ahead of the first binding. So every lookup reads the cut
    /// band, whoever stated its facts: a request made, and a call that
    /// finds its binding with none made. A walk under any other document
    /// pays one test.
    ///
    /// Cold and out of line, as [`Self::unasked`] is.
    #[cold]
    #[inline(never)]
    pub(super) fn walked<const ESTIMATED: bool>(
        &self,
        bindings: &[Entry],
        facts: &RequestFacts<'_>,
        phase: Phase,
    ) -> Option<usize> {
        let band = facts.priority;
        #[cfg(feature = "in-process")]
        let band = match &self.bands {
            Some(bands) => bands.cut(facts.tenant, band),
            None => band,
        };
        let takes = |(entry, asks): &(&Entry, &RequestMatch)| {
            entry.binding.matches_as(&entry.glob, facts.model, phase)
                && asks.holds::<ESTIMATED>(facts, band)
        };
        // Under a document that states no request field the list is empty.
        bindings
            .iter()
            .zip(&*self.asked)
            .position(|bound| takes(&bound))
    }

    /// The binding a request resolves to ([`Engine::entry_of`]), by this
    /// table. Out of line, as the lookup of a model alone is
    /// ([`Self::entry`]): the one frame a decision's lookup pays for the
    /// table, since the table's own answer is read in it
    /// ([`Self::find_of`]).
    #[inline(never)]
    fn entry_of<'a>(
        &self,
        bindings: &'a [Entry],
        facts: &RequestFacts<'_>,
        phase: Phase,
    ) -> Option<&'a Entry> {
        let at = self.find_of(bindings, facts, phase)?;
        bindings.get(at)
    }

    /// The place of the binding a request resolves to: the table's own
    /// answer where it holds one, and the request's on a miss
    /// ([`Self::taker`]).
    ///
    /// Read inside each caller: every one stands out of line itself or
    /// inside a function that does, so a lookup pays that one frame for
    /// the table and none for this answer. The miss stays a call.
    #[inline(always)]
    fn find_of(&self, bindings: &[Entry], facts: &RequestFacts<'_>, phase: Phase) -> Option<usize> {
        self.find_or(bindings, facts.model, phase, || {
            self.taker(bindings, facts, phase)
        })
    }

    /// A miss's answer to a question the bindings a model's requests can
    /// take answer alike: the place of the first binding that names `model`
    /// and `phase`, whatever it asks of a request. `None` under a document
    /// that states no request field: its table held every binding.
    ///
    /// Cold and out of line, as [`Self::unasked`] is.
    #[cold]
    #[inline(never)]
    fn first_named(&self, bindings: &[Entry], model: &str, phase: Phase) -> Option<usize> {
        if self.asked.is_empty() {
            return None;
        }
        first(bindings, model, phase)
    }

    /// The first binding a request of `model` can take at `phase`
    /// ([`Engine::first_taker`]), by this table. Out of line, as the lookup
    /// of a model alone is ([`Self::entry`]).
    #[inline(never)]
    fn first_taker<'a>(
        &self,
        bindings: &'a [Entry],
        model: &str,
        phase: Phase,
    ) -> Option<&'a Entry> {
        let miss = || self.first_named(bindings, model, phase);
        let at = self.find_or(bindings, model, phase, miss)?;
        bindings.get(at)
    }

    /// A miss's answer to the question of a model's decode profile
    /// ([`Engine::decode_profile_of`]): the place of the first binding
    /// that names `model` at a pair's prefill, whatever it asks of a
    /// request, as [`Self::first_named`] answers. Where the engine was
    /// told that two pair bindings name a decode profile each for one
    /// request, that binding answers only where it asks nothing of a
    /// request, as a question of a model alone is answered
    /// ([`Self::unasked`]): every request of the model is then its own.
    /// `None` for any other, and under a document that states no request
    /// field: its table held every binding.
    ///
    /// Under `CANARYS` the question is of the profile a pair a canary took
    /// runs ([`Engine::canary_decode`]), and the word is that question's
    /// own ([`Engine::canary_decode_by_request`]).
    ///
    /// Cold and out of line, as [`Self::unasked`] is. It tests one word
    /// ahead of the walk, as [`Self::first_named`] tests the list.
    #[cold]
    #[inline(never)]
    #[cfg(feature = "in-process")]
    fn first_decoding<const CANARYS: bool>(
        &self,
        bindings: &[Entry],
        model: &str,
    ) -> Option<usize> {
        let by_first = if CANARYS {
            !self.canary_decode_by_request
        } else {
            self.decode_by_first
        };
        if by_first {
            return first(bindings, model, Phase::Prefill);
        }
        self.unasked(bindings, model, Phase::Prefill)
    }

    /// The first binding a request of `model` can take at a pair's
    /// prefill, for the question of the model's decode profile
    /// ([`Engine::first_decoder`]), by this table. Out of line, as
    /// [`Self::first_taker`] is, and that lookup but for its miss
    /// ([`Self::first_decoding`]).
    #[inline(never)]
    #[cfg(feature = "in-process")]
    fn first_decoder<'a, const CANARYS: bool>(
        &self,
        bindings: &'a [Entry],
        model: &str,
    ) -> Option<&'a Entry> {
        let miss = || self.first_decoding::<CANARYS>(bindings, model);
        let at = self.find_or(bindings, model, Phase::Prefill, miss)?;
        bindings.get(at)
    }
}

/// The place of the first of `bindings` that names `model` and `phase`,
/// whatever it asks of a request.
fn first(bindings: &[Entry], model: &str, phase: Phase) -> Option<usize> {
    let mut bindings = bindings.iter();
    bindings.position(|entry| entry.binding.matches_as(&entry.glob, model, phase))
}

/// Which two of a document's bindings one request can be taken by
/// ([`Self::share_at`]).
///
/// Two bindings take requests of one model at one phase where their
/// patterns share a model, both cover the phase, and the earlier asks a
/// fact of the request: a request it does not take goes on to the later.
/// A binding ahead of the later that asks nothing, covers the phase and
/// names every model of either takes each such request first: the two
/// then share none there.
///
/// Three checks of a document ask it. A host keeps one table of a list's
/// holders. So two bindings that share a request name there one profile
/// that reads who holds a prompt, or two that are named alike
/// ([`Self::second_holders`]). A host that reads holders by the profile
/// keeps a table for each set of rows, and is told the sets
/// ([`Self::rows_apart`]).
///
/// And a host asks what a pair's plan decides of a model alone, ahead of
/// a request's facts. A decode decided after its prefill may state a
/// request that another of the model's bindings takes, or none of them.
/// So each two that share a request at a pair's phase, a plan of several
/// sides among them ([`Self::share`]), state those words alike
/// ([`Engine::first_taker`]).
///
/// And a host may read the sources of a request's key of its model alone.
/// So each two that share a request at any phase, whatever their plans
/// ([`Self::share_a_request`]), name one key under such a host.
///
/// Each check asks two bindings at a time and keeps no list of them. The
/// binding that takes a binding's requests first is found once a binding
/// and a phase and kept ([`Takers`]), so no two bindings read the
/// bindings ahead of them again.
pub(crate) struct BesideAPair<'a> {
    bindings: &'a [Binding],
    /// What each binding asks of a request, place for place.
    asked: &'a [RequestMatch],
    /// The binding that takes each binding's requests first.
    takers: Takers<'a>,
}

impl<'a> BesideAPair<'a> {
    /// The question over `bindings`, where `asked` is what each asks of a
    /// request, place for place.
    pub(crate) fn of(bindings: &'a [Binding], asked: &'a [RequestMatch]) -> Self {
        Self {
            bindings,
            asked,
            takers: Takers::over(bindings, asked),
        }
    }

    /// Whether the binding at `at` asks a fact of the request.
    pub(crate) fn asks(&self, at: usize) -> bool {
        let asked = self.asked.get(at);
        asked.is_some_and(|asks| !asks.asks_nothing())
    }

    /// The last place a binding can stand at and share a request with the
    /// one at `first`: behind the bindings that take the requests of both
    /// of a pair's phases first, the binding at `first` shares none.
    pub(crate) fn reach(&self, first: usize) -> usize {
        let decode = self.takers.taker(first, Phase::Decode);
        self.takers.taker(first, Phase::Prefill).max(decode)
    }

    /// Whether one request can be taken by the binding at `first` and by
    /// the one at `second`, a later place, where a plan of several sides
    /// stands among the two: at one of a pair's two phases.
    pub(crate) fn share(&self, first: usize, second: usize) -> bool {
        let (earlier, later) = (&self.bindings[first], &self.bindings[second]);
        let pairs = |binding: &Binding| matches!(binding.plan, Plan::PdPair | Plan::Epd { .. });
        (pairs(earlier) || pairs(later))
            && [Phase::Prefill, Phase::Decode]
                .into_iter()
                .any(|phase| self.share_at(first, second, phase))
    }

    /// Whether two bindings of a plan of several sides that one request
    /// can be taken by ([`Self::share`]) name a decode profile each. Under
    /// a document where none do, the first binding a model's requests can
    /// take names the decode profile of each of them, and the engine
    /// answers for a model by it ([`Engine::decode_profile_of`]). The
    /// engine is told behind its build ([`Engine::decode_by_request`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn decodes_apart(&self) -> bool {
        let own = |binding: &Binding, _| binding.decode_profile.unwrap_or(binding.profile);
        self.pairs_apart(own, |one, other| one != other)
    }

    /// [`Self::decodes_apart`] of the decode profile a pair a canary took
    /// runs: whether two such bindings name one each, where one of the two
    /// names a canary. Two that name no canary hold no canary's pair: the
    /// decode profiles of their own are the other word's. `canarys` says
    /// of the binding at a place what a built binding does not hold:
    /// whether it names a canary, and the decode profile a canary's pair
    /// runs under it, which is its own where it names no canary. Under a
    /// document where none do, the first binding a model's requests can
    /// take names that profile for each of them
    /// ([`Engine::canary_decode`]). The engine is told behind its build
    /// ([`Engine::canary_decode_by_request`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn canary_decodes_apart<K: PartialEq>(
        &self,
        canarys: impl Fn(usize) -> (bool, K),
    ) -> bool {
        let apart = |one: &(bool, K), other: &(bool, K)| (one.0 || other.0) && one.1 != other.1;
        self.pairs_apart(|_, at| canarys(at), apart)
    }

    /// Whether two bindings of a plan of several sides that one request
    /// can be taken by ([`Self::share`]) are `apart` in what `named` reads
    /// of a binding and its place.
    #[cfg(feature = "in-process")]
    fn pairs_apart<K>(
        &self,
        named: impl Fn(&Binding, usize) -> K,
        apart: impl Fn(&K, &K) -> bool,
    ) -> bool {
        let stated = |at: usize| {
            let binding = &self.bindings[at];
            let pairs = matches!(binding.plan, Plan::PdPair | Plan::Epd { .. });
            pairs.then(|| named(binding, at))
        };
        (0..self.bindings.len()).any(|first| {
            let Some(own) = stated(first).filter(|_| self.asks(first)) else {
                return false;
            };
            // No binding behind `last` shares a request with this one.
            let last = self.reach(first).min(self.bindings.len() - 1);
            (first + 1..=last).any(|second| {
                let unlike = stated(second).is_some_and(|other| apart(&own, &other));
                unlike && self.share(first, second)
            })
        })
    }

    /// Whether one request of `phase` can be taken by the binding at
    /// `first` and by the one at `second`, a later place.
    pub(crate) fn share_at(&self, first: usize, second: usize, phase: Phase) -> bool {
        let (earlier, later) = (&self.bindings[first], &self.bindings[second]);
        self.asks(first)
            && earlier.shares_a_model(later)
            && earlier.covers(phase)
            && later.covers(phase)
            && self.takers.taker(first, phase) >= second
            && self.takers.taker(second, phase) >= second
    }

    /// [`Self::reach`] at every phase: the last place a binding of any
    /// plan can stand at and share a request with the one at `first`.
    pub(crate) fn reach_of_a_request(&self, first: usize) -> usize {
        let takers = PHASES.iter().map(|&phase| self.takers.taker(first, phase));
        takers.max().unwrap_or(usize::MAX)
    }

    /// Whether one request can be taken by the binding at `first` and by
    /// the one at `second`, a later place, whatever their plans: at any
    /// phase. A question a host asks of a model alone at each phase is
    /// held alike over two such bindings (a request's key sources:
    /// `AppliedSpec::key_sources_for`).
    pub(crate) fn share_a_request(&self, first: usize, second: usize) -> bool {
        let shared = |&phase: &Phase| self.share_at(first, second, phase);
        PHASES.iter().any(shared)
    }

    /// Whether a request that the binding at `first` does not take may be
    /// taken by no binding at all: at a phase that binding covers, no
    /// binding asks nothing, covers the phase and names every model of it
    /// ([`Takers::taker`]). A host that reads a fact at two ends, apart,
    /// holds what such a binding states to a request that no binding took.
    pub(crate) fn leaves_to_none(&self, first: usize) -> bool {
        let own = &self.bindings[first];
        let untaken =
            |&phase: &Phase| own.covers(phase) && self.takers.taker(first, phase) == usize::MAX;
        PHASES.iter().any(untaken)
    }

    /// The later of two bindings whose profiles read who holds a prompt
    /// by rows of their own for one model's requests: the first such pair
    /// in the document's order, by the place of its later binding. `None`
    /// where no two stand so. `named` holds, by a profile's place, what
    /// the rows of each profile that reads holders are named by.
    ///
    /// A host keeps one table of a list's holders. The first of a model's
    /// takers whose profile reads holders names it
    /// ([`Engine::asked_holders`]): by its cap, its ruling, its reading of
    /// the record and its test of a row. A request that another binding's
    /// profile decides reads the same table. So two bindings that share a
    /// request of a phase ([`Self::share_at`]) name there one such
    /// profile, or two that are named alike ([`HoldersNamed`]), or the
    /// validator refuses the document.
    ///
    /// A canary's profile counts for no model here. The engine takes a
    /// canary only where its profile decides over the rows named for its
    /// own binding's profile ([`Engine::decides_a_share`]), so it reads
    /// the table that profile is named by.
    ///
    /// A profile that no binding names counts for no model either. A
    /// request that names its profile ([`Engine::allow_override`]) is
    /// decided under the document written with that name on its binding.
    /// The validator asks that document this walk as it asks any: a name
    /// that would stand a second such profile for its model is one the
    /// binding cannot take.
    pub(crate) fn second_holders(&self, named: &[Option<HoldersNamed>]) -> Option<usize> {
        (0..self.bindings.len()).find(|&second| {
            let later = |&phase: &Phase| self.later_at(named, second, phase).is_some();
            PHASES.iter().any(later)
        })
    }

    /// The profile the binding at `second` names for `phase`, by its
    /// place, where it is the later of two that read who holds a prompt
    /// by rows of their own: a binding ahead that shares a request of the
    /// phase with it ([`Self::share_at`]) names another such profile, and
    /// the two are not named alike ([`HoldersNamed`]).
    fn later_at(&self, named: &[Option<HoldersNamed>], second: usize, phase: Phase) -> Option<u16> {
        // The profile the binding at `at` resolves `phase` to, by its
        // place, with its words: where it reads holders.
        let reads = |at: usize| {
            let index = profile_index(&self.bindings[at], phase)?;
            let by = named.get(usize::from(index))?.as_ref()?;
            Some((index, by))
        };
        let (other, as_named) = reads(second)?;
        // Two profiles at the phase, each reads holders, by rows of its own.
        let apart = |first: usize| {
            reads(first).is_some_and(|(own, by)| own != other && !by.alike(as_named))
        };
        let shared = |first: usize| apart(first) && self.share_at(first, second, phase);
        (0..second).any(shared).then_some(other)
    }

    /// The set of rows each profile reads, by the profile's place, for an
    /// engine whose host keeps a table of holders by the profile
    /// ([`Engine::rows_apart`]): zero for a profile that reads the table a
    /// list keeps by its model, and a set's number, from one, for each
    /// later profile of two that read rows of their own
    /// ([`Self::later_at`]). Later profiles that are named alike share a
    /// set.
    ///
    /// A profile left at zero reads the list's own table rightly. Each
    /// binding ahead of its own that shares a request with it names that
    /// profile, one named alike, or one that reads no holder. And the
    /// first of a model's bindings whose profile reads holders names the
    /// list's table ([`Engine::asked_holders`]).
    pub(crate) fn rows_apart(&self, named: &[Option<HoldersNamed>]) -> Vec<u16> {
        let mut sets = vec![0; named.len()];
        // The first profile of each set, by the set's place.
        let mut firsts: Vec<u16> = Vec::new();
        let words = |at: u16| named.get(usize::from(at)).and_then(Option::as_ref);
        for second in 0..self.bindings.len() {
            for &phase in &PHASES {
                let Some(later) = self.later_at(named, second, phase) else {
                    continue;
                };
                let alike = |first: &u16| {
                    let two = words(*first).zip(words(later));
                    *first == later || two.is_some_and(|(first, by)| first.alike(by))
                };
                let set = firsts.iter().position(alike).unwrap_or_else(|| {
                    firsts.push(later);
                    firsts.len() - 1
                });
                sets[usize::from(later)] = u16::try_from(set + 1).unwrap_or(u16::MAX);
            }
        }
        sets
    }

    /// The later, in the profiles' order, of two profiles that read a hash
    /// ring by two rules for one model's requests: the first such profile,
    /// by its place. `None` where no two stand so. `read` holds each
    /// profile's word by its place ([`RingRead`]). `counted` holds, for
    /// each binding, the profiles its requests can be decided or asked by
    /// beside its canary's ([`CountedRings`]): its own and its shadow's, or
    /// every profile where a request may name one
    /// ([`Engine::allow_override`]). `canary` holds the places of each
    /// binding's canary profiles.
    ///
    /// It is the rule of a host that states a request's places on a lent
    /// ring by what it asks of the request's model alone
    /// ([`Engine::asked_ring`]): the first profile that reads a ring among
    /// the bindings the model's requests can take. A request that another
    /// profile decides or asks is stated the same places there. So each
    /// two profiles that one binding's requests reach, or two bindings'
    /// that share a request ([`Self::share_a_request`]), read the ring
    /// alike ([`RingRead::alike`]), or the validator refuses the later
    /// one.
    ///
    /// Under a host whose requests state the deciding profile's places
    /// the walk refuses nothing. Its answer is the word the engine is told
    /// (`Engine::rings_by_request`): what makes a request then asks its
    /// ring profile of the request's own binding.
    ///
    /// A binding's canary profile is not held against the binding's own
    /// here. The canary's own check holds it to the place the binding's
    /// profile states, by the canary's path ([`Engine::decides_a_share`]).
    /// It is held against what another binding's requests reach.
    ///
    /// A profile that no binding reaches counts for no model. The
    /// validator refuses a second such profile by its own rule, ahead of
    /// this one.
    ///
    /// The walk asks two bindings at a time, as the checks above do, and
    /// never two profiles over the bindings. What a binding's requests
    /// reach is read down to the first two words among it
    /// ([`TwoWords`]), and a binding that lets a request name its profile
    /// reads the document's own two, found once. Two bindings are asked
    /// whether they share a request once at the most: where their words
    /// differ, and the later of the two profiles would stand ahead of the
    /// one found so far.
    pub(crate) fn second_ring(
        &self,
        read: &[Option<RingRead>],
        counted: &[CountedRings],
        canary: &[Vec<u16>],
    ) -> Option<u16> {
        // Each profile that reads a ring, in the profiles' order, with its
        // word as a number: the place of the first profile that reads the
        // ring alike, and its own place where none ahead does. `firsts`
        // holds the document's words, each once.
        let mut firsts: Vec<(u16, &RingRead)> = Vec::new();
        let mut ring: Vec<(u16, u16)> = Vec::new();
        for (at, word) in read.iter().enumerate() {
            let (Ok(place), Some(word)) = (u16::try_from(at), word) else {
                continue;
            };
            let known = firsts.iter().find(|(_, first)| word.alike(first));
            let number = known.map_or(place, |&(first, _)| first);
            if known.is_none() {
                firsts.push((place, word));
            }
            ring.push((place, number));
        }
        // The profiles at `places` that read a ring, each with its number.
        let numbered = |places: &[u16]| -> Vec<(u16, u16)> {
            let found = |place: &u16| ring.binary_search_by_key(place, |&(at, _)| at).ok();
            places.iter().filter_map(found).map(|at| ring[at]).collect()
        };
        // The document's own two words: what a binding whose request may
        // name any profile reaches, beside its canary's and with them.
        let every = TwoWords::in_order(&ring);
        let words = |at: usize, with_canary: bool| match counted.get(at) {
            Some(CountedRings::Every) => every,
            Some(CountedRings::Named(places)) => {
                let mut reached = numbered(places);
                let canary = canary.get(at).filter(|_| with_canary);
                reached.extend(numbered(canary.map_or(&[][..], Vec::as_slice)));
                TwoWords::of(reached)
            }
            None => TwoWords::default(),
        };
        let count = self.bindings.len();
        // Within one binding, beside its canary's: its second word.
        let own = (0..count).filter_map(|at| words(at, false).second);
        let mut later = own.map(|(place, _)| place).min();
        // Over two bindings that share a request, their canaries' among
        // what each reaches.
        let all: Vec<TwoWords> = (0..count).map(|at| words(at, true)).collect();
        let beside = |first: usize, second: usize| all[first].later_beside(&all[second]);
        for first in 0..count {
            let last = self.reach_of_a_request(first).min(count - 1);
            for second in first + 1..=last {
                let Some(found) = beside(first, second) else {
                    continue;
                };
                let ahead = later.is_none_or(|later| found < later);
                if ahead && self.share_a_request(first, second) {
                    later = Some(found);
                }
            }
        }
        later
    }
}

/// The first two words a list of profiles reads a hash ring by, in the
/// order of the profiles' places: each as the first of its places in the
/// list, with the word's number ([`BesideAPair::second_ring`]). The two
/// answer for the whole list: the later of two profiles of two words, in
/// one list or over two, stands among the first two words of each.
#[derive(Clone, Copy, Default)]
struct TwoWords {
    first: Option<(u16, u16)>,
    second: Option<(u16, u16)>,
}

impl TwoWords {
    /// Over `reached`, each a profile's place with its word's number.
    fn of(mut reached: Vec<(u16, u16)>) -> Self {
        reached.sort_unstable();
        Self::in_order(&reached)
    }

    /// [`Self::of`] over profiles in the order of their places.
    fn in_order(reached: &[(u16, u16)]) -> Self {
        let first = reached.first().copied();
        let other = |(_, word): (u16, u16)| reached.iter().copied().find(|&(_, own)| own != word);
        Self {
            first,
            second: first.and_then(other),
        }
    }

    /// The later of two profiles of two words, one of this list and one of
    /// `other`: of the pairs that stand so, the one whose later profile
    /// stands first. `None` where the two lists read by one word, or
    /// either holds no profile.
    fn later_beside(&self, other: &Self) -> Option<u16> {
        let ((own, word), (theirs, their_word)) = (self.first?, other.first?);
        if word != their_word {
            return Some(own.max(theirs));
        }
        // One first word in both: the second word of either stands beside
        // the other list's first.
        let mine = self.second.map(|(place, _)| place.max(theirs));
        let yours = other.second.map(|(place, _)| place.max(own));
        mine.into_iter().chain(yours).min()
    }
}

/// For each of a document's bindings and each phase, the binding that
/// takes its requests first ([`Self::taker`]): found once a binding and a
/// phase, and kept.
struct Takers<'a> {
    bindings: &'a [Binding],
    /// The places of the bindings that ask nothing, in the document's order.
    unasking: Vec<usize>,
    /// [`Self::taker`]'s answer for each binding at each phase, by the
    /// phase's slot, once it is asked.
    kept: Vec<[Cell<Option<usize>>; PHASES.len()]>,
}

impl<'a> Takers<'a> {
    /// The takers over `bindings`, where `asked` is what each asks of a
    /// request, place for place.
    fn over(bindings: &'a [Binding], asked: &[RequestMatch]) -> Self {
        let asks = |at: &usize| asked.get(*at).is_some_and(|asks| !asks.asks_nothing());
        Self {
            bindings,
            unasking: (0..bindings.len()).filter(|at| !asks(at)).collect(),
            kept: vec![Default::default(); bindings.len()],
        }
    }

    /// The place of the first binding that asks nothing, covers `phase`
    /// and names every model of the binding at `at`: it takes each request
    /// of the phase that binding would, so a binding behind it shares none
    /// of them. `usize::MAX` where no binding does. Found once and kept.
    fn taker(&self, at: usize, phase: Phase) -> usize {
        let kept = &self.kept[at][slot(phase)];
        if let Some(found) = kept.get() {
            return found;
        }
        let own = &self.bindings[at];
        let takes = |ahead: &&usize| {
            let ahead = &self.bindings[**ahead];
            ahead.covers(phase) && ahead.names_every_model_of(own)
        };
        let found = self.unasking.iter().find(takes).copied();
        let found = found.unwrap_or(usize::MAX);
        kept.set(Some(found));
        found
    }
}

/// What a host names the rows of a profile that reads who holds a prompt
/// by, said ahead of the engine's build: the words the engine keeps of the
/// profile once it is built ([`NamedBy`]), under the accounting time the
/// validator tells it ([`Engine::accounts_within`]), and whether the
/// validator marks the profile as one a key places
/// ([`Engine::places_by_key`]).
pub(crate) struct HoldersNamed {
    by: NamedBy,
    keyed: bool,
}

impl HoldersNamed {
    /// The words of `profile`, under the accounting time `within`, and
    /// under the key's mark where `keyed`.
    pub(crate) fn of(profile: &Profile, within: u32, keyed: bool) -> Self {
        let mut by = profile.named_by(RowTests::of(&profile.filters));
        by.accounting = within;
        Self { by, keyed }
    }

    /// Whether the two profiles are named the same rows of a list
    /// ([`NamedBy::names_as`]), are held to one test of a row under any
    /// cap, and stand under the key's mark both or neither.
    ///
    /// A host that holds a naming to its profile's test under any cap
    /// hands a request the first taker's test of a row
    /// ([`Engine::keeps_for`]), and that test answers nothing under the
    /// key's mark. With one of the three apart, a request the second
    /// profile decides would be named its holders by the first's filters.
    fn alike(&self, other: &Self) -> bool {
        self.by.names_as(&other.by)
            && self.by.held.same_test(other.by.held)
            && self.keyed == other.keyed
    }
}

/// How a profile reads a hash ring its request's caller lends, said ahead
/// of the engine's build: by a request's heads cut under one rule, the
/// engine's own word of it ([`HeadPlaces`]), or by the routing value's own
/// text ([`Scorer::places_by_key_text`](super::Scorer::places_by_key_text)).
///
/// A request states its places on the ring once, where it is made. Under
/// a host that states them by what is asked of the request's model alone,
/// the profiles one model's requests can be decided or asked by read the
/// ring alike ([`Self::alike`]), or the validator refuses the later of
/// two ([`BesideAPair::second_ring`]). Under a host whose requests state
/// the deciding profile's places two such profiles stand, and the engine
/// is told of them (`Engine::rings_by_request`). Two profiles on the
/// sides of one binding read alike under that host too.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RingRead {
    /// Every scorer of the profile that reads a ring places by heads cut
    /// by this one rule: its depth, and the view's boundaries.
    Heads(u32, Box<[u32]>),
    /// Every scorer of the profile that reads a ring places by the
    /// routing value's own text: one place, whichever profile reads it.
    Key,
    /// No one statement is the profile's: two rules of heads, a head's
    /// place beside the text's, or a ring read by another stage.
    Apart,
}

impl RingRead {
    /// The word of `profile`, a profile that reads a ring.
    pub(crate) fn of(profile: &Profile) -> Self {
        match HeadPlaces::of(profile) {
            HeadPlaces::Rule(depth, boundaries) => Self::Heads(depth, boundaries),
            HeadPlaces::Unread => Self::Apart,
            HeadPlaces::Apart => {
                let stages = profile.scorers.iter();
                let mut rings = stages.filter(|stage| stage.scorer.needs().ring);
                if rings.all(|stage| stage.scorer.places_by_key_text()) {
                    Self::Key
                } else {
                    Self::Apart
                }
            }
        }
    }

    /// Whether a request states one list of places for the two profiles:
    /// both cut its heads by one rule, or both read its key's own text.
    pub(crate) fn alike(&self, other: &Self) -> bool {
        *self != Self::Apart && self == other
    }
}

/// The profiles that read a ring among those one binding's requests can
/// be decided or asked by beside its canary's
/// ([`BesideAPair::second_ring`]).
pub(crate) enum CountedRings {
    /// The binding's own and its shadow's, by their places.
    Named(Vec<u16>),
    /// Every profile of the document: a request may name the one that
    /// decides it ([`Engine::allow_override`]).
    Every,
}

/// Which two of a document's bindings each take requests of one model
/// ([`Self::share`]), whatever their plans, and each at a phase of its
/// own.
///
/// A binding takes a request of a model it names at a phase it covers,
/// unless a binding ahead of it asks nothing, covers the phase and names
/// that model: such a binding takes each of those requests first. Two
/// bindings share a model's requests where their patterns share a model
/// and each takes a request of such a model. A binding ahead is counted
/// where it names every model of one of the two, as [`BesideAPair`] counts
/// it ([`Takers`]).
///
/// An admission keeps one order for each model, so a document's check
/// holds the bindings that share a model's requests to state an
/// admission's words alike. The check asks two bindings at a time.
pub(crate) struct OfOneModel<'a> {
    bindings: &'a [Binding],
    /// The binding that takes each binding's requests first.
    takers: Takers<'a>,
}

impl<'a> OfOneModel<'a> {
    /// The question over `bindings`, where `asked` is what each asks of a
    /// request, place for place.
    pub(crate) fn of(bindings: &'a [Binding], asked: &[RequestMatch]) -> Self {
        Self {
            bindings,
            takers: Takers::over(bindings, asked),
        }
    }

    /// Whether the binding at `first` and the one at `second`, a later
    /// place, each take a request of one model.
    pub(crate) fn share(&self, first: usize, second: usize) -> bool {
        self.bindings[first].shares_a_model(&self.bindings[second])
            && self.takes(first, first, second)
            && self.takes(second, first, second)
    }

    /// Whether the binding at `at`, one of the two at `first` and
    /// `second`, takes a request of a model the two share: at a phase it
    /// covers, no binding ahead of it takes every request of either's
    /// models.
    fn takes(&self, at: usize, first: usize, second: usize) -> bool {
        PHASES.into_iter().any(|phase| {
            self.bindings[at].covers(phase)
                && self.takers.taker(first, phase) >= at
                && self.takers.taker(second, phase) >= at
        })
    }
}

impl Engine {
    /// States what each binding asks of a request beside its model and its
    /// phase, in the document's order. The validator calls it for a
    /// document one of whose bindings states a request field. A host that
    /// builds its bindings itself has no door to the fields yet.
    ///
    /// The engine then finds a binding by the bindings' order alone
    /// ([`ByModel::asking`]), and what a phase's decisions read is widened:
    /// by the fact each field reads of a request, and by every binding that
    /// covers the phase, since one behind a pattern of every model can
    /// take a request now.
    pub(crate) fn match_requests(&mut self, asked: Vec<RequestMatch>) {
        debug_assert_eq!(asked.len(), self.bindings.len(), "one for each binding");
        if asked.iter().all(RequestMatch::asks_nothing) {
            return;
        }
        if asked.iter().any(|asks| asks.uncached.is_some()) {
            self.seat_flags |= super::ESTIMATES;
        }
        for phase in PHASES {
            let mut needs = self.phase_needs[slot(phase)];
            let mut keyed = self.keyed[slot(phase)];
            for (entry, asks) in self.bindings.iter().zip(&asked) {
                let binding = &entry.binding;
                if !binding.covers(phase) {
                    continue;
                }
                let Some(index) = profile_index(binding, phase) else {
                    continue;
                };
                let (own, marks) = self.place_reads(entry, index, phase);
                needs = needs.or(own).or(asks.needs());
                keyed |= binding.plan == Plan::Single
                    && (binding.sessions.is_some() || (own.ring && marks.owns()));
            }
            self.phase_needs[slot(phase)] = needs;
            self.keyed[slot(phase)] = keyed;
        }
        // A pair's other sides are decided under the binding its prefill
        // lookup resolves to: each side's slot holds them too. A pair's
        // decode profile that itself reads a ring is kept at its
        // binding's place, for the question of a lent ring
        // ([`Self::asked_ring`]).
        let mut decode_rings = vec![None; self.bindings.len()];
        let mut reads_one = false;
        for (at, (entry, asks)) in self.bindings.iter().zip(&asked).enumerate() {
            let binding = &entry.binding;
            let pairs = matches!(binding.plan, Plan::PdPair | Plan::Epd { .. });
            if !pairs || !binding.covers(Phase::Prefill) {
                continue;
            }
            for side in PAIR_SIDES {
                if let Some(index) = profile_index(binding, side) {
                    let (own, _) = self.place_reads(entry, index, side);
                    let profile = self.profile_needs.get(usize::from(index));
                    if side == Phase::Decode && profile.is_some_and(|needs| needs.ring) {
                        decode_rings[at] = Some(index);
                        reads_one = true;
                    }
                    let needs = &mut self.phase_needs[slot(side)];
                    *needs = needs.or(own).or(asks.needs());
                }
            }
        }
        self.needs = PHASES.iter().fold(self.needs, |all, &phase| {
            all.or(self.phase_needs[slot(phase)])
        });
        // The needs moved: a front's ready words on a row follow them.
        #[cfg(feature = "in-process")]
        self.rows_said(self.reads_report_age());
        // The list stays empty where no pair's decode profile reads a
        // ring: one test of its length then stands ahead of the walk.
        let decode_rings = if reads_one {
            decode_rings.into()
        } else {
            Box::default()
        };
        // A binding's match reads a band as cut to its tenant's highest.
        #[cfg(feature = "in-process")]
        let by_model = ByModel::asking(asked.into(), decode_rings, self.tenant_bands.clone());
        #[cfg(not(feature = "in-process"))]
        let by_model = ByModel::asking(asked.into(), decode_rings);
        self.by_model = Some(Box::new(by_model));
    }

    /// Says that two bindings of a plan of several sides that one request
    /// can be taken by name a decode profile each
    /// ([`BesideAPair::decodes_apart`]). The validator calls it behind
    /// [`Self::match_requests`], which made the table this word is kept
    /// in. A binding that asks a fact of a request then answers no decode
    /// profile for its model
    /// ([`ByModel::first_decoding`]): the profile that picked a pair's
    /// decode side is asked of the pair's request
    /// ([`Self::decode_profile_by`]). An engine it is not called on
    /// answers for a model by the first binding the model's requests can
    /// take ([`Self::decode_profile_of`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn decode_by_request(&mut self) {
        debug_assert!(self.matches_requests(), "told what its bindings ask");
        if let Some(by_model) = self.by_model.as_deref_mut() {
            by_model.decode_by_request();
        }
    }

    /// Says that two such bindings name a decode profile each for a pair
    /// a canary took ([`BesideAPair::canary_decodes_apart`]). The
    /// validator calls it behind [`Self::match_requests`], as it calls
    /// [`Self::decode_by_request`]. A binding that asks a fact of a
    /// request then answers no such profile for its model
    /// ([`Self::canary_decode`]): it is asked of the pair's request
    /// ([`Self::canary_decode_by`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn canary_decode_by_request(&mut self) {
        debug_assert!(self.matches_requests(), "told what its bindings ask");
        if let Some(by_model) = self.by_model.as_deref_mut() {
            by_model.canary_decode_by_request();
        }
    }

    /// Says that the profiles of two bindings one model's requests can
    /// take read a hash ring by two rules ([`BesideAPair::second_ring`]).
    /// The validator calls it behind [`Self::match_requests`], as it calls
    /// [`Self::decode_by_request`], under a host whose requests state the
    /// places of the profile that decides them. What makes such a request
    /// then asks its place on a lent ring of the request's own binding
    /// ([`Self::asked_ring_of`]). An engine it is not called on answers
    /// for a model by its first profile that reads a ring
    /// ([`Self::asked_ring`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn rings_by_request(&mut self) {
        debug_assert!(self.matches_requests(), "told what its bindings ask");
        self.asks_ring_by_request = true;
    }

    /// What a decision of `phase` under `entry` reads, whose profile for
    /// the phase stands at `index`: the needs of its live and shadow
    /// stages and of its sessions rule, and the profile's marks.
    fn place_reads(&self, entry: &Entry, index: u16, phase: Phase) -> (Needs, Marks) {
        let at = usize::from(index);
        let own = self.profile_needs.get(at).copied().unwrap_or_default();
        let needs = own
            .or(self.shadow_needs(&entry.binding, phase))
            .or(super::session_needs(&entry.binding, phase));
        (needs, self.marks.get(at).copied().unwrap_or_default())
    }

    /// The binding a request resolves to, beside what the build derived
    /// from it: the first that names the request's model and `phase` and
    /// whose every request field holds for `facts`. `phase` is the phase
    /// asked, which a pair's lookup states apart from the request's own.
    ///
    /// Under a document that states no request field it is the lookup of
    /// a model alone ([`Self::entry`]), instruction for instruction: the
    /// walk, or the table's own answer.
    #[inline(always)]
    pub(super) fn entry_of(&self, facts: &RequestFacts<'_>, phase: Phase) -> Option<&Entry> {
        match &self.by_model {
            Some(by_model) => by_model.entry_of(&self.bindings, facts, phase),
            None => {
                let mut bindings = self.bindings.iter();
                bindings.find(|entry| entry.binding.matches_as(&entry.glob, facts.model, phase))
            }
        }
    }

    /// The place a lent word states where no binding takes a request's
    /// facts: the one past the engine's last binding. The lookup's miss
    /// is an answer too, and a decision that is lent it runs no lookup
    /// to find it again.
    ///
    /// No type states the convention, so it has one maker and one
    /// reader. The table's arm of [`Self::lend_of`] alone states this
    /// place, by this function. [`Self::resolve_lent`] alone reads a
    /// lent place that may be this one, and reads it by `get`: this one
    /// names no binding there, and the decision is declined by the
    /// binding, as behind its own lookup's miss. A pair's pass states its
    /// word for a binding alone (`Engine::pair_labels_lent`): the reader
    /// of the prefill's word meets a binding's place and no other
    /// ([`Self::prefill_entry_of`]). Nothing indexes by a lent place.
    #[inline(always)]
    fn place_of_no_binding(&self) -> usize {
        self.bindings.len()
    }

    /// The binding the request of `facts` resolves to at `phase`
    /// ([`Self::entry_of`]), and the place to lend its decision where the
    /// engine holds a table of its bindings ([`ByModel`]), as it does
    /// under every document that states a request field. `phase` is the
    /// request's own for a single request, and the prefill's for a pair
    /// and an encode request. That place is the binding's, or the one
    /// past the last binding where none takes the facts
    /// ([`Self::place_of_no_binding`]): under a table the lookup lends
    /// its answer in every case.
    ///
    /// The labels' road states that place for the decision it makes next
    /// ([`Self::lend_binding`]): the decision is spared the table's
    /// lookup, and the bindings' walk behind a miss. Under a document the
    /// engine walks there is no place to state: the walk of a few bindings
    /// is the whole lookup, and nothing reads a word there.
    ///
    /// The ask of a place ahead of a request reads the binding and hands
    /// the place on (`Engine::drawn_profile_of`): that function holds
    /// this lookup, so no frame stands between it and the table, and the
    /// decision its call asks behind it is lent what it found.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(super) fn lend_of(
        &self,
        facts: &RequestFacts<'_>,
        phase: Phase,
    ) -> (Option<&Entry>, Option<usize>) {
        // The lookup's own branch says whether there is a place to state:
        // no test stands behind it.
        match &self.by_model {
            Some(by_model) => {
                let at = by_model.find_of(&self.bindings, facts, phase);
                let lent = at.unwrap_or_else(|| self.place_of_no_binding());
                (at.and_then(|at| self.bindings.get(at)), Some(lent))
            }
            None => {
                let mut bindings = self.bindings.iter();
                let named =
                    |entry: &&Entry| entry.binding.matches_as(&entry.glob, facts.model, phase);
                (bindings.find(named), None)
            }
        }
    }

    /// [`Self::resolve_of`] at the request's own phase, for a decision the
    /// labels' road or its call's ask ahead may have lent its binding
    /// (`Engine::lend_binding`): the binding is taken by the place the
    /// calling thread's word states, and no lookup runs. The place is
    /// read by `get`: the one past the last binding names none
    /// ([`Self::place_of_no_binding`]), and the decision is declined by
    /// the binding, as behind a lookup that finds none. Every other
    /// request's binding is found as [`Self::resolve_of`] finds it.
    ///
    /// The word is read under the engine's table of its bindings
    /// ([`ByModel`]), where the lookup branches already, and nowhere else:
    /// no place is stated under a document the engine walks, and its
    /// lookup there is the walk, instruction for instruction. A build that
    /// holds no engine over worker lists states no word, and its lookup
    /// reads none.
    ///
    /// The word stands for the very facts it was stated for, under the
    /// engine that stated it (`Engine::lent_place`). A debug build holds
    /// the place it states to the lookup's own answer for those facts in
    /// the word's form, a miss included.
    #[inline(always)]
    pub(super) fn resolve_lent(&self, facts: &RequestFacts<'_>) -> Option<(&Entry, u16, &Profile)> {
        let phase = facts.phase;
        // The lookup of `entry_of`, arm for arm, with the word's read in
        // the table's arm alone.
        let entry = match &self.by_model {
            Some(by_model) => {
                #[cfg(feature = "in-process")]
                let lent = self.lent_place(facts);
                #[cfg(not(feature = "in-process"))]
                let lent = None::<usize>;
                match lent {
                    Some(at) => {
                        debug_assert_eq!(
                            by_model
                                .find_of(&self.bindings, facts, phase)
                                .unwrap_or_else(|| self.place_of_no_binding()),
                            at,
                            "a request is lent what its own lookup answers"
                        );
                        #[cfg(all(test, feature = "in-process"))]
                        super::binding_labels::resolved(true);
                        self.bindings.get(at)?
                    }
                    None => {
                        #[cfg(all(test, feature = "in-process"))]
                        super::binding_labels::resolved(false);
                        by_model.entry_of(&self.bindings, facts, phase)?
                    }
                }
            }
            None => {
                let mut bindings = self.bindings.iter();
                bindings.find(|entry| entry.binding.matches_as(&entry.glob, facts.model, phase))?
            }
        };
        let index = profile_index(&entry.binding, phase)?;
        let profile = self.profiles.get(usize::from(index))?;
        Some((entry, index, profile))
    }

    /// The binding the request of `facts` takes at its prefill
    /// ([`Self::entry_of`] at that phase), as a pair's decision and an
    /// encode request's pass find theirs, for a decision its pass may have
    /// lent its binding (`Engine::lend_binding`). The pass of a pair or of
    /// an encode request whose model a labelled binding can take finds the
    /// request's binding ahead of the labels' road
    /// (`Engine::pair_labels_lent`): the decisions behind it take the
    /// binding by the place the calling thread's word states, and no
    /// lookup runs. The word spares the lookups of the calls that come
    /// here, and of no other. A call ahead of that road finds no word and
    /// looks the binding up: the pass's test of whether its rows rest is
    /// one, where a document's bindings differ in that word
    /// (`Engine::rows_stand_under`). A pair's side shadows look nothing
    /// up: they read the place the pair's decision kept
    /// (`Engine::shadow_found`).
    ///
    /// The word is read under the engine's table of its bindings, as a
    /// single request's is ([`Self::resolve_lent`]), and under a document
    /// that holds a binding to labels alone: no pass states one under any
    /// other, whose requests pay the one test of the document's flag. The
    /// word read is one of the prefill's lookup (`Engine::lent_prefill`),
    /// whatever phase the facts state: a decode decided again runs over a
    /// copy of its request's facts at the decode phase, which its pass
    /// lends the word on. A debug build holds the place the word states to
    /// the one the lookup finds.
    #[inline(always)]
    pub(super) fn prefill_entry_of(&self, facts: &RequestFacts<'_>) -> Option<&Entry> {
        let phase = Phase::Prefill;
        match &self.by_model {
            Some(by_model) => {
                #[cfg(feature = "in-process")]
                let lent = if self.holds_labels() {
                    let lent = self.lent_prefill(facts);
                    #[cfg(test)]
                    super::binding_labels::resolved(lent.is_some());
                    lent
                } else {
                    None
                };
                #[cfg(not(feature = "in-process"))]
                let lent = None::<usize>;
                match lent {
                    Some(at) => {
                        debug_assert_eq!(
                            by_model.find_of(&self.bindings, facts, phase),
                            Some(at),
                            "a pair is lent the binding its own lookup finds"
                        );
                        self.bindings.get(at)
                    }
                    None => by_model.entry_of(&self.bindings, facts, phase),
                }
            }
            None => {
                let mut bindings = self.bindings.iter();
                bindings.find(|entry| entry.binding.matches_as(&entry.glob, facts.model, phase))
            }
        }
    }

    /// Whether the request of `facts` resolves to a binding of the plan
    /// `epd`, by its prefill's lookup ([`Self::entry_of`]). An encode
    /// request's decision makes that lookup, and declines a request of
    /// any other binding under the binding's name. No word that a pass
    /// lent is read: the ask that calls here stands ahead of its
    /// request's pass.
    #[cfg(feature = "in-process")]
    pub(crate) fn binds_epd(&self, facts: &RequestFacts<'_>) -> bool {
        let entry = self.entry_of(facts, Phase::Prefill);
        entry.is_some_and(|entry| matches!(entry.binding.plan, Plan::Epd { .. }))
    }

    /// The first binding a request of `model` can take at `phase`: the
    /// model's own binding where one takes its every request
    /// ([`Self::entry`]), and else the first that names the model and the
    /// phase, which asks a fact of the request. It answers a question of a
    /// model alone where every binding the model's requests can take
    /// answers it alike. A document's check holds a model's pair bindings
    /// to that: one plan and one word for a pool the overload veto empties.
    /// Their prefill profiles differ, their decode and encode profiles and
    /// their labels may, and their sessions rules may: no question of any
    /// of them is answered here ahead of a request.
    ///
    /// Under a document that states no request field it is the lookup of
    /// a model alone, instruction for instruction, as [`Self::entry_of`]
    /// is.
    pub(super) fn first_taker(&self, model: &str, phase: Phase) -> Option<&Entry> {
        match &self.by_model {
            Some(by_model) => by_model.first_taker(&self.bindings, model, phase),
            None => {
                let mut bindings = self.bindings.iter();
                bindings.find(|entry| entry.binding.matches_as(&entry.glob, model, phase))
            }
        }
    }

    /// [`Self::first_taker`] at a pair's prefill, for the question of the
    /// model's decode profile alone ([`Self::decode_profile_of`]). It
    /// answers as that lookup does under every document but one the engine
    /// was told of ([`Self::decode_by_request`]): there a table's miss
    /// answers for no binding that asks a fact of a request
    /// ([`ByModel::first_decoding`]). A lookup that finds its binding runs
    /// what [`Self::first_taker`] runs, and so does a miss under any other
    /// document.
    ///
    /// Under `CANARYS` the question is of the profile a pair a canary took
    /// runs ([`Self::canary_decode`]), and the document the engine was told
    /// of is that question's own ([`Self::canary_decode_by_request`]).
    ///
    /// Out of line: each form's one caller is a pair's label, whose code a
    /// pair's call holds. A walk drawn into that call would put the label's
    /// code out of it.
    #[inline(never)]
    #[cfg(feature = "in-process")]
    pub(super) fn first_decoder<const CANARYS: bool>(&self, model: &str) -> Option<&Entry> {
        match &self.by_model {
            Some(by_model) => by_model.first_decoder::<CANARYS>(&self.bindings, model),
            None => {
                let mut bindings = self.bindings.iter();
                bindings.find(|entry| entry.binding.matches_as(&entry.glob, model, Phase::Prefill))
            }
        }
    }

    /// [`Self::resolve`] by a request: the binding it resolves to
    /// ([`Self::entry_of`]), with its profile for `phase`.
    #[inline(always)]
    pub(super) fn resolve_of(
        &self,
        facts: &RequestFacts<'_>,
        phase: Phase,
    ) -> Option<(&Entry, u16, &Profile)> {
        let entry = self.entry_of(facts, phase)?;
        let index = profile_index(&entry.binding, phase)?;
        let profile = self.profiles.get(usize::from(index))?;
        Some((entry, index, profile))
    }

    /// [`Self::resolve_of`] with the place of the binding in this
    /// generation, for the entry that keeps the place for the request's
    /// shadow: one lookup answers both ([`Self::binding_position_of`]).
    #[inline(always)]
    pub(super) fn resolve_placed_of(
        &self,
        facts: &RequestFacts<'_>,
        phase: Phase,
    ) -> Option<(Option<u32>, &Entry, u16, &Profile)> {
        let at = self.binding_position_of(facts, phase)?;
        let entry = self.bindings.get(at as usize)?;
        let index = profile_index(&entry.binding, phase)?;
        let profile = self.profiles.get(usize::from(index))?;
        Some((Some(at), entry, index, profile))
    }

    /// [`Self::binding_position`] by a request: the position in this
    /// generation of the binding the request of `facts` resolves to at
    /// `phase` ([`Self::entry_of`]). It reads of `facts` what a binding's
    /// match reads and no key, so a host asks it ahead of a request's keys
    /// (`AppliedSpec::key_sources_of`).
    pub(crate) fn binding_position_of(
        &self,
        facts: &RequestFacts<'_>,
        phase: Phase,
    ) -> Option<u32> {
        let at = match &self.by_model {
            Some(by_model) => by_model.find_of(&self.bindings, facts, phase),
            None => self.walked(facts.model, phase),
        };
        at.and_then(|at| u32::try_from(at).ok())
    }

    /// The bindings a request of `model` can take at `phase`, each with
    /// what it asks of a request: those that name the model and the phase,
    /// from the first to the first that asks nothing. None under a
    /// document that states no request field, and for a model no binding
    /// names.
    pub(super) fn takers<'a, 'm>(
        &'a self,
        model: &'m str,
        phase: Phase,
    ) -> impl Iterator<Item = (&'a Entry, Option<&'a RequestMatch>)> + 'm
    where
        'a: 'm,
    {
        let placed = self.takers_placed(model, phase);
        placed.map(|(_, entry, asks)| (entry, asks))
    }

    /// The places of [`Self::takers`] in this generation, in the
    /// document's order: a question a binding's place answers is asked of
    /// each (`AppliedSpec::key_sources_for`).
    pub(crate) fn taker_places<'m>(
        &'m self,
        model: &'m str,
        phase: Phase,
    ) -> impl Iterator<Item = usize> + 'm {
        self.takers_placed(model, phase).map(|(at, ..)| at)
    }

    /// [`Self::takers`], each with its place.
    fn takers_placed<'a, 'm>(
        &'a self,
        model: &'m str,
        phase: Phase,
    ) -> impl Iterator<Item = (usize, &'a Entry, Option<&'a RequestMatch>)> + 'm
    where
        'a: 'm,
    {
        let asked = self.by_model.as_deref();
        let asked = asked.filter(|table| table.asks_requests());
        // Whether the walk goes on: behind a binding that asks nothing no
        // other takes a request.
        let mut open = asked.is_some();
        let named = self.bindings.iter().enumerate();
        named
            .filter(move |(_, entry)| entry.binding.matches_as(&entry.glob, model, phase))
            .map(move |(at, entry)| (at, entry, asked.and_then(|table| table.asks(at))))
            .take_while(move |(.., asks)| {
                let taken = open;
                open = asks.is_some();
                taken
            })
    }

    /// Whether a binding places the request a host's route makes of
    /// `model` at `phase`: a binding that such a request can take states
    /// a plan with a side for it
    /// ([`Plan::places`](super::Plan::places)). False where no binding
    /// names the model for the phase.
    ///
    /// The first binding such a request can take answers where its plan
    /// has the side ([`Self::first_taker`]). Where it has none and the
    /// document states a request field, the bindings behind it are asked
    /// too ([`Self::takers`]): one may take a request that the first's
    /// fields do not hold for, and no check of a document holds a model's
    /// bindings to one plan at the single phase. A document that states
    /// no request field is not walked: its first binding takes every
    /// request.
    #[cfg(feature = "in-process")]
    pub(crate) fn plan_places(&self, model: &str, phase: Phase) -> bool {
        let Some(first) = self.first_taker(model, phase) else {
            return false;
        };
        if first.binding.plan.places(phase) {
            return true;
        }
        let mut takers = self.takers(model, phase);
        self.matches_requests() && takers.any(|(entry, _)| entry.binding.plan.places(phase))
    }

    /// What the decisions of `phase` for `model` read where no one binding
    /// answers for the model ([`Self::reads_for`]'s miss): the union over
    /// the bindings a request of the model can take ([`Self::takers`]),
    /// each one's stages, shadow, canary and sessions rule, with the fact
    /// each request field reads. The marks are their union too: a host
    /// that writes its rows for one of them writes them for each, and a
    /// canary's word of a stage that may refuse by a report of leases is
    /// one of them ([`Self::with_canary_reads`]). Nothing under a document
    /// that states no request field, and for a model no binding names.
    ///
    /// Where one of those bindings lets a request name its profile
    /// ([`Self::allow_override`]), the answer holds every profile's needs
    /// and marks, as the answer for one such binding does
    /// ([`Self::reads_for`]): a request of the model that names a profile
    /// reads what that profile reads.
    ///
    /// `shadowed` says the marks carry the scope of each binding's shadow
    /// profile too, as the answer for one binding does
    /// ([`Self::with_shadow_scope`]): a shadow reads the rows its live
    /// decision read, so a host writes them for the two.
    #[cold]
    #[inline(never)]
    pub(super) fn asked_reads(&self, model: &str, phase: Phase, shadowed: bool) -> (Needs, Marks) {
        let mut reads = (Needs::default(), Marks::default());
        let mut named = false;
        for (entry, asks) in self.takers(model, phase) {
            if let Some(index) = profile_index(&entry.binding, phase) {
                let (needs, marks) = self.place_reads(entry, index, phase);
                let marks = if shadowed {
                    self.with_shadow_scope(&entry.binding, phase, marks)
                } else {
                    marks
                };
                let own = (needs, marks);
                let (needs, marks) = self.with_canary_reads(entry.canary.as_ref(), phase, own);
                let asked = asks.map_or(Needs::NONE, RequestMatch::needs);
                reads = (reads.0.or(needs).or(asked), Marks(reads.1 .0 | marks.0));
                named |= entry.override_allowed;
            }
        }
        if named {
            self.with_every_profile(reads)
        } else {
            reads
        }
    }

    /// What a model's pair bindings hold for `side` where no one binding
    /// answers for the model ([`Self::pair_side`]'s miss): the union over
    /// the pair bindings a request of the model can take at its prefill
    /// ([`Self::takers`]), each one's answer as one binding gives it
    /// ([`Self::pair_side_of`]). The marks are their union too, as a
    /// phase's own are ([`Self::asked_reads`]). A request's facts choose
    /// among those bindings, and each may name a decode profile of its
    /// own, and under `epd` an encode profile of its own. Nothing under a
    /// document that states no request field, and for a model no binding
    /// names.
    #[cold]
    #[inline(never)]
    pub(super) fn asked_pair_side<const SHADOWED: bool>(
        &self,
        model: &str,
        side: Phase,
    ) -> (Needs, Marks) {
        let mut reads = (Needs::default(), Marks::default());
        for (entry, _) in self.takers(model, Phase::Prefill) {
            if let Some((needs, marks)) = self.pair_side_of::<SHADOWED>(entry, side) {
                reads = (reads.0.or(needs), Marks(reads.1 .0 | marks.0));
            }
        }
        reads
    }

    /// The binding whose decode profile labels a pair's decode side where
    /// no one binding answers for the model
    /// ([`Self::decode_profile_by`]): the binding the request of `facts`
    /// takes at its prefill ([`Self::entry_of`]), which decided the pair.
    /// Where none takes it, the first binding the model's requests can
    /// take ([`Self::first_taker`]), as a decode decided again runs
    /// under.
    #[cold]
    #[inline(never)]
    #[cfg(feature = "in-process")]
    pub(super) fn asked_decode_binding(&self, facts: &RequestFacts<'_>) -> Option<&Entry> {
        self.entry_of(facts, Phase::Prefill)
            .or_else(|| self.first_taker(facts.model, Phase::Prefill))
    }

    /// The place the holders' questions asked of a model alone answer for,
    /// where no one binding takes the model's every request
    /// ([`Self::holders`]'s miss): the first of the bindings a request of
    /// `model` can take at `phase` whose profile reads who holds a prompt.
    /// The validator leaves a model's requests one such profile, or
    /// several that are named alike ([`BesideAPair::second_holders`]): the
    /// answer names the rows of each, whichever binding names it first.
    /// `None` where none of them reads holders, under a document that
    /// states no request field, and for a model no binding names.
    #[cold]
    #[inline(never)]
    pub(super) fn asked_holders(
        &self,
        model: &str,
        phase: Phase,
    ) -> Option<(&Entry, u16, &Profile)> {
        for (entry, _) in self.takers(model, phase) {
            if let Some(index) = profile_index(&entry.binding, phase) {
                let needs = self.profile_needs.get(usize::from(index));
                if needs.is_some_and(|needs| needs.affinity) {
                    return Some((entry, index, self.profiles.get(usize::from(index))?));
                }
            }
        }
        None
    }

    /// The profiles a request of `phase` for `model` is placed by on a
    /// lent ring where no one binding takes the model's every request
    /// ([`Self::ring_profiles`]'s miss): the first profile that reads a
    /// ring among the bindings a request of the model can take
    /// ([`Self::takers`]), a pair's decode profile among them where the
    /// pair is asked at its prefill. The validator holds the two sides of
    /// one binding to read a ring alike ([`BesideAPair::second_ring`]):
    /// whichever side names the first, it is the one answer, and no decode
    /// profile stands beside it. One list of places is then both sides' of
    /// a pair. It is the model's answer and no request's own. Under a host
    /// that states a request's places by it, the validator holds every
    /// profile the model's requests can be decided or asked by to read a
    /// ring alike: a request another of those bindings takes is stated the
    /// same places, and its profile reads them by the same word or reads
    /// none. A host whose requests state the deciding profile's places
    /// asks by the request, where two of those bindings read by two rules
    /// (`Self::asked_ring_of`, in a build with the engine over worker
    /// lists). Neither profile where none of those bindings reads a ring,
    /// under a document that states no request field, and for a model no
    /// binding names.
    ///
    /// A pair's decode profile is read only under a document where one
    /// reads a ring, by the words of the document's build
    /// ([`Self::match_requests`]): a request under any other document
    /// pays one test for it, ahead of the walk. Under such a document
    /// each binding the walk asks pays one test of its own word: the
    /// build read the binding's decode profile, and the walk reads none.
    #[cold]
    #[inline(never)]
    pub(super) fn asked_ring(&self, model: &str, phase: Phase) -> super::RingProfiles {
        // Under a document that states no request field the miss is a
        // model no binding names: it pays this one test, and no binding
        // is walked for it.
        if !self.matches_requests() {
            return (None, None);
        }
        // A pair asked at its prefill is placed by its decode profile too,
        // where the document's build found one that reads a ring: the
        // build kept that profile at its binding's place. Under any other
        // document the list is empty, and this one test stands ahead of
        // the walk of the bindings' own profiles.
        let decodes = self.decode_rings(phase);
        let found = if decodes.is_empty() {
            let mut takers = self.takers(model, phase);
            takers.find_map(|(entry, _)| self.ring_profile_at(entry, phase, || None))
        } else {
            let mut takers = self.takers_placed(model, phase);
            takers.find_map(|(at, entry, _)| {
                self.ring_profile_at(entry, phase, || *decodes.get(at)?)
            })
        };
        (found.map(usize::from), None)
    }

    /// The decode profiles the document's build kept at their bindings'
    /// places ([`Self::match_requests`]), for a question asked at `phase`:
    /// a pair is placed by its decode profile where it is asked at its
    /// prefill, so the list is empty at every other phase. It is empty
    /// too where no pair's decode profile reads a ring, and under a
    /// document that states no request field.
    #[inline(always)]
    fn decode_rings(&self, phase: Phase) -> &[Option<u16>] {
        match self.by_model.as_deref() {
            Some(table) if phase == Phase::Prefill => &table.decode_rings,
            _ => &[],
        }
    }

    /// The profile a request under `entry` is placed by on a lent ring at
    /// `phase`: the binding's own where that reads a ring, else its pair's
    /// decode profile that reads one, which `decode` answers by the word
    /// the build kept at the binding's place. It is one binding's rule,
    /// for the model's answer ([`Self::asked_ring`]) and for a request's
    /// own (`Self::asked_ring_of`, in a build with the engine over worker
    /// lists): the two answers cannot part. Built into each caller, so a
    /// walk that reads no decode profile holds no test of it.
    #[inline(always)]
    fn ring_profile_at(
        &self,
        entry: &Entry,
        phase: Phase,
        decode: impl FnOnce() -> Option<u16>,
    ) -> Option<u16> {
        let reads = |index: &u16| {
            let needs = self.profile_needs.get(usize::from(*index));
            needs.is_some_and(|needs| needs.ring)
        };
        let own = profile_index(&entry.binding, phase).filter(reads);
        own.or_else(decode)
    }

    /// [`Self::asked_ring`] for one request, whose match facts are `facts`,
    /// under a host whose requests state the places of the profile that
    /// decides them, where the engine was told that two bindings one
    /// model's requests can take read a ring by two rules
    /// ([`Self::rings_by_request`]). The answer is the request's own
    /// binding's: its profile where that reads a ring, or its pair's decode
    /// profile. It is the one profile the model's answer names, and no
    /// decode profile stands beside it there either. The validator holds
    /// the sides of one binding to read a ring alike there, so one list of
    /// places is still both sides' of a pair. A request whose binding reads
    /// no ring is stated no place: under the model's answer it would be
    /// stated another binding's.
    ///
    /// A request no binding takes is answered as its model is. A pair's
    /// decode decided again runs under the first of the model's pair
    /// bindings where none takes its call's request, and that binding is
    /// the first the model's answer reads.
    ///
    /// It is asked on the miss of the model's lookup under that word alone
    /// ([`Self::ring_profiles_by`]), with the facts its
    /// caller states there: a request of any other document pays no find
    /// of its binding ahead of its making. Cold and out of line: what
    /// makes a request holds none of this in its own frame.
    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    pub(crate) fn asked_ring_of(&self, facts: &RequestFacts<'_>, phase: Phase) -> Option<usize> {
        // The engine holds its table under this word, so the lookup
        // states the binding's place: the decode profile the build kept
        // there is read by it.
        let (Some(entry), Some(at)) = self.lend_of(facts, phase) else {
            return self.asked_ring(facts.model, phase).0;
        };
        let decodes = self.decode_rings(phase);
        let found = self.ring_profile_at(entry, phase, || *decodes.get(at)?);
        found.map(usize::from)
    }

    /// Whether the request of `facts` is named who holds its prompt, under
    /// a document a binding of which matches by a fact of the request: a
    /// binding of the request's phase reads the holders, and the profile
    /// the request resolves to reads them by its own stages
    /// ([`Self::profile_reads_affinity`] by a request). A model's requests
    /// are decided by more profiles than one there: a request whose profile
    /// reads none is named no holder, and nothing is kept of where its
    /// prompt went. The answer is the word of the request's rows
    /// ([`Self::resolves_to_holders`]): zero where it is named none, and
    /// where no binding takes the request.
    ///
    /// A host asks it of a request whose list keeps the word of such a
    /// model ([`Self::BY_REQUEST`]), ahead of the lookup that names
    /// holders, and that lookup's own entry asks it for a caller that
    /// brings its whole decision. Cold and out of line: a request under a
    /// document that states no request field never comes here.
    #[cfg_attr(
        not(any(test, feature = "in-process")),
        expect(
            dead_code,
            reason = "the engine over worker lists asks it of a request whose list keeps the word of such a model"
        )
    )]
    #[cold]
    #[inline(never)]
    pub(crate) fn names_holders(&self, facts: &RequestFacts<'_>) -> u16 {
        if self.phase_needs[slot(facts.phase)].affinity {
            self.resolves_to_holders(facts)
        } else {
            0
        }
    }

    /// [`Self::names_holders`] for a request whose list keeps the word of
    /// a model named its holders by the request ([`Self::BY_REQUEST`]).
    /// That word says a binding of the phase reads the holders, so the
    /// profile the request resolves to is all that is asked. Cold and out
    /// of line, as [`Self::names_holders`] is.
    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    pub(crate) fn reads_holders_itself(&self, facts: &RequestFacts<'_>) -> u16 {
        debug_assert!(
            self.phase_needs[slot(facts.phase)].affinity,
            "the list's word says a binding of the phase reads holders"
        );
        self.resolves_to_holders(facts)
    }

    /// The rows the request of `facts` is named its holders from, by the
    /// profile it resolves to: `0` where that profile reads no holder by
    /// its own stages, and where no binding takes the request; `1` for
    /// the table a host keeps of a list by its model; above it a set of
    /// rows of the profile's own ([`Self::rows_apart`]).
    #[inline(always)]
    fn resolves_to_holders(&self, facts: &RequestFacts<'_>) -> u16 {
        self.resolve_of(facts, facts.phase)
            .map_or(0, |(_, index, _)| self.rows_word[usize::from(index)])
    }

    /// The binding that names `model` and `phase` first, with its place,
    /// where it asks a request field: the place no pick alone decides
    /// ([`Self::place_for`]'s miss). `None` under a document that states no
    /// request field, and for a model no binding names.
    #[cold]
    #[inline(never)]
    pub(super) fn asking_first(&self, model: &str, phase: Phase) -> Option<&Entry> {
        let by_model = self.by_model.as_deref()?;
        let at = first(&self.bindings, model, phase)?;
        by_model.asks(at)?;
        self.bindings.get(at)
    }

    /// The word of a list whose model's requests are named their holders
    /// by the request ([`Self::list_word_at`]), in its shadow word's
    /// place: no binding stands at its position, and it names no shadow.
    #[cfg(feature = "in-process")]
    pub(crate) const BY_REQUEST: (u32, super::ShadowRows) = (u32::MAX, super::ShadowRows::Unnamed);

    /// The word of a list whose model's requests ask their binding's canary
    /// by the request, in its shadow word's place: a binding the model's
    /// requests can take names a canary, and no one binding takes them
    /// all. A request's binding is found where it is decided, and its
    /// canary takes the request there or leaves it
    /// ([`Self::decide_by_request`]). Such a request is named its holders
    /// by its own word too ([`Self::names_holders`]). The word stands one
    /// under [`Self::BY_REQUEST`]: a host tells both from a binding's
    /// position by one test.
    #[cfg(feature = "in-process")]
    pub(crate) const SECOND_BY_REQUEST: (u32, super::ShadowRows) =
        (u32::MAX - 1, super::ShadowRows::Unnamed);

    /// The word of a list whose model's requests ask their binding's shadow
    /// by the request, in its shadow word's place: a binding of one profile
    /// that the model's requests can take names a shadow, and no one
    /// binding takes them all. A request's binding is found once, where it
    /// is decided, and its canary takes the request there or leaves it
    /// ([`Self::decide_keeping_by_request`]). The decision keeps the place
    /// of a binding whose own profile decided, and that binding's shadow
    /// decides behind it, read at the place ([`Self::shadow_found`],
    /// [`Self::shadow_kept`]). The word stands one under
    /// [`Self::SECOND_BY_REQUEST`]: a host tells the three from a binding's
    /// position by one test.
    #[cfg(feature = "in-process")]
    pub(crate) const SHADOW_BY_REQUEST: (u32, super::ShadowRows) =
        (u32::MAX - 2, super::ShadowRows::Unnamed);

    /// [`Self::list_word_at`] where the lookup of the model alone misses:
    /// [`Self::SHADOW_BY_REQUEST`] for a model one of whose bindings names
    /// a single's shadow, [`Self::SECOND_BY_REQUEST`] for another one of
    /// whose bindings names a canary, [`Self::BY_REQUEST`] for another
    /// whose requests are named their holders by the request, and `None`
    /// for any other, a model no binding names among them.
    ///
    /// Cold and out of line: a model one binding takes whole never comes
    /// here.
    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    pub(super) fn asked_word(&self, model: &str, phase: Phase) -> Option<(u32, super::ShadowRows)> {
        let mut canary = false;
        for (entry, _) in self.takers(model, phase) {
            if entry.binding.single_shadow().is_some() {
                return Some(Self::SHADOW_BY_REQUEST);
            }
            canary |= entry.canary.is_some();
        }
        if canary {
            return Some(Self::SECOND_BY_REQUEST);
        }
        self.names_by_request(model, phase)
            .then_some(Self::BY_REQUEST)
    }

    /// Whether a binding of the document asks a fact of the request
    /// ([`Self::match_requests`]): a request's binding is then found by
    /// the request, and what a host keeps of a model's binding for a list
    /// is no request's own. The canary's check asks it too
    /// ([`Self::decides_a_share`]).
    pub(crate) fn matches_requests(&self) -> bool {
        let by_model = self.by_model.as_deref();
        by_model.is_some_and(ByModel::asks_requests)
    }

    /// Whether a binding of the document matches by a request's estimated
    /// uncached tokens (`match.uncached_tokens`), which is one of the
    /// facts [`Self::matches_requests`] answers for. The engine's own
    /// placing call then takes the estimate of each request it makes under
    /// the document, once a call, and states it in the request's facts:
    /// one test of the byte the door reads. A controller takes it of a
    /// single request's frame, where it decides the frame.
    #[cfg(feature = "in-process")]
    pub(crate) const fn matches_by_estimate(&self) -> bool {
        self.seat_flags & super::ESTIMATES != 0
    }

    /// Whether the document reads a request's tenant, and whether it reads
    /// a request's priority band. A binding reads each by its match
    /// (`match.tenant`, `match.priority`), and a canary reads the tenant
    /// where it names its requests by their tenants (`canary.tenants`). An
    /// admission that is on reads the band where it states a load limit: it
    /// judges a request by it. One that states a limit by tenant reads
    /// the tenant: the limit counts a request by it. A document that
    /// states a tenant's highest band (`tenants`) reads both: the engine
    /// cuts a request's band by its tenant. A
    /// host whose catalog says it states the two facts may read each at a
    /// cost of its own only where this says the document reads it, and
    /// state none of it elsewhere: nothing of the document reads what such
    /// a host leaves out. A plugin's view is the other reader of the two
    /// facts: under such a host it shows a request's tenant, or its band,
    /// only under a document that reads it so.
    #[must_use]
    pub fn asks_of_callers(&self) -> (bool, bool) {
        #[cfg(feature = "in-process")]
        if self.cuts_bands() {
            return (true, true);
        }
        let asked = self.by_model.as_deref();
        let (tenant, priority) = asked.map_or((false, false), ByModel::asks_tenant_and_band);
        let canary = |entry: &Entry| entry.canary.as_ref().is_some_and(super::Canary::by_tenants);
        #[cfg(feature = "in-process")]
        let tenant = tenant || self.limits_by_tenant();
        let priority = priority || self.seat_flags & super::ADMISSIONS != 0;
        (tenant || self.bindings.iter().any(canary), priority)
    }

    /// Whether the binding at `at` asks a request field
    /// ([`Self::match_requests`]).
    pub(super) fn asks_at(&self, at: u32) -> bool {
        let by_model = self.by_model.as_deref();
        by_model.is_some_and(|table| table.asks(at as usize).is_some())
    }

    /// The fact the request fields of the binding at `at` read of a
    /// request, nothing where it states none.
    pub(super) fn asked_needs_at(&self, at: u32) -> Needs {
        let asks = self
            .by_model
            .as_deref()
            .and_then(|table| table.asks(at as usize));
        asks.map_or(Needs::NONE, RequestMatch::needs)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/request_match/tests.rs"]
mod tests;
