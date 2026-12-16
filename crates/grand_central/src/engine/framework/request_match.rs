//! A binding that asks more of a request than its model and its phase.
//!
//! A binding's `match` may state facts of the request beside the model, such
//! as the prompt's size (`prompt_tokens`), the tenant, the priority band and a
//! header. It takes the requests every such field holds for; the first binding
//! in the document's order that takes a request decides it. The engine of such
//! a document holds a table with no place in it ([`ByModel::asking`]): every
//! lookup misses it, and the miss asks the bindings in order here. Under any
//! other document a lookup that finds its binding runs nothing of this file.
//!
//! - **By a request** ([`Engine::entry_of`]): the first binding that matches
//!   the request's model at the phase asked and whose fields hold for it.
//! - **Of a model alone** ([`Engine::entry`]): the first binding that matches the model at
//!   that phase, only where it asks nothing of a request; else the model is answered as one
//!   no binding names, a host must feed it the union over the bindings its requests can take
//!   ([`Engine::reads_for`]), and no pick alone decides its place ([`Engine::place_for`]).
//! - **Of a pair's model alone** ([`Engine::first_taker`]): the first that matches,
//!   asking or not. The check holds the bindings a model's requests can take to one
//!   plan, and under a plan of several sides to one overload block ([`BesideAPair`]),
//!   so the first says whether a phase is a side of a pair. Their decode and encode
//!   profiles and labels may differ: a side's reads are their union
//!   ([`Engine::asked_pair_side`]), and each of a pair's decisions (and an encode
//!   request's pass) is found by its request, under its own binding's labels.
//!
//! `TenantBands` holds the priority table and each tenant's own priority and cap; the walk cuts the band it reads by it.

#[cfg(feature = "in-process")]
use std::{collections::BTreeMap, mem::discriminant, sync::Arc};

// `BesideAPair` is named only by doc links of this module.
#[cfg(doc)]
use super::BesideAPair;
use super::{
    profile_index, slot, ByModel, Engine, Entry, Marks, Plan, Profile, PAIR_SIDES, PHASES,
};
#[cfg(feature = "in-process")]
use super::{Binding, PrefillHolders};
#[cfg(feature = "in-process")]
use crate::document::spec::{
    routing_key::{KeptName, SourceRead},
    PrioritySpec, TenantSpec, EVERY_OTHER_TENANT,
};
use crate::{
    document::spec::Needs,
    engine::view::{fingerprint, Identity, Phase, RequestFacts},
};

/// View settings that constrain the request witnesses used for EPD readiness.
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Default)]
pub(crate) struct EpdView {
    pub priority_header: Option<u8>,
    pub block_size: u32,
    pub depth: u32,
}

#[cfg(feature = "in-process")]
impl EpdView {
    /// A prompt minus its uncached estimate must be a whole number of
    /// blocks within the token hash depth read by the request maker.
    fn feasible(self, start: u32, end: u32, low: u32, high: u32) -> bool {
        let size = self.block_size.max(1);
        // A short prompt hashes as one block. A hit saturates the
        // uncached count to zero even when fewer than size tokens exist.
        if start <= end && low == 0 && self.depth != 0 && start < size {
            return true;
        }
        let blocks = start.saturating_sub(high).div_ceil(size);
        start <= end && end >= low && blocks <= self.depth.min((end - low) / size)
    }
}

/// What a binding asks of a request beside its model and its phase: the
/// request fields of a document's `match`. A field left out asks nothing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RequestMatch {
    /// The closed range the prompt's size lies in (`match.prompt_tokens`):
    /// its least size and its greatest.
    pub(crate) prompt_size: Option<(u32, u32)>,
    /// The closed range the request's estimated uncached tokens lie in
    /// (`match.uncached_tokens`, `RequestFacts::uncached_tokens`).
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
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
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
    /// The values that match, each compared byte for byte. They stand in
    /// the order of their bytes ([`Self::of`]).
    values: Box<[Box<str>]>,
}

impl HeaderAsked {
    /// The header at the place `at` of the view's list, with the `values`
    /// a document's `match.header` names. The values are sorted here,
    /// once: a reader asks whether a value is among them, by a search, and
    /// none asks the order a document wrote them in.
    pub(crate) fn of(at: u8, values: &[String]) -> Self {
        let values = values.iter().map(|value| Box::<str>::from(value.as_str()));
        let mut values: Box<[Box<str>]> = values.collect();
        values.sort_unstable();
        Self { at, values }
    }

    /// Whether the request of `facts` carries the header, with one of the
    /// values where the binding names any. A request's facts hold a header
    /// whose value is text, and no other. The request's value is searched
    /// among the sorted values: a long list costs a request one search,
    /// wherever the document wrote the value that matches.
    pub(super) fn carried_by(&self, facts: &RequestFacts<'_>) -> bool {
        let mut carried = facts.headers.iter();
        let Some(header) = carried.find(|header| header.name == self.at) else {
            return false;
        };
        let values = &self.values;
        values.is_empty()
            || values
                .binary_search_by(|value| (**value).cmp(header.value))
                .is_ok()
    }

    /// Whether no request carries what both ask: the two name one header,
    /// each with values, and share none of them. A request is read one
    /// value of a header ([`Self::carried_by`]). Each value of the shorter
    /// list is searched in the longer, sorted one ([`Self::of`]).
    fn apart_from(&self, other: &Self) -> bool {
        if self.at != other.at || self.values.is_empty() || other.values.is_empty() {
            return false;
        }
        let (few, many) = if self.values.len() <= other.values.len() {
            (&self.values, &other.values)
        } else {
            (&other.values, &self.values)
        };
        !few.iter().any(|value| many.binary_search(value).is_ok())
    }
    /// A policy can also be used by non-HTTP hosts. Only consider values
    /// that a gateway request can carry when probing EPD readiness.
    #[cfg(feature = "in-process")]
    fn http_values(&self) -> impl Iterator<Item = &str> {
        self.values
            .iter()
            .map(AsRef::as_ref)
            .filter(|v: &&str| v.bytes().all(|b| !b.is_ascii_control() || b == b'\t'))
    }

    /// A header required by a binding or its canary can take any listed value.
    /// For presence alone, a value outside every finite list suffices.
    #[cfg(feature = "in-process")]
    pub(super) fn any_value(&self, mut test: impl FnMut(u8, Option<&str>) -> bool) -> bool {
        if self.values.is_empty() {
            test(self.at, None)
        } else {
            self.http_values().any(|v| test(self.at, Some(v)))
        }
    }

    /// All listed values give the same answer if no earlier selector,
    /// canary or priority table distinguishes them.
    #[cfg(feature = "in-process")]
    pub(super) fn any_distinct(
        &self,
        earlier: &[&RequestMatch],
        canary: Option<&Self>,
        priority_header: Option<u8>,
        mut test: impl FnMut(u8, Option<&str>) -> bool,
    ) -> bool {
        let distinguishes = |h: &Self| self.at == h.at && !h.values.is_empty();
        if Some(self.at) == priority_header
            || canary.is_some_and(distinguishes)
            || earlier
                .iter()
                .any(|r| r.header.as_ref().is_some_and(distinguishes))
        {
            self.any_value(test)
        } else if self.values.is_empty() {
            test(self.at, None)
        } else {
            self.http_values()
                .next()
                .is_some_and(|v| test(self.at, Some(v)))
        }
    }

    /// A shared header has a single value. Search the longer sorted list
    /// once per candidate from the shorter list, as in `apart_from`.
    #[cfg(feature = "in-process")]
    pub(super) fn any_pair(
        &self,
        other: &Self,
        mut test: impl FnMut(&[(u8, Option<&str>)]) -> bool,
    ) -> bool {
        if self.at != other.at {
            return self.any_value(|i, x| other.any_value(|j, y| test(&[(i, x), (j, y)])));
        }
        let (few, many) = if self.values.is_empty()
            || (!other.values.is_empty() && other.values.len() < self.values.len())
        {
            (other, self)
        } else {
            (self, other)
        };
        few.any_value(|i, x| many.accepts(i, x) && test(&[(i, x)]))
    }

    /// Whether this selector accepts the stated header.
    #[cfg(feature = "in-process")]
    pub(super) fn accepts(&self, at: u8, value: Option<&str>) -> bool {
        self.at == at
            && (self.values.is_empty()
                || value.is_some_and(|v| self.values.binary_search_by(|s| (**s).cmp(v)).is_ok()))
    }
}

/// Whether two closed ranges that two matches state of one fact share no
/// number: each match states one, and one ends ahead of the other's start.
fn ranges_apart<T: PartialOrd>(one: Option<(T, T)>, other: Option<(T, T)>) -> bool {
    let apart = |((least, most), (from, to)): ((T, T), (T, T))| most < from || to < least;
    one.zip(other).is_some_and(apart)
}

// `asks_nothing`, `holds`, `apart_from` and (with `in-process`)
// `sizes_and_bands` destructure every field, so a new field fails the
// build until each handles it.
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

    /// Whether every field holds for the request of `facts`. `band` is its
    /// band, cut to its tenant's cap where the document states a priority
    /// or reads one ([`ByModel::walked`]); without `ESTIMATED` the estimate
    /// is not read. A field added here is added to `Made::matched`
    /// (in_process/made.rs) too: a debug build asserts at each making that
    /// both find one binding.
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

    /// Whether no request holds for this match and for `other`, by a
    /// fact that an estimate leaves as it is. Their prompt sizes share no
    /// number, or their priority bands share none, or they name two
    /// tenants, or one header with no value in common. A request states
    /// one size, one band, one tenant and one value of a header, and its
    /// estimated uncached tokens change none of them: that range is not
    /// asked here. Two tenants are two where their fingerprints differ, as
    /// a request that states its tenant by the fingerprint alone tells
    /// them ([`Tenant::is`]).
    ///
    /// A document's check asks it of two bindings that an estimate could
    /// move a request between, so that the estimate moves none.
    pub(crate) fn apart_from(&self, other: &Self) -> bool {
        let Self {
            prompt_size,
            uncached: _,
            tenant,
            priority,
            header,
        } = self;
        let tenants = tenant.as_ref().zip(other.tenant.as_ref());
        let headers = header.as_ref().zip(other.header.as_ref());
        ranges_apart(*prompt_size, other.prompt_size)
            || ranges_apart(*priority, other.priority)
            || tenants.is_some_and(|(one, other)| one.hash != other.hash)
            || headers.is_some_and(|(one, other)| one.apart_from(other))
    }

    /// Whether a prompt at this priority band remains after earlier bindings
    /// have taken their ranges for these headers and this tenant.
    #[cfg(feature = "in-process")]
    pub(super) fn remains(
        &self,
        earlier: &[&Self],
        tenant: Option<&Tenant>,
        headers: &[(u8, Option<&str>)],
        band: i32,
        view: EpdView,
    ) -> bool {
        if self.priority.is_some_and(|(a, b)| !(a..=b).contains(&band)) {
            return false;
        }
        let covers = |rule: &&Self| {
            rule.tenant.as_ref().is_none_or(|t| Some(t) == tenant)
                && rule
                    .header
                    .as_ref()
                    .is_none_or(|h| headers.iter().any(|&(at, v)| h.accepts(at, v)))
        };
        let (start, end) = self.prompt_size.unwrap_or((0, u32::MAX));
        let (min, max) = self.uncached.unwrap_or((0, u32::MAX));
        if earlier.is_empty() {
            return view.feasible(start, end, min, max);
        }
        if !view.feasible(start, end, min, max) {
            return false;
        }
        let same = earlier
            .iter()
            .copied()
            .filter(covers)
            .filter(|r| r.priority.is_none_or(|(a, b)| (a..=b).contains(&band)));
        // Sweep estimate boundaries. Keep active prompt ranges ordered
        // instead of re-filtering and sorting every binding at each cut.
        let mut events = Vec::new();
        for (id, r) in same.enumerate() {
            let (a, b) = r.uncached.unwrap_or((0, u32::MAX));
            let (lo, hi) = r.prompt_size.unwrap_or((0, u32::MAX));
            if a > max || b < min || lo > end || hi < start {
                continue;
            }
            if a <= min && b >= max && lo <= start && hi >= end {
                return false;
            }
            let range = (lo, hi, id);
            events.push((a.max(min), true, range));
            if b < max {
                events.push((b + 1, false, range));
            }
        }
        events.sort_unstable();
        let mut active = std::collections::BTreeSet::new();
        let gap = |ranges: &std::collections::BTreeSet<(u32, u32, usize)>, low, high| {
            let mut next = start;
            for &(a, b, _) in ranges {
                if a > next && view.feasible(next, end.min(a - 1), low, high) {
                    return true;
                }
                if b >= end {
                    return false;
                }
                next = next.max(b + 1);
            }
            view.feasible(next, end, low, high)
        };
        let mut low = min;
        for (at, add, range) in events {
            if at > low && gap(&active, low, at - 1) {
                return true;
            }
            low = at;
            if add {
                active.insert(range);
            } else {
                active.remove(&range);
            }
        }
        gap(&active, low, max)
    }

    /// The prompt sizes and the priority bands this match takes, a range it
    /// does not state being whole, where it asks nothing else of a request:
    /// it then holds exactly where a request's size and band lie in the two
    /// ([`Self::holds`]). `None` where it asks a tenant, a header or the
    /// estimate. For [`Engine::takers_at`].
    #[cfg(feature = "in-process")]
    const fn sizes_and_bands(&self) -> Option<((u32, u32), (i32, i32))> {
        let Self {
            prompt_size,
            uncached,
            tenant,
            priority,
            header,
        } = self;
        if uncached.is_some() || tenant.is_some() || header.is_some() {
            return None;
        }
        let sizes = match prompt_size {
            Some(sizes) => *sizes,
            None => (0, u32::MAX),
        };
        let bands = match priority {
            Some(bands) => *bands,
            None => (i32::MIN, i32::MAX),
        };
        Some((sizes, bands))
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
    /// The table of a document that states a request field: it holds no
    /// binding, so every lookup misses it. `asked` is each binding's match
    /// in order; `decode_rings` each pair binding's decode profile that
    /// reads a ring, at its place (empty where none does); `bands` the
    /// tenants' caps, which cut the band a match reads.
    fn asking(
        asked: Box<[RequestMatch]>,
        decode_rings: Box<[Option<u16>]>,
        #[cfg(feature = "in-process")] bands: Option<Arc<TenantBands>>,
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
    /// the first binding that matches `model` at `phase`, where that
    /// binding asks nothing of a request. `None` where it asks, and under
    /// a document that states no request field: its table held every
    /// binding.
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
    /// matches the request's model at `phase` and whose every request field
    /// holds for `facts`. `None` where none does, and under a document
    /// that states no request field.
    ///
    /// The bindings are walked by the walk the table was made with
    /// ([`Self::walk`]): with the estimate only where a binding asks it.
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
    /// Under a document that states a priority or reads one (`TenantBands`)
    /// the bindings are asked by the request's band as cut to its tenant's
    /// cap, so every lookup reads the cut band, whoever stated its facts.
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
            entry.takes(facts.model, phase) && asks.holds::<ESTIMATED>(facts, band)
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
    /// ([`Self::taker`]). Inlined: each caller is out of line or inside
    /// one that is, so a lookup pays one frame for the table and none here.
    #[inline(always)]
    fn find_of(&self, bindings: &[Entry], facts: &RequestFacts<'_>, phase: Phase) -> Option<usize> {
        self.find_or(bindings, facts.model, phase, || {
            self.taker(bindings, facts, phase)
        })
    }

    /// A miss's answer to a question the bindings a model's requests can
    /// take answer alike: the place of the first binding that matches `model`
    /// at `phase`, whatever it asks of a request. `None` under a document
    /// that states no request field: its table held every binding.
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

    /// A miss's answer to a model's decode profile ([`Engine::decode_profile_of`]): the
    /// first binding naming `model` at a pair's prefill; once told that two pair bindings
    /// name a decode profile each for one request ([`Engine::decode_by_request`]), that
    /// binding only where it asks nothing ([`Self::unasked`]). `CANARYS`: the same for
    /// [`Engine::canary_decode`] ([`Engine::canary_decode_by_request`]).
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

/// The place of the first of `bindings` that matches `model` at `phase`,
/// whatever it asks of a request.
fn first(bindings: &[Entry], model: &str, phase: Phase) -> Option<usize> {
    let mut bindings = bindings.iter();
    bindings.position(|entry| entry.takes(model, phase))
}

impl Engine {
    /// States what each binding asks of a request beside its model and its
    /// phase, in the document's order. The validator calls it for a
    /// document one of whose bindings states a request field.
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
        // A pair's other sides are decided under its prefill's binding, so
        // each side's slot holds its needs too; a decode profile that reads
        // a ring is kept at its binding's place ([`Self::asked_ring`]).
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
    /// from it: the first that matches the request's model at `phase` and
    /// whose every request field holds for `facts`. `phase` is the phase
    /// asked, which a pair's lookup states apart from the request's own.
    ///
    /// Under a document that states no request field it is the lookup of
    /// a model alone ([`Self::entry`]).
    #[inline(always)]
    pub(super) fn entry_of(&self, facts: &RequestFacts<'_>, phase: Phase) -> Option<&Entry> {
        match &self.by_model {
            Some(by_model) => by_model.entry_of(&self.bindings, facts, phase),
            None => self.walk(facts.model, phase).map(|(_, entry)| entry),
        }
    }

    /// The place a lent word states where no binding takes a request's
    /// facts: one past the last binding, so a lent miss runs no lookup.
    /// [`Self::resolve_lent`] alone reads a lent place that may be this one,
    /// by `get`, and declines as on a lookup's miss; [`Self::prefill_entry_of`]
    /// is lent a binding's place only. Nothing indexes by a lent place.
    #[inline(always)]
    fn place_of_no_binding(&self) -> usize {
        self.bindings.len()
    }

    /// The binding the request of `facts` resolves to at `phase`
    /// ([`Self::entry_of`]), and the place to lend its decision where the
    /// engine holds a table of its bindings ([`ByModel`]), as it does
    /// under every document that states a request field. `phase` is the
    /// request's own for a single request, and the prefill's for a pair
    /// and an encode request. That place is the binding's, or
    /// [`Self::place_of_no_binding`] where none takes the facts: under a
    /// table the lookup lends its answer in every case, and the decision
    /// lent it ([`Self::lend_binding`]) is spared the lookup. Under a
    /// document the engine walks there is no place: the walk is the lookup.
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
                let found = self.walk(facts.model, phase);
                (found.map(|(_, entry)| entry), None)
            }
        }
    }

    /// The bindings a request of `model` can take at `phase` under a
    /// document that states a request field, in order. `kept` is handed
    /// each one's place, the binding, and the sizes and bands it takes
    /// ([`RequestMatch::sizes_and_bands`]); beside what it kept stands
    /// [`Self::place_of_no_binding`]. A host's list asks it once
    /// ([`Self::takers_of`]), then finds a plain request's binding by size
    /// and band alone.
    ///
    /// `None` under a document that states no request field, and where one
    /// of them asks a tenant, a header or the estimate: the engine's lookup
    /// then answers each request. Where the engine makes a request's band,
    /// the band asked by size and band is the made one
    /// (`place::placed_cut`).
    #[cfg(feature = "in-process")]
    pub(super) fn takers_at<T>(
        &self,
        model: &str,
        phase: Phase,
        mut kept: impl FnMut(u32, &Entry, (u32, u32), (i32, i32)) -> T,
    ) -> Option<(Vec<T>, usize)> {
        let table = self.by_model.as_deref()?;
        if !table.asks_requests() {
            return None;
        }
        let mut takers = Vec::new();
        for ((at, entry), asks) in (0_u32..).zip(&self.bindings).zip(&*table.asked) {
            if !entry.takes(model, phase) {
                continue;
            }
            let (sizes, bands) = asks.sizes_and_bands()?;
            takers.push(kept(at, entry, sizes, bands));
        }
        Some((takers, self.place_of_no_binding()))
    }

    /// [`Self::resolve_of`] at the request's own phase, for a decision the
    /// labels' road or its call's ask ahead may have lent its binding
    /// (`Engine::lend_binding`): the binding is taken by the place the
    /// calling thread's word states, and no lookup runs. The place is
    /// read by `get`, so [`Self::place_of_no_binding`] declines the
    /// decision as a lookup that finds none does. Every other request's
    /// binding is found as [`Self::resolve_of`] finds it.
    ///
    /// The word is read under a table ([`ByModel`]) alone, and a build
    /// without `in-process` reads none. It stands for the very facts and
    /// engine it was stated for (`Engine::lent_place`): a debug build
    /// asserts it equals the lookup's own answer, a miss included.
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
                        self.bindings.get(at)?
                    }
                    None => by_model.entry_of(&self.bindings, facts, phase)?,
                }
            }
            None => self.walk(facts.model, phase)?.1,
        };
        let index = profile_index(&entry.binding, phase)?;
        let profile = self.profiles.get(usize::from(index))?;
        Some((entry, index, profile))
    }

    /// The binding the request of `facts` takes at its prefill
    /// ([`Self::entry_of`] at that phase), as a pair's decision and an
    /// encode request's pass find theirs. Where the pass lent the binding
    /// ahead of the labels' road (`Engine::lend_binding`,
    /// `Engine::pair_labels_lent`), it is taken by the place the calling
    /// thread's word states and no lookup runs; a call ahead of that road
    /// finds no word and looks the binding up. The word is read under a
    /// table, as [`Self::resolve_lent`] reads its own, and only under a
    /// document that holds a binding to labels. It is the prefill's
    /// (`Engine::lent_prefill`) whatever phase the facts state: a decode
    /// decided again is lent it on a copy of its request's facts at the
    /// decode phase. A debug build asserts the lookup finds that place.
    #[inline(always)]
    pub(super) fn prefill_entry_of(&self, facts: &RequestFacts<'_>) -> Option<&Entry> {
        let phase = Phase::Prefill;
        match &self.by_model {
            Some(by_model) => {
                #[cfg(feature = "in-process")]
                let lent = if self.holds_labels() {
                    self.lent_prefill(facts)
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
            None => self.walk(facts.model, phase).map(|(_, entry)| entry),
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

    /// Whether a binding of the plan `epd` whose prefill profile reads who
    /// holds a prompt names an admission that is on, one of whose load
    /// limits reads the tokens left to prefill ([`Admitted::sized_at`]). An
    /// encode request is sized by its estimate under such a binding alone:
    /// its decision declines a request of any other plan's binding
    /// ([`Self::binds_epd`]), a request is held by the admission that its
    /// own binding names, and one whose prefill profile reads no holder
    /// has no estimate. The side's own profile answers for its holders: no
    /// canary of the plan reads them alone. A document reads the word once,
    /// at its build.
    ///
    /// [`Admitted::sized_at`]: super::admission::Admitted::sized_at
    #[cfg(feature = "in-process")]
    pub(crate) fn sizes_epd(&self) -> bool {
        let Some(admitted) = self.admitted() else {
            return false;
        };
        let mut bindings = self.bindings.iter().enumerate();
        bindings.any(|(at, entry)| {
            let prefill = profile_index(&entry.binding, Phase::Prefill).map(usize::from);
            let needs = prefill.and_then(|index| self.profile_needs.get(index));
            matches!(entry.binding.plan, Plan::Epd { .. })
                && u32::try_from(at).is_ok_and(|at| admitted.sized_at(at))
                && needs.is_some_and(|needs| needs.affinity)
        })
    }

    /// The first binding a request of `model` can take at `phase`: the
    /// model's own binding where one takes its every request
    /// ([`Self::entry`]), and else the first that matches the model at the
    /// phase, which asks a fact of the request. It answers a question of a
    /// model alone where every binding the model's requests can take
    /// answers it alike. A document's check holds a model's pair bindings
    /// to that: one plan and one word for a pool the overload veto empties.
    /// Their prefill profiles differ, their decode and encode profiles and
    /// their labels may, and their sessions rules may: no question of any
    /// of them is answered here ahead of a request.
    pub(super) fn first_taker(&self, model: &str, phase: Phase) -> Option<&Entry> {
        match &self.by_model {
            Some(by_model) => by_model.first_taker(&self.bindings, model, phase),
            None => self.walk(model, phase).map(|(_, entry)| entry),
        }
    }

    /// [`Self::first_taker`] at a pair's prefill, for the question of the
    /// model's decode profile alone ([`Self::decode_profile_of`]). It
    /// answers as that lookup does, but under a document the engine was
    /// told of ([`Self::decode_by_request`]) a table's miss answers for no
    /// binding that asks a fact of a request ([`ByModel::first_decoding`]).
    ///
    /// Under `CANARYS` the question is of the profile a pair a canary took
    /// runs ([`Self::canary_decode`]), told by [`Self::canary_decode_by_request`].
    ///
    /// Out of line: each form's one caller is a pair's label, whose code a
    /// pair's call holds; an inlined walk would push the label out of it.
    #[inline(never)]
    #[cfg(feature = "in-process")]
    pub(super) fn first_decoder<const CANARYS: bool>(&self, model: &str) -> Option<&Entry> {
        match &self.by_model {
            Some(by_model) => by_model.first_decoder::<CANARYS>(&self.bindings, model),
            None => {
                let found = self.walk(model, Phase::Prefill);
                found.map(|(_, entry)| entry)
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
    /// what it asks of a request: those that match the model at that phase,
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

    /// [`Self::takers`], each with its place. A document that states no
    /// request field has no taker, and none of its bindings is asked
    /// whether it matches: the walk is of an empty list there.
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
        let bindings: &[Entry] = if asked.is_some() { &self.bindings } else { &[] };
        // Whether the walk goes on: behind a binding that asks nothing no
        // other takes a request.
        let mut open = true;
        let named = bindings.iter().enumerate();
        named
            .filter(move |(_, entry)| entry.takes(model, phase))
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
    /// Where the first ([`Self::first_taker`]) has no such side and the
    /// document states a request field, the bindings behind it are asked
    /// too ([`Self::takers`]): no check holds a model's bindings to one
    /// plan at the single phase.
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
    /// the bindings its requests can take ([`Self::takers`]) of each one's
    /// stages, shadow, canary ([`Self::with_canary_reads`]) and sessions
    /// rule, with the fact each request field reads; the marks are their
    /// union too. Nothing under a document that states no request field,
    /// and for a model no binding names.
    ///
    /// Where one of them lets a request name its profile
    /// ([`Self::allow_override`]), every profile's needs and marks are
    /// held. `shadowed` adds each binding's shadow scope to the marks
    /// ([`Self::with_shadow_scope`]): a shadow reads its live decision's rows.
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

    #[cfg(any(test, feature = "in-process"))]
    #[cold]
    #[inline(never)]
    pub(super) fn asked_side(&self, model: &str, side: Phase) -> Option<u16> {
        let (entry, index, _) = self.asked_holders(model, side)?;
        super::paired(entry).map(|_| index)
    }

    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    pub(super) fn asked_prefill_holders(&self, facts: &RequestFacts<'_>) -> PrefillHolders {
        let Some(entry) = self.pair_entry_of(facts) else {
            return PrefillHolders::Unnamed;
        };
        let reads = |at: usize| self.profile_needs[at].affinity;
        if !reads(usize::from(entry.binding.profile)) {
            return PrefillHolders::Unnamed;
        }
        match &entry.canary {
            Some(canary) if !reads(canary.at()) && canary.takes(facts) => PrefillHolders::Unnamed,
            _ => PrefillHolders::Stated,
        }
    }

    /// The profiles a request of `phase` for `model` is placed by on a lent ring
    /// where no one binding takes every request ([`Self::ring_profiles`]'s miss):
    /// the first that reads a ring among [`Self::takers`], a pair's decode
    /// profile included where the pair is asked at its prefill. Neither where
    /// none does, with no request field, and for a model no binding names.
    ///
    /// The validator holds one binding's sides to read a ring alike
    /// ([`BesideAPair::second_ring`]), so no decode profile stands beside the
    /// answer. Under a host that states a request's places by it, it holds every
    /// profile the model's requests can be decided or asked by to read a ring
    /// alike or none; a host stating the deciding profile's places asks by the
    /// request where two bindings read by two rules (`Self::asked_ring_of`).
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
        // where the build kept one that reads a ring at its binding's place;
        // else the list is empty and the walk reads no decode profile.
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

    /// The decode profiles the build kept at their bindings' places
    /// ([`Self::match_requests`]), for a question asked at `phase`. Empty
    /// at every phase but the prefill (only there is a pair placed by its
    /// decode profile), where no pair's decode profile reads a ring, and
    /// under a document that states no request field.
    #[inline(always)]
    fn decode_rings(&self, phase: Phase) -> &[Option<u16>] {
        match self.by_model.as_deref() {
            Some(table) if phase == Phase::Prefill => &table.decode_rings,
            _ => &[],
        }
    }

    /// The profile a request under `entry` is placed by on a lent ring at
    /// `phase`: the binding's own where that reads a ring, else what `decode`
    /// answers (its pair's decode profile the build kept). The model's answer
    /// ([`Self::asked_ring`]) and a request's (`Self::asked_ring_of`) share
    /// this rule, so the two cannot part.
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

    /// [`Self::asked_ring`] for one request's match `facts`, under a host whose
    /// requests state the deciding profile's places, where the engine was
    /// told that two bindings a model's requests can take read a ring by two
    /// rules ([`Self::rings_by_request`]). The answer is the request's own
    /// binding's ([`Self::ring_profile_at`]): one profile, one list of places
    /// for both sides. A request whose binding reads no ring is stated no
    /// place: under the model's answer it would be stated another binding's.
    /// A request no binding takes is answered as its model is: a decode decided
    /// again then runs under the model's first pair binding, the first the
    /// model's answer reads. Asked on the model's lookup miss under that word
    /// alone ([`Self::ring_profiles_by`]).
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
    /// (`Self::profile_reads_affinity` by a request). A request whose
    /// profile reads none is named no holder, and nothing is kept of where
    /// its prompt went. The answer is the word of the request's rows
    /// ([`Self::resolves_to_holders`]): zero where it is named none, and
    /// where no binding takes the request.
    /// A host asks it of a request whose list keeps `Self::SECOND_BY_REQUEST`
    /// or `Self::SHADOW_BY_REQUEST`, and the lookup that names holders asks
    /// it for a caller that brings its whole decision.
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

    /// The binding that matches `model` at `phase` first, with its place,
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

    /// The word of a list whose model's requests are named their holders by
    /// the request ([`Self::list_word_at`]): no binding's position, no shadow.
    #[cfg(feature = "in-process")]
    pub(crate) const BY_REQUEST: (u32, super::ShadowRows) = (u32::MAX, super::ShadowRows::Unnamed);

    /// The word of a list whose model's requests ask their binding's canary
    /// by the request ([`Self::decide_by_request`]), one under [`Self::BY_REQUEST`].
    #[cfg(feature = "in-process")]
    pub(crate) const SECOND_BY_REQUEST: (u32, super::ShadowRows) =
        (u32::MAX - 1, super::ShadowRows::Unnamed);

    /// The word of a list one of whose model's bindings names a single's shadow, one under
    /// [`Self::SECOND_BY_REQUEST`]: one test tells the three ([`Self::decide_keeping_by_request`]).
    #[cfg(feature = "in-process")]
    pub(crate) const SHADOW_BY_REQUEST: (u32, super::ShadowRows) =
        (u32::MAX - 2, super::ShadowRows::Unnamed);

    /// [`Self::list_word_at`] where the lookup of the model alone misses:
    /// [`Self::SHADOW_BY_REQUEST`] for a model one of whose bindings names
    /// a single's shadow, [`Self::SECOND_BY_REQUEST`] for another one of
    /// whose bindings names a canary, [`Self::BY_REQUEST`] for another
    /// whose requests are named their holders by the request, and `None`
    /// for any other, a model no binding names among them.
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
    /// its priority band. The tenant is read by `match.tenant`, by a canary
    /// that names requests by tenant (`canary.tenants`), by an admission
    /// that is on and states a limit by tenant or `order: tenant-fair`, and
    /// by a `tenants` entry that states a priority or a cap under an id; the
    /// band by `match.priority`, by an admission that is on and states a
    /// load limit, and by any other statement of a priority (`"*"`,
    /// `view.priority`).
    ///
    /// A host whose catalog says it states the two facts may read each at a
    /// cost of its own only where this says the document reads it: nothing
    /// of the document reads what it leaves out. Under such a host a
    /// plugin's view shows a request's tenant or band only where read so.
    #[must_use]
    pub fn asks_of_callers(&self) -> (bool, bool) {
        let asked = self.by_model.as_deref();
        let (tenant, priority) = asked.map_or((false, false), ByModel::asks_tenant_and_band);
        let canary = |entry: &Entry| entry.canary.as_ref().is_some_and(super::Canary::by_tenants);
        #[cfg(feature = "in-process")]
        let (tenant, priority) = {
            let named = self.tenant_bands().is_some_and(TenantBands::names_tenants);
            let tenant = tenant || self.limits_by_tenant() || self.orders_by_tenant();
            (tenant || named, priority || self.cuts_bands())
        };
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

    /// The place of each hidden binding and of the first one ahead that hides it: a binding of its
    /// plan that asks nothing of a request and names each of its models
    /// ([`Binding::names_every_model_of`]). Once a document, at the square of the bindings' count.
    #[cfg(feature = "in-process")]
    pub(crate) fn hidden_bindings(&self) -> Vec<(usize, usize)> {
        let mut unasking: Vec<(usize, &Binding)> = Vec::new();
        let mut hidden = Vec::new();
        for (place, entry) in (0_u32..).zip(&self.bindings) {
            let own = &entry.binding;
            let hides = |&&(_, ahead): &&(usize, &Binding)| {
                discriminant(&ahead.plan) == discriminant(&own.plan)
                    && ahead.names_every_model_of(own)
            };
            if let Some(&(first, _)) = unasking.iter().find(hides) {
                hidden.push((place as usize, first));
            }
            if !self.asks_at(place) {
                unasking.push((place as usize, own));
            }
        }
        hidden
    }
}

#[cfg(feature = "in-process")]
impl Engine {
    /// Takes the document's priority table (`view.priority`) and what its
    /// `tenants` states of each tenant: the engine over worker lists makes
    /// each request's priority band by them. The validator calls this for
    /// a document that states a priority or reads one, and every other
    /// document leaves the engine with no table. Called ahead of
    /// [`Self::match_requests`], which hands the table to the walk of the
    /// bindings.
    pub(crate) fn bound_tenants(
        &mut self,
        tenants: &BTreeMap<String, TenantSpec>,
        priority: &PrioritySpec,
    ) {
        let bands = TenantBands::of(tenants, priority);
        self.tenant_bands = Some(Arc::new(bands));
    }

    /// Whether the document states a request's priority or reads one
    /// ([`Self::bound_tenants`]): the engine over worker lists then makes
    /// each request's band and cuts it to its tenant's cap.
    #[inline]
    pub(crate) fn cuts_bands(&self) -> bool {
        self.tenant_bands.is_some()
    }

    /// The table that [`Self::bound_tenants`] took, under a document that
    /// states a priority or reads one.
    #[inline]
    fn tenant_bands(&self) -> Option<&TenantBands> {
        self.tenant_bands.as_deref()
    }

    /// Position of the priority header when the view also lists it for matching.
    pub(crate) fn priority_header_index<'a>(
        &self,
        mut headers: impl Iterator<Item = &'a str>,
    ) -> Option<u8> {
        let bands = self.tenant_bands()?;
        headers
            .position(|name| name.eq_ignore_ascii_case(&bands.header))?
            .try_into()
            .ok()
    }

    /// Equal defaults and caps yield equal bands for every header spelling.
    pub(super) fn priority_key(&self, tenant: &Tenant) -> (i32, i32) {
        self.tenant_bands().map_or((0, 0), |table| {
            let band = table.band_of(Identity::plain(&tenant.id));
            (band.own.min(band.cap), band.cap)
        })
    }

    /// Tenants that declare an individual priority or cap.
    pub(super) fn priority_tenants(&self) -> impl Iterator<Item = &Tenant> {
        self.tenant_bands()
            .into_iter()
            .flat_map(|table| table.named.iter().map(|(tenant, _)| tenant))
    }

    /// The gateway states zero. Only a listed header or the tenant's own
    /// priority can supply a band, and both are cut by the same tenant cap.
    pub(super) fn any_epd_band(
        &self,
        tenant: Option<&Tenant>,
        headers: &[(u8, Option<&str>)],
        priority_header: Option<u8>,
        mut test: impl FnMut(i32, &[(u8, Option<&str>)]) -> bool,
    ) -> bool {
        let Some(table) = self.tenant_bands() else {
            return test(0, headers);
        };
        let band = tenant.map_or(table.others, |t| table.band_of(Identity::plain(&t.id)));
        let required = headers.iter().find(|(i, _)| Some(*i) == priority_header);
        if let Some((_, Some(value))) = required {
            return test(
                table
                    .listed(value.as_bytes())
                    .unwrap_or(band.own)
                    .min(band.cap),
                headers,
            );
        }
        let own = band.own.min(band.cap);
        if test(own, headers) {
            return true;
        }
        // Priority matching trims and ignores case. A spelling outside the
        // finite exact-value lists still satisfies a presence selector.
        let mut with_priority;
        let stated = if let Some(i) = priority_header.filter(|_| required.is_none()) {
            with_priority = headers.to_vec();
            with_priority.push((i, None));
            &with_priority[..]
        } else {
            headers
        };
        table.values.iter().any(|(_, n)| {
            let cut = (*n).min(band.cap);
            cut != own && test(cut, stated)
        })
    }

    /// The band a request asks and the band it is decided in
    /// ([`TenantBands::asked_and_cut`]), by one read of the table's header
    /// among `headers`: `stated` twice under a document with no table.
    #[inline]
    pub(crate) fn asked_and_cut_band<'a>(
        &self,
        tenant: Identity<'_>,
        stated: i32,
        headers: &impl SourceRead<'a>,
    ) -> (i32, i32) {
        let Some(bands) = self.tenant_bands() else {
            return (stated, stated);
        };
        bands.asked_and_cut(tenant, stated, bands.stated_by(headers))
    }

    /// The band a request asks ([`TenantBands::asked`]), by one read of the
    /// table's header among `headers`: `stated` under a document with no table.
    #[cold]
    #[inline(never)]
    pub(crate) fn asked_band<'a>(
        &self,
        tenant: Identity<'_>,
        stated: i32,
        headers: &impl SourceRead<'a>,
    ) -> i32 {
        self.tenant_bands().map_or(stated, |bands| {
            bands.asked(tenant, stated, bands.stated_by(headers))
        })
    }

    /// The lowest cap of the table ([`TenantBands::least_cap`]), the
    /// highest band under a document with no table.
    pub(crate) fn least_cap(&self) -> i32 {
        self.tenant_bands().map_or(i32::MAX, TenantBands::least_cap)
    }

    /// The values of `view.priority` that no request can claim
    /// ([`TenantBands::unclaimed`]): none under a document with no table.
    pub(crate) fn unclaimed_priorities(&self) -> impl Iterator<Item = (&str, i32)> {
        self.tenant_bands()
            .into_iter()
            .flat_map(TenantBands::unclaimed)
    }

    /// The band that a request of `tenant` is decided in where it asks
    /// `band` ([`TenantBands::cut`]): `band` itself under a document that
    /// neither states a priority nor reads one.
    #[inline]
    pub(crate) fn cut_band(&self, tenant: Identity<'_>, band: i32) -> i32 {
        let bands = self.tenant_bands.as_deref();
        bands.map_or(band, |bands| bands.cut(tenant, band))
    }

    /// The highest band before binding selection and the active admissions with queues above it.
    /// A nonempty `keys` lists all callers that can send headers. With no such list, `band_for`
    /// resolves the spec's named tenants and `unlisted` covers the rest. A host that states no
    /// priority supplies 0 for each caller and returns `None` for a key no caller can hold.
    pub fn queues_out_of_reach<'a>(
        &self,
        unlisted: i32,
        keys: impl IntoIterator<Item = &'a str>,
        band_for: impl Fn(&str) -> Option<i32>,
    ) -> (i32, impl Iterator<Item = &str>) {
        let highest = self.tenant_bands().map_or(unlisted, |bands| {
            bands.highest_cut(unlisted, keys, band_for)
        });
        (highest, self.admissions_with_queues_above(highest))
    }
}

/// What a document states of its requests' priority: the header that
/// states one with its values (`view.priority`), and of each tenant that
/// its `tenants` names, and of every other request (the key `"*"`), a
/// priority of its own and a cap.
///
/// A request's band is made in two steps: the band it asks
/// ([`Self::asked`]), read where the engine over worker lists states a
/// request's facts and in a frame it asks a controller by; then the cut to
/// its tenant's cap ([`Self::cut`]), where the request enters a decision.
/// Every reader behind the cut (an admission's range and counts, a
/// plugin's view) reads the cut band. A binding's match cuts the band it
/// reads by itself, whatever facts it is asked (`ByModel::walked`). A
/// document that neither states a priority nor reads one holds none.
#[cfg(feature = "in-process")]
#[derive(Debug)]
pub(crate) struct TenantBands {
    /// The tenants named, each with its words, sorted by fingerprint so two
    /// ids of one fingerprint stand side by side.
    named: Box<[(Tenant, Band)]>,
    /// The words of a request that no id names, one of no tenant too: a
    /// caller lifts no cap by leaving its tenant out.
    others: Band,
    /// The header that states a priority, as written, and its kept form.
    header: Box<str>,
    kept: KeptName,
    /// The header's values, trimmed, each with the priority it states.
    values: Box<[(Box<str>, i32)]>,
    /// The lowest cap of the table: that of `"*"` or a named tenant's.
    least: i32,
}

/// `value` with the ASCII blanks at its two ends taken off, the ones
/// `str::trim` takes off, so the two trims leave the same bytes.
#[cfg(feature = "in-process")]
fn trimmed(mut value: &[u8]) -> &[u8] {
    const fn blank(byte: u8) -> bool {
        matches!(byte, b'\t'..=b'\r' | b' ')
    }
    while let [first, rest @ ..] = value {
        if !blank(*first) {
            break;
        }
        value = rest;
    }
    while let [rest @ .., last] = value {
        if !blank(*last) {
            break;
        }
        value = rest;
    }
    value
}

/// What [`TenantBands`] holds of one tenant, with the words its entry
/// leaves out read in: those of `"*"`, then the table's default.
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
struct Band {
    /// The band the tenant's request asks where it states none. Not cut
    /// here: a priority read from `"*"` or the default may stand above the
    /// cap, and is cut as a header's value is.
    own: i32,
    /// The tenant's cap.
    cap: i32,
}

#[cfg(feature = "in-process")]
impl TenantBands {
    /// The table of `tenants` under `priority`.
    fn of(tenants: &BTreeMap<String, TenantSpec>, priority: &PrioritySpec) -> Self {
        let every_other = tenants.get(EVERY_OTHER_TENANT).copied().unwrap_or_default();
        let band = |entry: TenantSpec| {
            let own = entry.priority.or(every_other.priority);
            Band {
                own: own.unwrap_or(priority.default),
                cap: entry.cap(&every_other, priority.default),
            }
        };
        // An entry that states no priority only lists its tenant: its words
        // are those of `"*"`, and the table holds none of it.
        let named = tenants.iter();
        let named =
            named.filter(|(id, entry)| *id != EVERY_OTHER_TENANT && entry.states_priority());
        let named = named.map(|(id, entry)| (Tenant::of(id), band(*entry)));
        let mut named: Box<[_]> = named.collect();
        named.sort_by_key(|(tenant, _)| tenant.hash);
        let values = priority.values.iter();
        let others = band(every_other);
        let caps = named.iter().map(|(_, band)| band.cap);
        Self {
            least: caps.fold(others.cap, i32::min),
            named,
            others,
            header: priority.header.as_str().into(),
            kept: KeptName::of(&priority.header),
            values: values
                .map(|(value, at)| (value.trim().into(), *at))
                .collect(),
        }
    }

    /// Whether the table names a tenant beside `"*"`: the engine then
    /// reads each request's tenant.
    pub(super) fn names_tenants(&self) -> bool {
        !self.named.is_empty()
    }

    /// The words of `tenant`. An id the table names is found by its
    /// fingerprint, and by its text, byte for byte, where the request holds
    /// the text ([`Tenant::is`]). Every other request reads the words of
    /// `"*"`. One search of the fingerprints, whatever the count of ids.
    fn band_of(&self, tenant: Identity<'_>) -> Band {
        // A table that names no tenant: every request reads `"*"`.
        if self.named.is_empty() {
            return self.others;
        }
        let from = self.named.partition_point(|(id, _)| id.hash < tenant.hash);
        let alike = self.named[from..].iter();
        let mut alike = alike.take_while(|(named, _)| named.hash == tenant.hash);
        let named = alike.find(|(named, _)| named.is(tenant));
        named.map_or(self.others, |(_, band)| *band)
    }

    /// The band that a request of `tenant` is decided in where it asks
    /// `band`: the lower of `band` and its tenant's cap. A request may
    /// lower its band freely, and is raised no higher than the cap.
    pub(crate) fn cut(&self, tenant: Identity<'_>, band: i32) -> i32 {
        band.min(self.band_of(tenant).cap)
    }

    /// The lowest cap of the table. A band at or under it is cut by no
    /// tenant's cap, so its cut asks no lookup.
    pub(crate) fn least_cap(&self) -> i32 {
        self.least
    }

    /// The band that a request of `tenant` asks, ahead of its cut
    /// ([`Self::cut`]): the first that is stated of four.
    ///
    /// 1. `header`, the request's value of the table's header, where the
    ///    table lists the value: read as text, trimmed, with no regard to
    ///    ASCII case. A value that the table lacks states nothing.
    /// 2. `stated`, the number the request's host states, where it is not
    ///    0: a host that states none states 0.
    /// 3. The tenant's own priority, or that of `"*"` where its entry
    ///    writes none.
    /// 4. The table's default.
    ///
    /// One walk of the values where the request carries the header, 64 at
    /// most, and one search of the fingerprints where neither the header
    /// nor the host states a band.
    pub(crate) fn asked(&self, tenant: Identity<'_>, stated: i32, header: Option<&[u8]>) -> i32 {
        let stated = self.stated(stated, header);
        stated.unwrap_or_else(|| self.band_of(tenant).own)
    }

    /// The band that a request of `tenant` asks ([`Self::asked`]) and the
    /// band it is decided in ([`Self::cut`]), by one lookup of the tenant:
    /// what the call that makes a request's band reads.
    #[inline]
    pub(crate) fn asked_and_cut(
        &self,
        tenant: Identity<'_>,
        stated: i32,
        header: Option<&[u8]>,
    ) -> (i32, i32) {
        let band = self.band_of(tenant);
        let asked = self.stated(stated, header).unwrap_or(band.own);
        (asked, asked.min(band.cap))
    }

    /// The band that a request states itself, the first two of the four
    /// ([`Self::asked`]): the value of the table's header where the table
    /// lists it, else `stated`, its host's number, where that is not 0.
    #[inline]
    fn stated(&self, stated: i32, header: Option<&[u8]>) -> Option<i32> {
        let listed = header.and_then(|value| self.listed(value));
        listed.or_else(|| (stated != 0).then_some(stated))
    }

    /// The priority that the table lists for `value`, a header's value:
    /// read as text, trimmed, with no regard to ASCII case. A value of
    /// ASCII alone is trimmed and compared as bytes: the blanks of ASCII
    /// are the ones that a text's trim takes off such a value
    /// ([`trimmed`]). Any other value is read as UTF-8 and trimmed as
    /// text, and one that is no UTF-8 is listed nowhere.
    fn listed(&self, value: &[u8]) -> Option<i32> {
        let found = |value: &[u8]| {
            let alike = |listed: &str| listed.as_bytes().eq_ignore_ascii_case(value);
            let found = self.values.iter().find(|(listed, _)| alike(listed));
            found.map(|(_, at)| *at)
        };
        if value.is_ascii() {
            return found(trimmed(value));
        }
        let text = std::str::from_utf8(value).ok()?;
        found(text.trim().as_bytes())
    }

    /// The value of the table's header as `headers` carry it: the headers
    /// of a request as its host hands them, read by the header's name,
    /// whether the view lists it or not.
    pub(crate) fn stated_by<'a>(&self, headers: &impl SourceRead<'a>) -> Option<&'a [u8]> {
        self.kept.read(&self.header, headers)
    }

    /// The values of the table that no request can claim, each with its
    /// number: those above every cap that the document holds, the cap of
    /// `"*"` and each named tenant's. A request that carries one is
    /// decided at its tenant's cap.
    pub(crate) fn unclaimed(&self) -> impl Iterator<Item = (&str, i32)> {
        let named = self.named.iter().map(|(_, band)| band.cap);
        let highest = named.fold(self.others.cap, i32::max);
        let above = self.values.iter().filter(move |(_, at)| *at > highest);
        above.map(|(value, at)| (&**value, *at))
    }

    /// Each caller can send the highest listed header or leave it out. A
    /// probe without a caller or a header always takes the wildcard's words.
    fn highest_cut<'a>(
        &self,
        unlisted: i32,
        keys: impl IntoIterator<Item = &'a str>,
        band_for: impl Fn(&str) -> Option<i32>,
    ) -> i32 {
        let header = self
            .values
            .iter()
            .map(|(_, at)| *at)
            .max()
            .unwrap_or(i32::MIN);
        let highest = |band: Band, stated| {
            let own = self.stated(stated, None).unwrap_or(band.own);
            header.max(own).min(band.cap)
        };
        let probe = self.others.own.min(self.others.cap);
        let mut keys = keys.into_iter().peekable();
        if keys.peek().is_some() {
            let served = keys.filter_map(|key| {
                let stated = band_for(key)?;
                Some(highest(self.band_of(Identity::plain(key)), stated))
            });
            return served.fold(probe, i32::max);
        }
        let named = self
            .named
            .iter()
            .filter_map(|(tenant, band)| band_for(&tenant.id).map(|stated| highest(*band, stated)));
        named.fold(probe.max(highest(self.others, unlisted)), i32::max)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/request_match/tests.rs"]
mod tests;
