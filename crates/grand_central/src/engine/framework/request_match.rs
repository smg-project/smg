//! A binding's `match` may state request facts beside the model; the first binding in document
//! order whose fields all hold takes the request.

#[cfg(feature = "in-process")]
use std::{collections::BTreeMap, mem::discriminant, sync::Arc};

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
    engine::view::{fingerprint, Header, Identity, Phase, RequestFacts},
};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RequestMatch {
    pub(crate) prompt_size: Option<(u32, u32)>,
    pub(crate) uncached: Option<(u32, u32)>,
    pub(crate) tenant: Option<Tenant>,
    pub(crate) priority: Option<(i32, i32)>,
    pub(crate) header: Option<HeaderAsked>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Tenant {
    pub(super) hash: u64,
    id: Box<str>,
}

impl Tenant {
    pub(crate) fn of(id: &str) -> Self {
        Self {
            hash: fingerprint(id.as_bytes()),
            id: id.into(),
        }
    }

    /// A request that states no tenant is of none: a fingerprint is never the absent key's zero.
    pub(super) fn is(&self, stated: Identity<'_>) -> bool {
        stated.hash == self.hash && stated.plain.is_none_or(|plain| *plain == *self.id)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HeaderAsked {
    at: u8,
    values: Box<[Box<str>]>,
}

impl HeaderAsked {
    pub(crate) fn of(at: u8, values: &[String]) -> Self {
        let values = values.iter().map(|value| Box::<str>::from(value.as_str()));
        let mut values: Box<[Box<str>]> = values.collect();
        values.sort_unstable();
        Self { at, values }
    }

    pub(crate) fn values(&self) -> &[Box<str>] {
        &self.values
    }

    pub(super) fn carried_by(&self, facts: &RequestFacts<'_>) -> bool {
        self.carried_in(facts.headers)
    }

    #[inline]
    pub(super) fn carried_in(&self, headers: &[Header<'_>]) -> bool {
        let Some(header) = headers.iter().find(|header| header.name == self.at) else {
            return false;
        };
        let values = &self.values;
        values.is_empty()
            || values
                .binary_search_by(|value| (**value).cmp(header.value))
                .is_ok()
    }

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
}

fn ranges_apart<T: PartialOrd>(one: Option<(T, T)>, other: Option<(T, T)>) -> bool {
    let apart = |((least, most), (from, to)): ((T, T), (T, T))| most < from || to < least;
    one.zip(other).is_some_and(apart)
}

// asks_nothing, holds, apart_from and sizes_and_bands destructure every field, so a new field fails
// the build there; matches_direct and needs read fields by name.
impl RequestMatch {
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

    /// A field added here is added to `Made::matched` (in_process/made.rs) too: a debug build
    /// asserts both find one binding.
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

    /// The uncached range is not asked: a request's estimated uncached tokens change none of its
    /// size, band, tenant and header value.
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

    #[cfg(feature = "in-process")]
    #[inline]
    pub(super) fn matches_direct<'r>(
        &self,
        prompt_size_of: &impl Fn() -> u32,
        band: &impl Fn() -> i32,
        tenant_of: &impl Fn() -> Identity<'r>,
        headers: &[Header<'_>],
    ) -> bool {
        debug_assert!(self.uncached.is_none(), "direct match excludes estimates");
        if self
            .prompt_size
            .is_some_and(|(lo, hi)| !(lo..=hi).contains(&prompt_size_of()))
            || self
                .priority
                .is_some_and(|(lo, hi)| !(lo..=hi).contains(&band()))
            || self.tenant.as_ref().is_some_and(|t| !t.is(tenant_of()))
        {
            return false;
        }
        self.header.as_ref().is_none_or(|h| h.carried_in(headers))
    }

    const fn needs(&self, phase: Phase) -> Needs {
        let mut needs = Needs::NONE;
        let estimated = self.uncached.is_some();
        needs.prompt_size = self.prompt_size.is_some() || estimated;
        needs.token_hashes = estimated;
        needs.text_hashes = estimated;
        needs.events = estimated && phase.takes_estimate();
        needs.headers = self.header.is_some();
        needs
    }
}

impl ByModel {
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

    fn asks_requests(&self) -> bool {
        !self.asked.is_empty()
    }

    fn asks_tenant_and_band(&self) -> (bool, bool) {
        let tenant = self.asked.iter().any(|asks| asks.tenant.is_some());
        let priority = self.asked.iter().any(|asks| asks.priority.is_some());
        (tenant, priority)
    }

    #[cfg(feature = "in-process")]
    fn decode_by_request(&mut self) {
        self.decode_by_first = false;
    }

    #[cfg(feature = "in-process")]
    fn canary_decode_by_request(&mut self) {
        self.canary_decode_by_request = true;
    }

    fn asks(&self, at: usize) -> Option<&RequestMatch> {
        self.asked.get(at).filter(|asks| !asks.asks_nothing())
    }

    #[cold]
    #[inline(never)]
    pub(super) fn unasked(&self, bindings: &[Entry], model: &str, phase: Phase) -> Option<usize> {
        if self.asked.is_empty() {
            return None;
        }
        let at = first(bindings, model, phase)?;
        self.asks(at).is_none().then_some(at)
    }

    #[inline(always)]
    pub(super) fn taker(
        &self,
        bindings: &[Entry],
        facts: &RequestFacts<'_>,
        phase: Phase,
    ) -> Option<usize> {
        (self.walk)(self, bindings, facts, phase)
    }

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

    #[inline(always)]
    fn find_of(&self, bindings: &[Entry], facts: &RequestFacts<'_>, phase: Phase) -> Option<usize> {
        self.find_or(bindings, facts.model, phase, || {
            self.taker(bindings, facts, phase)
        })
    }

    #[cold]
    #[inline(never)]
    fn first_named(&self, bindings: &[Entry], model: &str, phase: Phase) -> Option<usize> {
        if self.asked.is_empty() {
            return None;
        }
        first(bindings, model, phase)
    }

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

fn first(bindings: &[Entry], model: &str, phase: Phase) -> Option<usize> {
    let mut bindings = bindings.iter();
    bindings.position(|entry| entry.takes(model, phase))
}

impl Engine {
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
                needs = needs.or(own).or(asks.needs(phase));
                keyed |= binding.plan == Plan::Single
                    && (binding.sessions.is_some() || (own.ring && marks.owns()));
            }
            self.phase_needs[slot(phase)] = needs;
            self.keyed[slot(phase)] = keyed;
        }
        // A pair's other sides are decided under its prefill's binding, so each side's slot holds
        // its needs too.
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
                    *needs = needs.or(own).or(asks.needs(side));
                }
            }
        }
        self.needs = PHASES.iter().fold(self.needs, |all, &phase| {
            all.or(self.phase_needs[slot(phase)])
        });
        #[cfg(feature = "in-process")]
        self.rows_said(self.reads_report_age());
        let decode_rings = if reads_one {
            decode_rings.into()
        } else {
            Box::default()
        };
        #[cfg(feature = "in-process")]
        let by_model = ByModel::asking(asked.into(), decode_rings, self.tenant_bands.clone());
        #[cfg(not(feature = "in-process"))]
        let by_model = ByModel::asking(asked.into(), decode_rings);
        self.by_model = Some(Box::new(by_model));
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn decode_by_request(&mut self) {
        debug_assert!(self.matches_requests(), "told what its bindings ask");
        if let Some(by_model) = self.by_model.as_deref_mut() {
            by_model.decode_by_request();
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn canary_decode_by_request(&mut self) {
        debug_assert!(self.matches_requests(), "told what its bindings ask");
        if let Some(by_model) = self.by_model.as_deref_mut() {
            by_model.canary_decode_by_request();
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn rings_by_request(&mut self) {
        debug_assert!(self.matches_requests(), "told what its bindings ask");
        self.asks_ring_by_request = true;
    }

    fn place_reads(&self, entry: &Entry, index: u16, phase: Phase) -> (Needs, Marks) {
        let at = usize::from(index);
        let own = self.profile_needs.get(at).copied().unwrap_or_default();
        let needs = own
            .or(self.shadow_needs(&entry.binding, phase))
            .or(super::session_needs(&entry.binding, phase));
        (needs, self.marks.get(at).copied().unwrap_or_default())
    }

    #[inline(always)]
    pub(super) fn entry_of(&self, facts: &RequestFacts<'_>, phase: Phase) -> Option<&Entry> {
        match &self.by_model {
            Some(by_model) => by_model.entry_of(&self.bindings, facts, phase),
            None => self.walk(facts.model, phase).map(|(_, entry)| entry),
        }
    }

    /// One past the last binding: a lent place is read only by `get`, which declines as on a
    /// lookup's miss; nothing indexes by a lent place.
    #[inline(always)]
    fn place_of_no_binding(&self) -> usize {
        self.bindings.len()
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(super) fn lend_of(
        &self,
        facts: &RequestFacts<'_>,
        phase: Phase,
    ) -> (Option<&Entry>, Option<usize>) {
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

    #[cfg(feature = "in-process")]
    pub(super) fn request_takers_at<T>(
        &self,
        model: &str,
        phase: Phase,
        mut kept: impl FnMut(u32, &Entry, &RequestMatch) -> T,
    ) -> Option<(Vec<T>, usize)> {
        let table = self.by_model.as_deref().filter(|t| t.asks_requests())?;
        let mut takers = Vec::new();
        for ((at, entry), asks) in (0_u32..).zip(&self.bindings).zip(&*table.asked) {
            if !entry.takes(model, phase) {
                continue;
            }
            if asks.uncached.is_some() {
                return None;
            }
            takers.push(kept(at, entry, asks));
            if asks.asks_nothing() {
                break;
            }
        }
        Some((takers, self.place_of_no_binding()))
    }

    #[inline(always)]
    pub(super) fn resolve_lent(&self, facts: &RequestFacts<'_>) -> Option<(&Entry, u16, &Profile)> {
        let phase = facts.phase;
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

    /// The lent word is the prefill's whatever phase the facts state: a decode decided again is
    /// lent it on a copy of its facts at the decode phase.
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

    #[cfg(feature = "in-process")]
    pub(crate) fn binds_epd(&self, facts: &RequestFacts<'_>) -> bool {
        let entry = self.entry_of(facts, Phase::Prefill);
        entry.is_some_and(|entry| matches!(entry.binding.plan, Plan::Epd { .. }))
    }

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

    pub(super) fn first_taker(&self, model: &str, phase: Phase) -> Option<&Entry> {
        match &self.by_model {
            Some(by_model) => by_model.first_taker(&self.bindings, model, phase),
            None => self.walk(model, phase).map(|(_, entry)| entry),
        }
    }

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

    pub(crate) fn taker_places<'m>(
        &'m self,
        model: &'m str,
        phase: Phase,
    ) -> impl Iterator<Item = usize> + 'm {
        self.takers_placed(model, phase).map(|(at, ..)| at)
    }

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
        // Behind a binding that asks nothing no other takes a request.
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

    /// Where the first taker has no such side, the bindings behind it are asked too: no check holds
    /// a model's bindings to one plan at the single phase.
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
                let asked = asks.map_or(Needs::NONE, |asks| asks.needs(phase));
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

    #[cold]
    #[inline(never)]
    #[cfg(feature = "in-process")]
    pub(super) fn asked_decode_binding(&self, facts: &RequestFacts<'_>) -> Option<&Entry> {
        self.entry_of(facts, Phase::Prefill)
            .or_else(|| self.first_taker(facts.model, Phase::Prefill))
    }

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

    #[cold]
    #[inline(never)]
    pub(super) fn asked_ring(&self, model: &str, phase: Phase) -> super::RingProfiles {
        if !self.matches_requests() {
            return (None, None);
        }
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

    #[inline(always)]
    fn decode_rings(&self, phase: Phase) -> &[Option<u16>] {
        match self.by_model.as_deref() {
            Some(table) if phase == Phase::Prefill => &table.decode_rings,
            _ => &[],
        }
    }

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

    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    pub(crate) fn asked_ring_of(&self, facts: &RequestFacts<'_>, phase: Phase) -> Option<usize> {
        let (Some(entry), Some(at)) = self.lend_of(facts, phase) else {
            return self.asked_ring(facts.model, phase).0;
        };
        let decodes = self.decode_rings(phase);
        let found = self.ring_profile_at(entry, phase, || *decodes.get(at)?);
        found.map(usize::from)
    }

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

    /// `0` where the resolved profile reads no holder or no binding takes the request; `1` for the
    /// host's table of a list by its model; above it the profile's own rows.
    #[inline(always)]
    fn resolves_to_holders(&self, facts: &RequestFacts<'_>) -> u16 {
        self.resolve_of(facts, facts.phase)
            .map_or(0, |(_, index, _)| self.rows_word[usize::from(index)])
    }

    #[cold]
    #[inline(never)]
    pub(super) fn asking_first(&self, model: &str, phase: Phase) -> Option<&Entry> {
        let by_model = self.by_model.as_deref()?;
        let at = first(&self.bindings, model, phase)?;
        by_model.asks(at)?;
        self.bindings.get(at)
    }

    /// `u32::MAX`: no binding's position, no shadow.
    #[cfg(feature = "in-process")]
    pub(crate) const BY_REQUEST: (u32, super::ShadowRows) = (u32::MAX, super::ShadowRows::Unnamed);

    #[cfg(feature = "in-process")]
    pub(crate) const SECOND_BY_REQUEST: (u32, super::ShadowRows) =
        (u32::MAX - 1, super::ShadowRows::Unnamed);

    /// One under `Self::SECOND_BY_REQUEST`: one test tells the three.
    #[cfg(feature = "in-process")]
    pub(crate) const SHADOW_BY_REQUEST: (u32, super::ShadowRows) =
        (u32::MAX - 2, super::ShadowRows::Unnamed);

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

    pub(crate) fn matches_requests(&self) -> bool {
        let by_model = self.by_model.as_deref();
        by_model.is_some_and(ByModel::asks_requests)
    }

    #[cfg(feature = "in-process")]
    pub(crate) const fn matches_by_estimate(&self) -> bool {
        self.seat_flags & super::ESTIMATES != 0
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn estimate_takers<'a, 'f>(
        &'a self,
        facts: &'f RequestFacts<'f>,
        phase: Phase,
    ) -> impl Iterator<Item = usize> + 'f
    where
        'a: 'f,
    {
        let by_model = self
            .matches_by_estimate()
            .then_some(self.by_model.as_deref())
            .flatten()
            .filter(|_| self.binding_position(facts.model, phase).is_none());
        let band = by_model
            .and_then(|m| m.bands.as_ref())
            .map_or(facts.priority, |b| b.cut(facts.tenant, facts.priority));
        let size = facts.prompt_size();
        let (bindings, asked): (&[Entry], &[RequestMatch]) =
            by_model.map_or((&[], &[]), |m| (&self.bindings, &m.asked));
        let mut open = true;
        bindings
            .iter()
            .zip(asked)
            .enumerate()
            .filter_map(move |(at, (entry, asks))| {
                if !open || !entry.takes(facts.model, phase) || !asks.holds::<false>(facts, band) {
                    return None;
                }
                open = match asks.uncached {
                    None => false,
                    Some((least, _)) if least > size => return None,
                    Some((0, most)) if most >= size => false,
                    Some(_) => true,
                };
                Some(at)
            })
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn binding_has_uncached_gate(&self, at: usize, prompt_size: u32) -> bool {
        self.by_model
            .as_deref()
            .and_then(|by_model| by_model.asked.get(at))
            .and_then(|asks| asks.uncached)
            .is_some_and(|(least, most)| !(least == 0 && most >= prompt_size))
    }

    #[cfg(any(feature = "follower", feature = "controller"))]
    pub(crate) fn estimates_binding(&self, facts: &RequestFacts<'_>, phase: Phase) -> bool {
        self.estimate_takers(facts, phase).nth(1).is_some()
    }

    /// A host may read the tenant or band only where this says the document reads it: nothing of
    /// the document reads what it leaves out.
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

    pub(super) fn asks_at(&self, at: u32) -> bool {
        let by_model = self.by_model.as_deref();
        by_model.is_some_and(|table| table.asks(at as usize).is_some())
    }

    pub(super) fn asked_needs_at(&self, at: u32, phase: Phase) -> Needs {
        let asks = self
            .by_model
            .as_deref()
            .and_then(|table| table.asks(at as usize));
        asks.map_or(Needs::NONE, |asks| asks.needs(phase))
    }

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
    /// The validator calls this for a document that states a priority or reads one, ahead of
    /// [`Self::match_requests`], which hands the table to the walk of the bindings.
    pub(crate) fn bound_tenants(
        &mut self,
        tenants: &BTreeMap<String, TenantSpec>,
        priority: &PrioritySpec,
    ) {
        let bands = TenantBands::of(tenants, priority);
        self.tenant_bands = Some(Arc::new(bands));
    }

    #[inline]
    pub(crate) fn cuts_bands(&self) -> bool {
        self.tenant_bands.is_some()
    }

    #[inline]
    fn tenant_bands(&self) -> Option<&TenantBands> {
        self.tenant_bands.as_deref()
    }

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

    pub(crate) fn least_cap(&self) -> i32 {
        self.tenant_bands().map_or(i32::MAX, TenantBands::least_cap)
    }

    pub(crate) fn unclaimed_priorities(&self) -> impl Iterator<Item = (&str, i32)> {
        self.tenant_bands()
            .into_iter()
            .flat_map(TenantBands::unclaimed)
    }

    #[inline]
    pub(crate) fn cut_band(&self, tenant: Identity<'_>, band: i32) -> i32 {
        let bands = self.tenant_bands.as_deref();
        bands.map_or(band, |bands| bands.cut(tenant, band))
    }

    /// A nonempty `keys` lists all callers that can send headers; otherwise `band_for` resolves
    /// named tenants and `unlisted` covers the rest.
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

/// A request's band is first asked ([`Self::asked`]), then cut to its tenant's cap ([`Self::cut`])
/// where it enters a decision.
#[cfg(feature = "in-process")]
#[derive(Debug)]
pub(crate) struct TenantBands {
    /// Sorted by fingerprint so ids of one fingerprint are adjacent.
    named: Box<[(Tenant, Band)]>,
    /// The words of a request that no id names, one of no tenant too, so a caller lifts no cap
    /// by leaving its tenant out.
    others: Band,
    header: Box<str>,
    kept: KeptName,
    values: Box<[(Box<str>, i32)]>,
    least: i32,
}

/// Takes off the same ASCII blanks `str::trim` does, so the two trims leave the same bytes.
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

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
struct Band {
    /// The band the tenant's request asks where it states none. Not cut here: a priority read
    /// from `"*"` or the default may stand above the cap, and is cut as a header's value is.
    own: i32,
    cap: i32,
}

#[cfg(feature = "in-process")]
impl TenantBands {
    fn of(tenants: &BTreeMap<String, TenantSpec>, priority: &PrioritySpec) -> Self {
        let every_other = tenants.get(EVERY_OTHER_TENANT).copied().unwrap_or_default();
        let band = |entry: TenantSpec| {
            let own = entry.priority.or(every_other.priority);
            Band {
                own: own.unwrap_or(priority.default),
                cap: entry.cap(&every_other, priority.default),
            }
        };
        // An entry that states no priority only lists its tenant: it reads `"*"`'s words.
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

    pub(super) fn names_tenants(&self) -> bool {
        !self.named.is_empty()
    }

    fn band_of(&self, tenant: Identity<'_>) -> Band {
        if self.named.is_empty() {
            return self.others;
        }
        let from = self.named.partition_point(|(id, _)| id.hash < tenant.hash);
        let alike = self.named[from..].iter();
        let mut alike = alike.take_while(|(named, _)| named.hash == tenant.hash);
        let named = alike.find(|(named, _)| named.is(tenant));
        named.map_or(self.others, |(_, band)| *band)
    }

    pub(crate) fn cut(&self, tenant: Identity<'_>, band: i32) -> i32 {
        band.min(self.band_of(tenant).cap)
    }

    /// A band at or under it is cut by no tenant's cap, so its cut asks no lookup.
    pub(crate) fn least_cap(&self) -> i32 {
        self.least
    }

    /// The first stated of: the listed header value (trimmed, ASCII case-insensitive), `stated`
    /// unless 0 (a host that states none states 0), the tenant's or `"*"`'s priority, the default.
    pub(crate) fn asked(&self, tenant: Identity<'_>, stated: i32, header: Option<&[u8]>) -> i32 {
        let stated = self.stated(stated, header);
        stated.unwrap_or_else(|| self.band_of(tenant).own)
    }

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

    #[inline]
    fn stated(&self, stated: i32, header: Option<&[u8]>) -> Option<i32> {
        let listed = header.and_then(|value| self.listed(value));
        listed.or_else(|| (stated != 0).then_some(stated))
    }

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

    pub(crate) fn stated_by<'a>(&self, headers: &impl SourceRead<'a>) -> Option<&'a [u8]> {
        self.kept.read(&self.header, headers)
    }

    pub(crate) fn unclaimed(&self) -> impl Iterator<Item = (&str, i32)> {
        let named = self.named.iter().map(|(_, band)| band.cap);
        let highest = named.fold(self.others.cap, i32::max);
        let above = self.values.iter().filter(move |(_, at)| *at > highest);
        above.map(|(value, at)| (&**value, *at))
    }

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
