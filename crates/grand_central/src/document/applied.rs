#[cfg(feature = "in-process")]
use std::collections::BTreeMap;
use std::sync::Arc;

#[cfg(feature = "in-process")]
use smg_worker::identity::basic::Worker;

use super::{Build, BuildFor, NamedBuilds};
#[cfg(doc)]
use crate::document::spec::KeySourceSpec;
#[cfg(feature = "in-process")]
use crate::document::spec::{
    index_matching, selector, BindingSpec, CopySpec, IndexSpec, NamedPlugin, Override,
    PeerReadSpec, ProfileNames, ProfileSpec, ScoreSpec, ScoreStage, ShadowSpec, SignalSpec,
    FILTERS, PICKERS, SCORERS,
};
#[cfg(feature = "in-process")]
use crate::engine::{
    framework::{slot, Profile, PHASES},
    sticky_sessions::SessionTable,
    Refusals,
};
#[cfg(feature = "in-process")]
use crate::stages::registry::Callers;
#[cfg(feature = "in-process")]
use crate::sync_barrier::SyncBox;
use crate::{
    document::spec::{
        routing_key::{KeptName, KeySources},
        AdmissionRateLimit, DecodePick, Digest, HashDepth, Needs, OverloadSwitch, Pairing,
        PlanName, PolicySpec, SpecError, ViewLists, ViewSpec, STOCK,
    },
    engine::{
        framework::Engine,
        view::{blocks_within, HashKind, Phase, RequestFacts, Role},
    },
    load::signals::SignalColumn,
    policies::cache_aware::Gates,
    stages::registry::StageRegistry,
};

#[cfg(feature = "in-process")]
#[derive(Debug, Default)]
struct BuiltFrom {
    profiles: BTreeMap<String, ProfileSpec>,
    view: ViewSpec,
    signals: BTreeMap<String, SignalSpec>,
    plugins: BTreeMap<String, NamedPlugin>,
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UnorderingScorer {
    pub(crate) binding: u32,
    pub(crate) phase: Phase,
    pub(crate) profile: u16,
    pub(crate) scorer: &'static str,
    pub(crate) by_override: bool,
}

#[cfg(feature = "in-process")]
#[derive(Debug)]
pub(crate) struct NamedProfile {
    pub(crate) binding: u32,
    pub(crate) name: Box<str>,
    /// The validated override, or `None` to use the original spec for the binding's own
    /// profile (for a pair, the name shared by prefill and decode).
    pub(crate) spec: Option<SyncBox<AppliedSpec>>,
}

/// Roles inheriting controller default overload thresholds ([`AppliedSpec::overload_roles`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverloadRoles(pub(crate) u8);

impl OverloadRoles {
    pub const NONE: Self = Self(0);
    pub const SINGLE: Self = Self(1);
    pub const PAIR: Self = Self(2);
    pub const ALL: Self = Self(3);

    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[must_use]
    pub const fn includes(self, role: Role) -> bool {
        let bit = match role {
            Role::Single => Self::SINGLE,
            Role::Prefill | Role::Decode | Role::Encode => Self::PAIR,
        };
        self.0 & bit.0 != 0
    }

    fn of(doc: &PolicySpec, sw: OverloadSwitch) -> Self {
        match sw {
            OverloadSwitch::Off => return Self::NONE,
            OverloadSwitch::Differ => return Self::ALL,
            OverloadSwitch::On => {}
        }
        let (mut pair, mut bare) = (false, false);
        for b in &doc.bindings {
            let a = b.admission.as_ref().and_then(|n| doc.admissions.get(n));
            let has = |r| a.is_some_and(|a| a.load_limits.contains_key(r));
            match b.plan.unwrap_or_default() {
                PlanName::Single => bare |= !has("single"),
                p => pair |= p.sides().iter().any(|&r| has(r)),
            }
        }
        if pair && bare {
            Self::PAIR
        } else {
            Self::ALL
        }
    }
}

/// A decision must load the gateway's vetoes, engine and generation number together from one
/// [snapshot](crate::store::StoreSnapshot::spec) so the engine and rows agree.
#[derive(Debug)]
pub struct AppliedSpec {
    engine: Engine,
    #[cfg(feature = "in-process")]
    built_from: BuiltFrom,
    digest: Option<Digest>,
    depth: HashDepth,
    named_alone: bool,
    rings_alone: bool,
    no_block: bool,
    max_block_hashes: u32,
    block_size: u32,
    #[cfg(feature = "in-process")]
    index: BTreeMap<String, IndexSpec>,
    pairing: Pairing,
    decode_pick: DecodePick,
    lists: ViewLists,
    view_headers: Box<[(Box<str>, KeptName)]>,
    key_sources: Box<[Option<KeySources>]>,
    #[cfg(feature = "in-process")]
    names_key_source: bool,
    #[cfg(feature = "in-process")]
    keyless_rings: Box<[u32]>,
    #[cfg(feature = "in-process")]
    unordering_scorers: Box<[UnorderingScorer]>,
    #[cfg(feature = "in-process")]
    unreached_preemptible: Box<[Box<str>]>,
    #[cfg(feature = "in-process")]
    unreferenced_priority_header: Option<u8>,
    #[cfg(feature = "in-process")]
    host_warns_unreached_queues: bool,
    #[cfg(feature = "in-process")]
    held_under: u64,
    #[cfg(feature = "in-process")]
    held_base: u64,
    names_target: bool,
    limits_tokens: bool,
    reads_output_limit: bool,
    #[cfg(feature = "in-process")]
    named: Box<[NamedProfile]>,
    keys_whole: bool,
    overload_switch: OverloadSwitch,
    overload_roles: OverloadRoles,
    signal_columns: Arc<[SignalColumn]>,
    #[cfg(feature = "in-process")]
    refusals: Arc<Refusals>,
    #[cfg(feature = "in-process")]
    copied: (Vec<(u32, CopySpec)>, Option<Digest>),
    #[cfg(feature = "controller")]
    copies: Option<SyncBox<AppliedSpec>>,
}

impl AppliedSpec {
    /// The generation `document` validates into ([`PolicySpec::validate`]).
    pub fn validate(document: &PolicySpec) -> Result<Self, SpecError> {
        Self::validate_with(document, &[])
    }

    /// [`Self::validate`] with the host's additional denied headers.
    pub fn validate_with(
        document: &PolicySpec,
        denied_headers: &[&str],
    ) -> Result<Self, SpecError> {
        Self::validate_in(document, &STOCK, denied_headers)
    }

    /// The caller assigns the generation; [`MemoryStore::apply`](crate::store::MemoryStore::apply)
    /// requires a strictly higher number than the current one.
    pub fn validate_in(
        document: &PolicySpec,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<Self, SpecError> {
        Self::build(document, catalog, denied_headers, || document.digest())
    }

    #[cfg(any(test, feature = "operator"))]
    pub(crate) fn validate_digested(
        document: &PolicySpec,
        digest: Digest,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<Self, SpecError> {
        Self::build(document, catalog, denied_headers, || Ok(digest))
    }

    fn build(
        document: &PolicySpec,
        catalog: &StageRegistry,
        denied_headers: &[&str],
        digest: impl FnOnce() -> Result<Digest, SpecError>,
    ) -> Result<Self, SpecError> {
        let mut checked = NamedBuilds::new();
        let purpose = if cfg!(feature = "in-process") {
            BuildFor::Application(&mut checked)
        } else {
            BuildFor::Validation
        };
        let built = document.build_for(catalog, denied_headers, purpose)?;
        let spec = Self::of(document, digest()?, built);
        #[cfg(feature = "in-process")]
        let spec = spec.naming(document, catalog, denied_headers, checked);
        #[cfg(feature = "controller")]
        let spec = if let Some(copies) = catalog
            .states_places_by_frames()
            .then(|| document.for_copies())
            .flatten()
        {
            let built = Self::validate_in(&copies, catalog, denied_headers)?;
            for (at, b) in document.bindings.iter().enumerate() {
                let Some(shadow) = &b.shadow else {
                    continue;
                };
                if shadow.labels.is_empty() {
                    return Err(SpecError::NotInBuild {
                        path: format!("bindings[{at}].shadow"),
                        what: "a `shadow` with no `labels`",
                    });
                }
            }
            let copies = Some(SyncBox::new(built));
            Self { copies, ..spec }
        } else {
            spec
        };
        Ok(spec)
    }

    fn of(
        document: &PolicySpec,
        digest: Digest,
        (engine, depth, signal_columns): Build<Engine>,
    ) -> Self {
        let key_sources = KeySources::of_bindings(document);
        let rings_alone = matches!(depth.read, HashDepth::Tokens(_))
            && !engine.needs().affinity
            && !engine.canary_places_apart()
            && document
                .bindings
                .iter()
                .all(|binding| binding.compare.is_none());
        let no_block = depth.read == HashDepth::Unread && !engine.needs().affinity;
        let overload_switch = OverloadSwitch::of(&document.bindings);
        Self {
            engine,
            #[cfg(feature = "in-process")]
            built_from: BuiltFrom {
                profiles: document.profiles.clone(),
                view: document.view.clone(),
                signals: document.signals.clone(),
                plugins: document.plugins.clone(),
            },
            digest: Some(digest),
            depth: depth.read,
            named_alone: depth.by_stage == HashDepth::Unread,
            rings_alone,
            no_block,
            signal_columns,
            max_block_hashes: document.view.max_block_hashes,
            block_size: Gates::of(None, None, document.view.block_size).block_size,
            #[cfg(feature = "in-process")]
            index: document.index.clone(),
            pairing: document.plans.pd_pair.pairing,
            decode_pick: document.plans.pd_pair.decode,
            lists: ViewLists::of(&document.view),
            view_headers: document
                .view
                .headers
                .iter()
                .map(|name| (name.as_str().into(), KeptName::of(name)))
                .collect(),
            names_target: key_sources.iter().flatten().any(KeySources::names_target),
            limits_tokens: limits_tokens(document),
            reads_output_limit: reads_output_limit(document),
            #[cfg(feature = "in-process")]
            named: Box::default(),
            keys_whole: key_sources
                .iter()
                .flatten()
                .all(KeySources::hands_values_whole),
            overload_switch,
            overload_roles: OverloadRoles::of(document, overload_switch),
            #[cfg(feature = "in-process")]
            names_key_source: key_sources.iter().any(Option::is_some),
            #[cfg(feature = "in-process")]
            keyless_rings: keyless_rings(document, &key_sources),
            #[cfg(feature = "in-process")]
            unordering_scorers: Box::default(),
            #[cfg(feature = "in-process")]
            unreached_preemptible: document.unreached_preemptible(),
            #[cfg(feature = "in-process")]
            unreferenced_priority_header: None,
            #[cfg(feature = "in-process")]
            host_warns_unreached_queues: false,
            #[cfg(feature = "in-process")]
            held_under: 0,
            #[cfg(feature = "in-process")]
            held_base: 0,
            key_sources,
            #[cfg(feature = "in-process")]
            refusals: Arc::new(Refusals::of(document)),
            #[cfg(feature = "in-process")]
            copied: document.copied_bindings(),
            #[cfg(feature = "controller")]
            copies: None,
        }
    }

    #[cfg(feature = "in-process")]
    fn naming(
        mut self,
        document: &PolicySpec,
        catalog: &StageRegistry,
        denied_headers: &[&str],
        mut checked: NamedBuilds<Engine>,
    ) -> Self {
        let Some(digest) = self.digest else {
            return self;
        };
        let mut named = Vec::new();
        for (at, binding) in document.bindings.iter().enumerate() {
            let Ok(place) = u32::try_from(at) else { break };
            if binding.profile_override != Override::Allowed {
                continue;
            }
            for name in document.profiles.keys() {
                let spec = if document.is_own_profile(at, name) {
                    None
                } else {
                    let Some((rewritten, mut built)) =
                        document.named_build(at, name, catalog, denied_headers, &mut checked)
                    else {
                        continue;
                    };
                    built.0.inherit_overload_rules(&self.engine);
                    let mut variant = Self::of(&rewritten, digest, built);
                    variant.refusals = Arc::clone(&self.refusals);
                    Some(variant)
                };
                named.push(NamedProfile {
                    binding: place,
                    name: name.as_str().into(),
                    spec: spec.map(SyncBox::new),
                });
            }
        }
        self.named = named.into_boxed_slice();
        self.unordering_scorers = unordering_scorers(document, &self.engine, &self.named);
        self.unreferenced_priority_header =
            unreferenced_priority_header(document, &self.engine, catalog);
        self.host_warns_unreached_queues = catalog
            .callers()
            .is_some_and(Callers::warns_of_unreached_queues);
        self
    }

    /// Generation zero, which a store holds before any spec is applied and which declines every
    /// decision.
    #[must_use]
    pub fn unbound() -> Self {
        Self {
            engine: Engine::new(Vec::new(), Vec::new(), 0, Needs::default()),
            #[cfg(feature = "in-process")]
            built_from: BuiltFrom::default(),
            digest: None,
            depth: HashDepth::Unread,
            named_alone: true,
            rings_alone: false,
            no_block: true,
            signal_columns: Arc::default(),
            max_block_hashes: ViewSpec::default().max_block_hashes,
            block_size: Gates::default().block_size,
            #[cfg(feature = "in-process")]
            index: BTreeMap::new(),
            pairing: Pairing::default(),
            decode_pick: DecodePick::default(),
            lists: ViewLists::default(),
            view_headers: Box::default(),
            key_sources: Box::default(),
            #[cfg(feature = "in-process")]
            names_key_source: false,
            #[cfg(feature = "in-process")]
            keyless_rings: Box::default(),
            #[cfg(feature = "in-process")]
            unordering_scorers: Box::default(),
            #[cfg(feature = "in-process")]
            unreached_preemptible: Box::default(),
            #[cfg(feature = "in-process")]
            unreferenced_priority_header: None,
            #[cfg(feature = "in-process")]
            host_warns_unreached_queues: false,
            #[cfg(feature = "in-process")]
            held_under: 0,
            #[cfg(feature = "in-process")]
            held_base: 0,
            names_target: false,
            limits_tokens: false,
            reads_output_limit: false,
            #[cfg(feature = "in-process")]
            named: Box::default(),
            keys_whole: true,
            overload_switch: OverloadSwitch::On,
            overload_roles: OverloadRoles::ALL,
            #[cfg(feature = "in-process")]
            refusals: Arc::default(),
            #[cfg(feature = "in-process")]
            copied: Default::default(),
            #[cfg(feature = "controller")]
            copies: None,
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn take_copies(&mut self) -> Option<Self> {
        self.copies.take().map(SyncBox::into_inner)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn refusals(&self) -> &Refusals {
        &self.refusals
    }

    /// The resolved signals, for building cells in the order expected by
    /// [`StageBuild::signal_column`](crate::stages::StageBuild::signal_column).
    pub fn signal_columns(&self) -> &[SignalColumn] {
        &self.signal_columns
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn shared_signal_columns(&self) -> Arc<[SignalColumn]> {
        Arc::clone(&self.signal_columns)
    }

    #[must_use]
    pub fn generation(&self) -> u64 {
        self.engine.generation()
    }

    /// [`PolicySpec::digest`] of the validated spec, or `None` if unbound.
    #[must_use]
    pub fn digest(&self) -> Option<Digest> {
        self.digest
    }

    #[must_use]
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// Binding or profile paths and roles that ask for overload handling without a load limit in
    /// the document this generation was built from.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn overload_without_load_limits(
        &self,
        document: &PolicySpec,
    ) -> Vec<(String, &'static str)> {
        document.overload_without_load_limits(&self.engine, |at| {
            let first = self
                .named
                .partition_point(|entry| (entry.binding as usize) < at);
            self.named[first..]
                .iter()
                .take_while(move |entry| entry.binding as usize == at)
                .filter(|entry| entry.spec.is_some())
                .map(|entry| entry.name.as_ref())
        })
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn share_sessions(&mut self, table: Arc<SessionTable>) {
        let named = self.named.iter_mut();
        for spec in named.filter_map(|named| named.spec.as_deref_mut()) {
            spec.engine.share_sessions(Arc::clone(&table));
        }
        self.engine.share_sessions(table);
    }

    /// Call once when installing the generation, after its own [`Self::keep_from`]; variants not
    /// reusing this generation's stages are discarded, as only these receive lease updates.
    #[cfg(feature = "in-process")]
    pub(crate) fn take_named(&mut self) -> Vec<NamedProfile> {
        let mut named = std::mem::take(&mut self.named).into_vec();
        named.retain_mut(|named| {
            let Some(spec) = named.spec.as_deref_mut() else {
                return true;
            };
            // Before the keep, else the count its own admission reads takes over the one a kept
            // profile reads, and the check below drops the variant.
            spec.engine.share_admitted(&self.engine);
            spec.engine.keep_from(&self.engine, |_| true, false);
            let (kept, own) = (spec.engine.profiles(), self.engine.profiles());
            let same = kept.len() == own.len()
                && kept
                    .iter()
                    .zip(own)
                    .all(|(kept, own)| Arc::ptr_eq(kept, own));
            if same {
                spec.engine.share_sent_credits(&self.engine);
            }
            same
        });
        named
    }

    /// Call [`Engine::keep_from`] even when no profile qualifies, so a rebuilt stage of the same
    /// name can take over notifications through the end of in-flight leases.
    #[cfg(feature = "in-process")]
    pub(crate) fn keep_from(&mut self, standing: &Self) {
        let (new, old) = (&self.built_from, &standing.built_from);
        let read_alike = new.view.same_for_stages(&old.view) && new.signals == old.signals;
        let moved = |stage: &str| new.plugins.get(stage) != old.plugins.get(stage);
        let same = |name: &str| {
            let block = new.profiles.get(name);
            let names_moved = block.is_some_and(|p| {
                let filters = p.filter.iter().map(|stage| stage.name());
                let scorers = p.score.iter().map(|stage| stage.name());
                filters.chain(scorers).chain([p.pick.name()]).any(moved)
            });
            read_alike && block.is_some() && block == old.profiles.get(name) && !names_moved
        };
        self.engine.keep_from(&standing.engine, same, true);
    }

    /// Fallback block size in tokens when neither the request nor a record specifies one.
    #[must_use]
    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    #[cfg(any(feature = "follower", feature = "controller"))]
    #[inline]
    pub(crate) const fn view_block_size(&self) -> Option<u32> {
        self.built_from.view.block_size
    }

    /// The binding whose `shadow` gets copies of `model`'s requests, by its place, and that.
    #[cfg(feature = "in-process")]
    pub(crate) fn copied_under(&self, model: &str) -> Option<(u32, &CopySpec)> {
        let at = self.engine.binding_position(model, Phase::Single)?;
        let copied = &self.copied.0;
        let own = copied.binary_search_by_key(&at, |(copied, _)| *copied);
        Some((at, &copied.get(own.ok()?)?.1))
    }

    /// What tells the sets of workers that the `shadow`s name from another document's.
    #[cfg(feature = "in-process")]
    pub(crate) fn copied_sets(&self) -> Option<Digest> {
        self.copied.1
    }

    /// Those sets, and whether `worker` is of one. It looks each label up, so ask at a join alone.
    #[cfg(feature = "in-process")]
    pub(crate) fn side_of(&self, worker: &dyn Worker) -> Option<(Digest, bool)> {
        let (copied, sets) = &self.copied;
        let held = &worker.metadata().spec.labels;
        let met = |label: &String| {
            #[cfg(test)]
            crate::tests::note_label_read();
            let (key, value) = selector(label);
            held.get(key)
                .is_some_and(|held| value.is_none_or(|value| value == held))
        };
        let of_one = |(_, shadow): &(u32, CopySpec)| {
            !shadow.labels.is_empty() && shadow.labels.iter().all(met)
        };
        sets.map(|sets| (sets, copied.iter().any(of_one)))
    }

    /// The peer reads of `model`'s index settings, or the default where they write none.
    #[cfg(feature = "in-process")]
    pub(crate) fn peer_reads_for(&self, model: &str) -> &PeerReadSpec {
        static DEFAULT: PeerReadSpec = PeerReadSpec::DEFAULT;
        index_matching(&self.index, model)
            .and_then(|(_, spec)| spec.peer_reads.as_ref())
            .unwrap_or(&DEFAULT)
    }

    /// The most specific matching index settings, or the default.
    #[cfg(feature = "in-process")]
    pub(crate) fn index_for(&self, model: &str) -> IndexSpec {
        index_matching(&self.index, model)
            .map(|(_, spec)| spec.clone())
            .unwrap_or_default()
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn boundaries(&self) -> &[u32] {
        &self.built_from.view.boundaries
    }

    /// The view's per-request cap on prefix hashes (see [`Self::block_hashes_read`]).
    #[must_use]
    pub fn max_block_hashes(&self) -> usize {
        usize::try_from(self.max_block_hashes).unwrap_or(usize::MAX)
    }

    /// A zero block size counts as one; the caller checks whether a hash index entry exists.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn boundaries_past_hashes(&self) -> Vec<u32> {
        let block = self.block_size().max(1);
        let most = u32::try_from(self.max_block_hashes()).unwrap_or(u32::MAX);
        self.boundaries()
            .iter()
            .copied()
            .filter(|boundary| boundary / block > most)
            .collect()
    }

    /// Pass the request's block size in tokens for token hashes or bytes for text hashes; zero
    /// selects the view's block size.
    #[must_use]
    pub fn block_hashes_read(&self, kind: HashKind, block_size: u32) -> usize {
        let needs = self.needs();
        let declared = match kind {
            HashKind::Token => needs.token_hashes,
            HashKind::Text => needs.text_hashes,
        };
        if !declared {
            return 0;
        }
        let blocks = match self.depth {
            HashDepth::Unread => 0,
            HashDepth::Tokens(tokens) => {
                let block_size = if block_size > 0 {
                    block_size
                } else {
                    self.block_size
                };
                blocks_within(tokens, kind, block_size).min(self.max_block_hashes)
            }
            HashDepth::Whole => self.max_block_hashes,
        };
        usize::try_from(blocks).unwrap_or(usize::MAX)
    }

    #[cfg_attr(
        not(feature = "in-process"),
        expect(dead_code, reason = "the engine's own placing call reads it")
    )]
    pub(crate) const fn hashes_named_alone(&self) -> bool {
        self.named_alone
    }

    /// For a pair, both sides must be placed to skip hashing.
    #[cfg_attr(
        not(feature = "in-process"),
        expect(dead_code, reason = "the engine's own placing call reads it")
    )]
    pub(crate) const fn hashes_keyed_on_rings_alone(&self) -> bool {
        self.rings_alone
    }

    #[cfg_attr(
        not(feature = "in-process"),
        expect(dead_code, reason = "the engine's own placing call reads it")
    )]
    pub(crate) const fn reads_no_block(&self) -> bool {
        self.no_block
    }

    /// Inputs the host must supply (see [`Engine::needs`]).
    #[must_use]
    pub fn needs(&self) -> Needs {
        self.engine.needs()
    }

    /// Returns sources only if identical across matching bindings through the first unconditional
    /// match; no match or no source yields `None`.
    #[must_use]
    pub fn key_sources_for(&self, model: &str, phase: Phase) -> Option<&KeySources> {
        match self.engine.binding_position(model, phase) {
            Some(at) => self.key_sources_at(at),
            None => self.key_sources_alike(model, phase),
        }
    }

    #[cold]
    #[inline(never)]
    fn key_sources_alike(&self, model: &str, phase: Phase) -> Option<&KeySources> {
        if !self.engine.matches_requests() {
            return None;
        }
        let named = |at: usize| self.key_sources.get(at).and_then(Option::as_ref);
        let mut places = self.engine.taker_places(model, phase);
        let first = named(places.next()?)?;
        places.all(|at| named(at) == Some(first)).then_some(first)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn key_sources_by_lookup(&self, model: &str, phase: Phase) -> Option<&KeySources> {
        let at = self.engine.binding_position(model, phase)?;
        self.key_sources_at(at)
    }

    /// Hosts deriving keys this way must set [`StageRegistry::keying_by_binding`] and set model,
    /// phase, prompt sizes, tenant, priority, visible headers and any uncached token estimate
    /// inputs a binding matches on first.
    #[must_use]
    pub fn key_sources_of(&self, facts: &RequestFacts<'_>) -> Option<&KeySources> {
        let at = self.engine.binding_position_of(facts, facts.phase)?;
        self.key_sources_at(at)
    }

    pub(crate) fn key_sources_at(&self, at: u32) -> Option<&KeySources> {
        self.key_sources.get(usize::try_from(at).ok()?)?.as_ref()
    }

    #[cfg(feature = "in-process")]
    pub(crate) const fn names_key_source(&self) -> bool {
        self.names_key_source
    }

    /// Without a key, a `consistent-hash` ring with no `prefix_tokens` scores every worker zero
    /// and places nothing for the binding.
    #[cfg(feature = "in-process")]
    pub(crate) fn keyless_rings(&self) -> &[u32] {
        &self.keyless_rings
    }

    /// Bindings and sides whose scorer returns `false` from `Scorer::orders_at` for that phase.
    #[cfg(feature = "in-process")]
    pub(crate) fn unordering_scorers(&self) -> &[UnorderingScorer] {
        &self.unordering_scorers
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn unreached_preemptible(&self) -> &[Box<str>] {
        &self.unreached_preemptible
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn unreferenced_priority_header(&self) -> Option<(u8, &str)> {
        let index = self.unreferenced_priority_header?;
        let (header, _) = self.view_headers.get(usize::from(index))?;
        Some((index, header))
    }

    #[cfg(feature = "in-process")]
    pub(crate) const fn host_warns_unreached_queues(&self) -> bool {
        self.host_warns_unreached_queues
    }

    /// Zero when unheld; build and read each list's value under this number.
    #[cfg(feature = "in-process")]
    pub(crate) const fn held_under(&self) -> u64 {
        self.held_under
    }

    #[cfg(feature = "in-process")]
    pub(crate) const fn held_base(&self) -> u64 {
        self.held_base
    }

    /// Call once when the engine takes the generation (see [`Self::held_under`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn hold_under(&mut self, number: u64, base: u64) {
        self.held_under = number;
        self.held_base = base;
        if let Some(admitted) = self.engine.admitted() {
            admitted.held_under(base);
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn issues_session_ids(&self) -> bool {
        let mut sources = self.key_sources.iter().flatten();
        sources.any(|sources| sources.issues().is_some())
    }

    /// Where true, a host that needs the body to identify the binding by model must keep every
    /// request body readable while this generation is in force.
    #[must_use]
    pub fn reads_request_id(&self) -> bool {
        let mut sources = self.key_sources.iter().flatten();
        sources.any(KeySources::reads_rid)
    }

    /// Whether any key source sets [`KeySourceSpec::target`]; when false, a host need not read
    /// headers for a target.
    #[must_use]
    pub fn names_target(&self) -> bool {
        self.names_target
    }

    /// Where true, a host passing less than the body as the prompt must supply the size
    /// separately (`Stated::sized`) for every request in this generation.
    #[must_use]
    pub const fn limits_tokens(&self) -> bool {
        self.limits_tokens
    }

    /// Where true, a host must read each request body for its output token limit.
    #[must_use]
    pub const fn reads_output_limit(&self) -> bool {
        self.reads_output_limit
    }

    /// The unbound generation and a spec with no bindings both default to on.
    #[must_use]
    pub fn overload_switch(&self) -> OverloadSwitch {
        self.overload_switch
    }

    /// Roles inheriting controller default overload thresholds: `NONE` when `overload_switch()` is
    /// `Off`, `PAIR` when `On` with pair `load_limits` beside a bare `single` binding, else `ALL`.
    #[must_use]
    pub const fn overload_roles(&self) -> OverloadRoles {
        self.overload_roles
    }

    /// The spec's `plans.pd-pair.pairing` mode for deriving a model's pair classes.
    #[must_use]
    pub fn pairing(&self) -> Pairing {
        self.pairing
    }

    /// Under [`DecodePick::AfterPrefill`], a host that sends decode after prefill sets
    /// [`Constraints::decode_later`](crate::engine::view::Constraints::decode_later) and asks for
    /// decode again once prefill answers.
    #[must_use]
    pub fn decode_pick(&self) -> DecodePick {
        self.decode_pick
    }

    /// Lists used to build worker candidate rows.
    #[must_use]
    pub fn lists(&self) -> &ViewLists {
        &self.lists
    }

    /// Headers stages may read, in `view.headers` order.
    pub fn view_headers(&self) -> impl Iterator<Item = &str> {
        self.view_headers.iter().map(|(name, _)| &**name)
    }

    #[cfg_attr(
        not(feature = "in-process"),
        expect(dead_code, reason = "the engine's own placing call reads it")
    )]
    pub(crate) fn view_headers_kept(&self) -> impl Iterator<Item = (&str, &KeptName)> {
        self.view_headers.iter().map(|(name, kept)| (&**name, kept))
    }

    #[cfg_attr(
        not(feature = "in-process"),
        expect(dead_code, reason = "the engine's own placing call reads it")
    )]
    pub(crate) const fn hands_keys_whole(&self) -> bool {
        self.keys_whole
    }
}

fn limits_tokens(document: &PolicySpec) -> bool {
    let of_tokens = AdmissionRateLimit::counts_tokens;
    let mut admissions = document.admissions.iter();
    admissions.any(|(name, admission)| {
        document.names_admission(name) && admission.rate_limits.iter().any(of_tokens)
    })
}

fn reads_output_limit(doc: &PolicySpec) -> bool {
    use super::spec::{AdmissionLoadLimit as Lim, FilterSpec, FilterStage};
    let out = Lim::REQUEST_MAX_OUTPUT_TOKENS;
    let has = |l: &Lim| l.metrics.iter().any(|m| m.name == out);
    doc.admissions
        .iter()
        .any(|(n, a)| doc.names_admission(n) && a.load_limits.values().flatten().any(has))
        || {
            let has = |l: &super::spec::CapacityLimit| l.metrics.iter().any(|m| m.name == out);
            let limits = |f: &FilterSpec| match f {
                FilterSpec::Params(FilterStage::HasCapacity(c)) => c.limits.iter().any(has),
                _ => false,
            };
            // The bindings' reach allocates: it is read only where a profile states such a limit.
            let mut reached = None;
            doc.profiles.iter().any(|(n, p)| {
                p.filter.iter().any(limits)
                    && reached.get_or_insert_with(|| doc.reached_profiles())(n)
            })
        }
}

/// Exclude the `epd` encode side even for shadows and canaries. Its ring places
/// each item by content regardless of the request key.
#[cfg(feature = "in-process")]
fn keyed_profiles(binding: &BindingSpec) -> Vec<&str> {
    fn keyed<'a>((side, name): (&str, &'a str)) -> Option<&'a str> {
        (side != "encode").then_some(name)
    }
    fn keyed_of(named: &ProfileNames) -> impl Iterator<Item = &str> {
        named
            .one()
            .into_iter()
            .chain(named.sides().filter_map(keyed))
    }
    let mut names: Vec<&str> = binding.profile.iter().flat_map(keyed_of).collect();
    match &binding.compare {
        Some(ShadowSpec::Profile(name)) => names.push(name),
        Some(ShadowSpec::Sides(sides)) => {
            let sides = sides
                .iter()
                .map(|(side, name)| (side.as_str(), name.as_str()));
            names.extend(sides.filter_map(keyed));
        }
        None => {}
    }
    if let Some(canary) = &binding.canary {
        names.extend(keyed_of(&canary.profile));
    }
    names
}

#[cfg(feature = "in-process")]
fn keyless_rings(document: &PolicySpec, key_sources: &[Option<KeySources>]) -> Box<[u32]> {
    let by_key_alone = |name: &str| {
        let stages = document.profiles.get(name).map(|profile| &profile.score);
        stages.into_iter().flatten().any(|stage| match stage {
            ScoreSpec::Params(ScoreStage::ConsistentHash(ring)) => ring.prefix_tokens.is_none(),
            bare => bare.name() == "consistent-hash",
        })
    };
    let keyless = |binding: &BindingSpec| keyed_profiles(binding).into_iter().any(by_key_alone);
    let bindings = document.bindings.iter().zip(key_sources).enumerate();
    let places = bindings.filter(|(_, (binding, sources))| sources.is_none() && keyless(binding));
    places
        .filter_map(|(at, _)| u32::try_from(at).ok())
        .collect()
}

#[cfg(feature = "in-process")]
fn unordering_scorers(
    document: &PolicySpec,
    engine: &Engine,
    named: &[NamedProfile],
) -> Box<[UnorderingScorer]> {
    let profiles = engine.profiles();
    let inert = |p: &Arc<Profile>| {
        p.scorers
            .iter()
            .any(|s| PHASES.iter().any(|&phase| !s.scorer.orders_at(phase)))
    };
    if document.is_for_copies() || !profiles.iter().any(inert) {
        return Box::default();
    }
    let mut scratch = Vec::new();
    let mut by_name = BTreeMap::new();
    for (idx, p) in profiles.iter().enumerate() {
        let Ok(idx) = u16::try_from(idx) else { break };
        if !inert(p) {
            continue;
        }
        let per_phase: [Box<[&'static str]>; 4] = PHASES.map(|phase| {
            scratch.clear();
            scratch.extend(
                p.scorers
                    .iter()
                    .filter(|s| !s.scorer.orders_at(phase))
                    .map(|s| s.scorer.name()),
            );
            scratch.sort_unstable();
            scratch.dedup();
            scratch.as_slice().into()
        });
        by_name.insert(p.name.as_str(), (idx, per_phase));
    }
    let mut places = Vec::new();
    let side_phase = |side: &str| PHASES.into_iter().find(|phase| phase.name() == side);
    let mut mark = |binding: u32, phase: Phase, name: &str, by_override: bool| {
        let Some((profile, per_phase)) = by_name.get(name) else {
            return;
        };
        for &scorer in &per_phase[slot(phase)] {
            places.push(UnorderingScorer {
                binding,
                phase,
                profile: *profile,
                scorer,
                by_override,
            });
        }
    };
    if document.bindings.is_empty() {
        if let Some(p) = profiles.first() {
            mark(0, Phase::Single, &p.name, false);
        }
    }
    for (at, b) in document.bindings.iter().enumerate() {
        let Ok(at) = u32::try_from(at) else { break };
        for names in b.profile.iter().chain(b.canary.iter().map(|c| &c.profile)) {
            if let Some(n) = names.one() {
                mark(at, Phase::Single, n, false);
            }
            for (p, n) in names.sides().filter_map(|(s, n)| Some((side_phase(s)?, n))) {
                mark(at, p, n, false);
            }
        }
        match &b.compare {
            Some(ShadowSpec::Profile(n)) => mark(at, Phase::Single, n, false),
            Some(ShadowSpec::Sides(sides)) => {
                for (p, n) in sides.iter().filter_map(|(s, n)| Some((side_phase(s)?, n))) {
                    mark(at, p, n, false);
                }
            }
            None => {}
        }
        let first = named.partition_point(|e| e.binding < at);
        let phases: &[Phase] = if b.plan.unwrap_or_default() == PlanName::Single {
            &[Phase::Single]
        } else {
            &[Phase::Prefill, Phase::Decode]
        };
        for entry in named[first..].iter().take_while(|e| e.binding == at) {
            if entry.spec.is_some() {
                phases.iter().for_each(|&p| mark(at, p, &entry.name, true));
            }
        }
    }
    places.sort_unstable_by_key(|h| {
        (
            h.binding,
            h.phase.name(),
            h.profile,
            h.scorer,
            h.by_override,
        )
    });
    places.dedup_by(|a, b| {
        (a.binding, a.phase, a.profile, a.scorer) == (b.binding, b.phase, b.profile, b.scorer)
    });
    places.into_boxed_slice()
}

#[cfg(feature = "in-process")]
fn unreferenced_priority_header(
    document: &PolicySpec,
    engine: &Engine,
    catalog: &StageRegistry,
) -> Option<u8> {
    if document.is_for_copies() || document.view.headers.is_empty() {
        return None;
    }
    let header = document.view.priority.header.as_str();
    let index = document.view.headers.iter().position(|h| h == header)?;
    let position = u8::try_from(index).ok()?;
    let key_reads = document.view.routing_key.as_ref().is_some_and(|block| {
        block
            .sources
            .iter()
            .any(|source| source.header.as_deref() == Some(header))
    });
    let binding_reads = document.bindings.iter().any(|binding| {
        binding
            .matcher
            .header
            .as_ref()
            .is_some_and(|h| h.name == header)
            || binding
                .canary
                .as_ref()
                .and_then(|canary| canary.header.as_ref())
                .is_some_and(|h| h.name == header)
    });
    let plugin_reads = document
        .plugins
        .keys()
        .any(|name| catalog.plugin_exposes_header(name, position));
    let added_reads = engine.profiles().iter().any(|profile| {
        let custom = |name: &str, built_in: &[&str]| {
            !built_in.contains(&name) && !document.plugins.contains_key(name)
        };
        profile
            .filters
            .iter()
            .any(|stage| custom(stage.name(), &FILTERS) && stage.needs().headers)
            || profile
                .scorers
                .iter()
                .any(|stage| custom(stage.scorer.name(), SCORERS) && stage.scorer.needs().headers)
            || (custom(profile.picker.name(), &PICKERS) && profile.picker.needs().headers)
    });
    if key_reads || binding_reads || plugin_reads || added_reads {
        return None;
    }
    Some(position)
}

#[cfg(test)]
#[path = "../../tests/unit/document/applied/tests.rs"]
mod tests;
