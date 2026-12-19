//! [`AppliedSpec`] pairs one generation's engine with the settings its host needs.

#[cfg(feature = "in-process")]
use std::collections::BTreeMap;
use std::sync::Arc;

use super::{Build, BuildFor, NamedBuilds};
#[cfg(doc)]
use crate::document::spec::KeySourceSpec;
#[cfg(feature = "in-process")]
use crate::document::spec::{
    index_matching, BindingSpec, IndexSpec, NamedPlugin, Override, ProfileNames, ProfileSpec,
    ScoreSpec, ScoreStage, ShadowSpec, SignalSpec,
};
#[cfg(feature = "in-process")]
use crate::engine::{sticky_sessions::SessionTable, Refusals};
use crate::{
    document::spec::{
        routing_key::{KeptName, KeySources},
        AdmissionRateLimit, DecodePick, Digest, HashDepth, Needs, OverloadSwitch, Pairing,
        PolicySpec, SpecError, ViewLists, ViewSpec, STOCK,
    },
    engine::{
        framework::Engine,
        view::{blocks_within, HashKind, Phase, RequestFacts},
    },
    load::signals::SignalColumn,
    policies::cache_aware::Gates,
    stages::registry::StageRegistry,
};

/// Inputs to [`AppliedSpec::keep_from`]'s check for reusable stages.
#[cfg(feature = "in-process")]
#[derive(Debug, Default)]
struct BuiltFrom {
    profiles: BTreeMap<String, ProfileSpec>,
    view: ViewSpec,
    signals: BTreeMap<String, SignalSpec>,
    plugins: BTreeMap<String, NamedPlugin>,
}

/// A profile a request may name under `override: allowed` (see [`AppliedSpec::take_named`]).
#[cfg(feature = "in-process")]
#[derive(Debug)]
pub(crate) struct NamedProfile {
    /// The binding's place in the document.
    pub(crate) binding: u32,
    pub(crate) name: Box<str>,
    /// The validated override, or `None` to use the original spec for the binding's own
    /// profile (for a pair, the name shared by prefill and decode).
    pub(crate) spec: Option<AppliedSpec>,
}

/// One policy generation. A decision must load the gateway's vetoes, engine and generation
/// number together from one [snapshot](crate::store::StoreSnapshot::spec) so the engine
/// and rows agree. The engine alone holds the spec's generation number. The same load
/// gives the digest, identifying which spec a replica runs at that generation.
///
/// Only validation turns a spec into a generation. The store starts [unbound](Self::unbound),
/// without a spec to validate.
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
    unreached_preemptible: Box<[Box<str>]>,
    #[cfg(feature = "in-process")]
    held_under: u64,
    #[cfg(feature = "in-process")]
    held_base: u64,
    names_target: bool,
    limits_tokens: bool,
    #[cfg(feature = "in-process")]
    named: Box<[NamedProfile]>,
    keys_whole: bool,
    overload_switch: OverloadSwitch,
    signal_columns: Arc<[SignalColumn]>,
    #[cfg(feature = "in-process")]
    refusals: Arc<Refusals>,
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

    /// [`Self::validate_with`] using `catalog`, including stages registered by the host.
    /// The caller assigns the generation. Omitting it validates as zero, but
    /// [`MemoryStore::apply`](crate::store::MemoryStore::apply) requires a strictly higher
    /// number than the current one.
    pub fn validate_in(
        document: &PolicySpec,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<Self, SpecError> {
        Self::build(document, catalog, denied_headers, || document.digest())
    }

    /// [`Self::validate_in`] with the digest the caller already computed for `document`,
    /// so comparing and applying the spec need only one digest computation.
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
                .all(|binding| binding.shadow.is_none());
        let no_block = depth.read == HashDepth::Unread && !engine.needs().affinity;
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
            #[cfg(feature = "in-process")]
            named: Box::default(),
            keys_whole: key_sources
                .iter()
                .flatten()
                .all(KeySources::hands_values_whole),
            overload_switch: OverloadSwitch::of(&document.bindings),
            #[cfg(feature = "in-process")]
            names_key_source: key_sources.iter().any(Option::is_some),
            #[cfg(feature = "in-process")]
            keyless_rings: keyless_rings(document, &key_sources),
            #[cfg(feature = "in-process")]
            unreached_preemptible: document.unreached_preemptible(),
            #[cfg(feature = "in-process")]
            held_under: 0,
            #[cfg(feature = "in-process")]
            held_base: 0,
            key_sources,
            #[cfg(feature = "in-process")]
            refusals: Arc::new(Refusals::of(document)),
        }
    }

    /// For each binding allowing overrides, check each other profile once with the same
    /// registry and denied headers ([`PolicySpec::named_build`]). An override bypasses the
    /// canary and replaces both prefill and decode for a pair, leaving `epd` encode intact.
    /// Omit invalid choices such as shadows, which cannot serve live traffic. Requests naming
    /// them are declined. Unchanged admission rules and assignments allow one refusal table.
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
                    spec,
                });
            }
        }
        self.named = named.into_boxed_slice();
        self
    }

    /// The store's only generation zero, before any spec is applied. With no profiles or
    /// bindings, it declines each decision as it would for an unmatched model.
    /// The default pair rules apply.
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
            unreached_preemptible: Box::default(),
            #[cfg(feature = "in-process")]
            held_under: 0,
            #[cfg(feature = "in-process")]
            held_base: 0,
            names_target: false,
            limits_tokens: false,
            #[cfg(feature = "in-process")]
            named: Box::default(),
            keys_whole: true,
            overload_switch: OverloadSwitch::On,
            #[cfg(feature = "in-process")]
            refusals: Arc::default(),
        }
    }

    /// Admission refusal responses prepared at validation, by binding position.
    /// The unbound generation responds as if no `refusal` block were specified.
    #[cfg(feature = "in-process")]
    pub(crate) fn refusals(&self) -> &Refusals {
        &self.refusals
    }

    /// Use these resolved signals to build cells in the order expected by
    /// [`StageBuild::signal_column`](crate::stages::StageBuild::signal_column).
    /// Each index is the signal's column number. Empty if unbound or no signals were declared.
    pub fn signal_columns(&self) -> &[SignalColumn] {
        &self.signal_columns
    }

    /// Shared [`Self::signal_columns`] for converting reports in worker lists.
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

    /// Binding or profile paths and roles that ask for overload handling
    /// without a load limit in the document this generation was built from.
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

    /// Use the host engine's longer-lived session table for reads and pins.
    /// Named profiles must share it because they use the same keys.
    #[cfg(feature = "in-process")]
    pub(crate) fn share_sessions(&mut self, table: Arc<SessionTable>) {
        let named = self.named.iter_mut();
        for spec in named.filter_map(|named| named.spec.as_mut()) {
            spec.engine.share_sessions(Arc::clone(&table));
        }
        self.engine.share_sessions(table);
    }

    /// Take the allowed profiles in binding position then name order for two successive searches.
    /// Call once when installing the generation, after its own [`Self::keep_from`].
    ///
    /// Each variant must reuse this generation's stage objects and state for every profile.
    /// Discard variants that fail this check, as can happen with a host factory that builds
    /// a different stage on each call. Requests naming a discarded variant are declined.
    /// Only this generation's stages receive lease updates, so separate stages could see a
    /// lease issued without hearing its end.
    ///
    /// Variants share admissions. The binding's load limits still apply and can hold a
    /// request regardless of the profile it names.
    #[cfg(feature = "in-process")]
    pub(crate) fn take_named(&mut self) -> Vec<NamedProfile> {
        let mut named = std::mem::take(&mut self.named).into_vec();
        named.retain_mut(|named| {
            let Some(spec) = named.spec.as_mut() else {
                return true;
            };
            spec.keep_from(self);
            spec.engine.share_admitted(&self.engine);
            let (kept, own) = (spec.engine.profiles(), self.engine.profiles());
            kept.len() == own.len()
                && kept
                    .iter()
                    .zip(own)
                    .all(|(kept, own)| Arc::ptr_eq(kept, own))
        });
        named
    }

    /// A profile can reuse `standing`'s stages and state only if its name and definition
    /// match. A changed plugin entry rules out reuse only for profiles naming that plugin.
    /// Signal changes prevent all reuse of profiles. So do view changes outside the fields
    /// ignored by [`ViewSpec::same_for_stages`]. Factories receive no header list, priority
    /// table or routing key settings. Built-in stages also ignore them at build time. Stages
    /// use header positions, priority numbers and keys derived under the deciding spec.
    ///
    /// Call [`Engine::keep_from`] even when no profile qualifies. If a plugin outlives its
    /// stage, a rebuilt stage of the same name can take over notifications through the end
    /// of in-flight leases. Registries that may build different stages under one name prevent
    /// stage reuse across them. Send counts carry over under matching settings.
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
        self.engine.keep_from(&standing.engine, same);
    }

    /// Fallback block size in tokens when neither the request nor a record specifies one.
    #[must_use]
    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    /// Explicit `view.block_size` from the spec, or `None` when omitted.
    #[cfg(any(feature = "follower", feature = "controller"))]
    #[inline]
    pub(crate) const fn view_block_size(&self) -> Option<u32> {
        self.built_from.view.block_size
    }

    /// The most specific matching index settings, or the default.
    #[cfg(feature = "in-process")]
    pub(crate) fn index_for(&self, model: &str) -> IndexSpec {
        index_matching(&self.index, model)
            .map(|(_, spec)| spec.clone())
            .unwrap_or_default()
    }

    /// Ascending token boundaries where a hash index keys a request's head.
    #[cfg(feature = "in-process")]
    pub(crate) fn boundaries(&self) -> &[u32] {
        &self.built_from.view.boundaries
    }

    /// The view's per-request cap on prefix hashes (see [`Self::block_hashes_read`]).
    #[must_use]
    pub fn max_block_hashes(&self) -> usize {
        usize::try_from(self.max_block_hashes).unwrap_or(usize::MAX)
    }

    /// Ascending token boundaries whose whole block count at the spec's block size exceeds
    /// [`Self::max_block_hashes`]. A zero block size counts as one. The caller checks
    /// whether a hash index entry exists. This method reads no index entries.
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

    /// The host hashes this many prefix blocks if available and passes only that prefix
    /// of a longer list. Pass the request's block size in tokens for token hashes or bytes
    /// for text hashes. Zero selects the view's block size.
    ///
    /// An undeclared kind reads zero regardless of the other kind's depth
    /// ([`Needs::token_hashes`], [`Needs::text_hashes`]). A stage declaring hashes without
    /// a depth raises the generation's read to [`Self::max_block_hashes`]. Otherwise use
    /// the deepest ring prefix (`prefix_tokens` or view boundary, in tokens), counting
    /// whole blocks as the key does and respecting the same cap.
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

    /// True if no stage reads hashes directly. The holders lookup reads them for
    /// prefix affinity, and nothing reads them if no stage declares them.
    /// When `leaves_hashes` allows it, placement defers hashing until the lookup needs
    /// the list. Token IDs or text that fit the request size give the same size with or
    /// without the list (`HashDepths`). A lent tree match or placement map needs no list,
    /// but without `Prompt::entry` a lent map still incurs hashing at request creation
    /// when the holders lookup would read hashes.
    #[cfg_attr(
        not(feature = "in-process"),
        expect(dead_code, reason = "the engine's own placing call reads it")
    )]
    pub(crate) const fn hashes_named_alone(&self) -> bool {
        self.named_alone
    }

    /// True for a prefix depth if no stage needs affinity, no binding names a shadow and
    /// no canary uses separate ring positions.
    /// Only prefix rings read to a depth. Other hash readers need the whole list.
    /// Affinity lookups can read hashes regardless of stage declarations. With any shadow
    /// or a canary that uses its own positions, the lender may place the live heads while
    /// another profile still needs blocks for its own ring.
    ///
    /// A prefix ring needs no hashes for heads the caller already placed
    /// ([`RequestFacts::ring_positions`](crate::engine::RequestFacts::ring_positions)).
    /// For a pair, both sides must be placed to skip hashing.
    #[cfg_attr(
        not(feature = "in-process"),
        expect(dead_code, reason = "the engine's own placing call reads it")
    )]
    pub(crate) const fn hashes_keyed_on_rings_alone(&self) -> bool {
        self.rings_alone
    }

    /// True when [`Self::block_hashes_read`] is zero for all kinds and sizes because no
    /// stage declares hashes, and no stage needs affinity. Even without declared hashes,
    /// the holders lookup needs the block size to count blocks. Depth and needs cover all
    /// profiles, including shadows and plugin stages, so no separate shadow check is needed.
    /// Placement records prompt sizes without hashing, looking up the model's block size
    /// or writing a block size into the request facts.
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

    /// Routing key sources for the first binding matching `model` and `phase`. Use prefill
    /// for a pair. If the first match needs request facts, consider all matching bindings
    /// through the first unconditional match, inclusive. Return sources only if identical
    /// across those bindings. No match or no source also yields `None`.
    ///
    /// Without [`StageRegistry::keying_by_binding`], validation requires one key across
    /// possible bindings of a request. The host can then use [`KeySources::derive`] to set
    /// [`RequestFacts::session_key`](crate::engine::RequestFacts::session_key).
    /// For the individual request, see [`Self::key_sources_of`].
    ///
    /// For [`KeySources::target`], find the binding by model, then by request facts if needed.
    /// An unbound request reads no source. The bound profile decides whether to honor the number.
    #[must_use]
    pub fn key_sources_for(&self, model: &str, phase: Phase) -> Option<&KeySources> {
        match self.engine.binding_position(model, phase) {
            Some(at) => self.key_sources_at(at),
            None => self.key_sources_alike(model, phase),
        }
    }

    /// On a model lookup miss, skip the binding scan if the spec matches no request fields.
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

    /// Only the model and phase lookup of [`Self::key_sources_for`]. Return `None` if it
    /// finds no binding or the binding reads no source. Placement needs the actual binding
    /// for a target, so checking for shared sources on a miss would not suffice.
    #[cfg(feature = "in-process")]
    pub(crate) fn key_sources_by_lookup(&self, model: &str, phase: Phase) -> Option<&KeySources> {
        let at = self.engine.binding_position(model, phase)?;
        self.key_sources_at(at)
    }

    /// Sources of the first binding matching the request's model, phase and all required
    /// fields. With no request match fields this agrees with [`Self::key_sources_for`].
    /// Return `None` if no binding matches or the selected binding reads no source. The
    /// request then carries no key, even if another binding for the model reads one.
    ///
    /// Hosts deriving keys this way must set [`StageRegistry::keying_by_binding`]. Only then
    /// may sessions rules give different keys to possible bindings of one request.
    /// Set model, phase, prompt sizes, tenant, priority and visible headers first, plus
    /// inputs for the uncached token estimate if a binding matches on it. This lookup
    /// reads no key. Derive the key from the returned sources and set `session_key` in
    /// the same facts.
    #[must_use]
    pub fn key_sources_of(&self, facts: &RequestFacts<'_>) -> Option<&KeySources> {
        let at = self.engine.binding_position_of(facts, facts.phase)?;
        self.key_sources_at(at)
    }

    /// Sources by binding position in the spec, or `None` for a binding with no source.
    pub(crate) fn key_sources_at(&self, at: u32) -> Option<&KeySources> {
        self.key_sources.get(usize::try_from(at).ok()?)?.as_ref()
    }

    /// If false, no request carries a key and placement can skip the binding lookup for sources.
    #[cfg(feature = "in-process")]
    pub(crate) const fn names_key_source(&self) -> bool {
        self.names_key_source
    }

    /// Binding positions with no routing key source and a profile scoring by
    /// `consistent-hash` without `prefix_tokens`. Without a key that ring scores every
    /// worker zero and places nothing for the binding. The engine warns on installation,
    /// including in a store.
    #[cfg(feature = "in-process")]
    pub(crate) fn keyless_rings(&self) -> &[u32] {
        &self.keyless_rings
    }

    /// Queue paths in bound admissions where `preemptible` permits eviction but no higher
    /// queue sets `can_preempt: true`. The spec loads as if the setting were absent.
    /// The engine warns on installation, including in a store.
    #[cfg(feature = "in-process")]
    pub(crate) fn unreached_preemptible(&self) -> &[Box<str>] {
        &self.unreached_preemptible
    }

    /// Process-unique number for the spec held by the in-process engine, or zero when
    /// unheld. Build and read each list's value under this number so a request can find
    /// the right value for its uncached token estimate from the deciding spec alone.
    #[cfg(feature = "in-process")]
    pub(crate) const fn held_under(&self) -> u64 {
        self.held_under
    }

    /// Base document number this spec belongs to (its own `held_under`, or its parent's for a
    /// named profile override).
    #[cfg(feature = "in-process")]
    pub(crate) const fn held_base(&self) -> u64 {
        self.held_base
    }

    /// Call once when the engine takes the generation (see [`Self::held_under`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn hold_under(&mut self, number: u64, base: u64) {
        self.held_under = number;
        self.held_base = base;
    }

    /// True if any binding's sessions rule sets `issue_session_id` and a source accepts
    /// the ID back ([`KeySources::issues`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn issues_session_ids(&self) -> bool {
        let mut sources = self.key_sources.iter().flatten();
        sources.any(|sources| sources.issues().is_some())
    }

    /// True if any binding can use the request ID as a key ([`KeySources::reads_rid`]),
    /// even if unreachable. A host that needs the body to identify the binding by model
    /// must then keep every request body readable while this generation is in force.
    #[must_use]
    pub fn reads_request_id(&self) -> bool {
        let mut sources = self.key_sources.iter().flatten();
        sources.any(KeySources::reads_rid)
    }

    /// If no source sets [`KeySourceSpec::target`], skip reading headers for a target.
    #[must_use]
    pub fn names_target(&self) -> bool {
        self.names_target
    }

    /// True if an admission named by a binding limits all tokens together
    /// (`tokens_per_minute`) or any one kind. Unbound admissions are inactive.
    /// Charges use the request body size and final counts. A host passing less than the
    /// body as the prompt must read even bodies it would otherwise forward unread and
    /// supply the size separately (`Stated::sized`) for every request in that generation.
    ///
    /// A host that counts no limits rejects active admissions with limits at validation.
    #[must_use]
    pub const fn limits_tokens(&self) -> bool {
        self.limits_tokens
    }

    /// Use the bindings' combined [`OverloadSwitch`] when building default worker thresholds.
    /// The unbound generation and a spec with no bindings both default to on.
    #[must_use]
    pub fn overload_switch(&self) -> OverloadSwitch {
        self.overload_switch
    }

    /// The spec's `plans.pd-pair.pairing` mode for deriving a model's pair classes.
    #[must_use]
    pub fn pairing(&self) -> Pairing {
        self.pairing
    }

    /// Under `plans.pd-pair.decode` = [`DecodePick::AfterPrefill`], a host that sends
    /// decode after prefill sets
    /// [`Constraints::decode_later`](crate::engine::view::Constraints::decode_later)
    /// and asks for decode again once prefill answers.
    #[must_use]
    pub fn decode_pick(&self) -> DecodePick {
        self.decode_pick
    }

    /// Lists used to build worker candidate rows. The store counts members outside them.
    #[must_use]
    pub fn lists(&self) -> &ViewLists {
        &self.lists
    }

    /// Headers stages may read, in `view.headers` order. For each one present, the host
    /// supplies a [`Header`](crate::engine::view::Header) identified by its position here.
    pub fn view_headers(&self) -> impl Iterator<Item = &str> {
        self.view_headers.iter().map(|(name, _)| &**name)
    }

    /// [`Self::view_headers`] paired with their header map lookup names ([`KeptName`]).
    #[cfg_attr(
        not(feature = "in-process"),
        expect(dead_code, reason = "the engine's own placing call reads it")
    )]
    pub(crate) fn view_headers_kept(&self) -> impl Iterator<Item = (&str, &KeptName)> {
        self.view_headers.iter().map(|(name, kept)| (&**name, kept))
    }

    /// True if no binding's sources strip a lineage suffix ([`KeySources::derive`]).
    /// A plain header key then gives the full header text, so placement can reuse it
    /// for a stage without reading the header twice.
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
    match &binding.shadow {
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

/// For [`AppliedSpec::keyless_rings`], `key_sources` must follow binding order.
/// A bare `consistent-hash` stage defaults to no prefix depth. A single-profile
/// binding counts even at encode, where its standalone request uses the binding's key.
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

#[cfg(test)]
#[path = "../../tests/unit/document/applied/tests.rs"]
mod tests;
