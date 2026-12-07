//! One generation of the policy document as a store applies it
//! ([`AppliedSpec`]): the engine the document validates into, and what a host
//! reads of the document beside the engine. The schema and its validator
//! stand in [`spec`](super::spec), and this module calls that validator's
//! build of a document.

#[cfg(feature = "in-process")]
use std::collections::BTreeMap;
use std::sync::Arc;

// The key source's block is named only by a doc link of this module.
#[cfg(doc)]
use crate::document::spec::KeySourceSpec;
#[cfg(feature = "in-process")]
use crate::document::spec::{
    index_matching, BindingSpec, IndexSpec, NamedPlugin, Override, PlanName, ProfileSpec,
    ScoreSpec, ScoreStage, ShadowSpec, SignalSpec,
};
#[cfg(feature = "in-process")]
use crate::engine::sticky_sessions::SessionTable;
use crate::{
    document::spec::{
        routing_key::{KeptName, KeySources},
        Admission, AdmissionRateLimit, DecodePick, Digest, HashDepth, HashDepths, Needs,
        OverloadSwitch, Pairing, PolicySpec, SpecError, ViewLists, ViewSpec, STOCK,
    },
    engine::{
        framework::Engine,
        view::{blocks_within, HashKind, Phase, RequestFacts},
    },
    load::signals::SignalColumn,
    policies::cache_aware::Gates,
    stages::registry::StageRegistry,
};

/// What a spec's profiles were built from: each profile's block by its
/// name, and the three blocks every profile's build reads beside its own.
#[cfg(feature = "in-process")]
#[derive(Debug, Default)]
struct BuiltFrom {
    profiles: BTreeMap<String, ProfileSpec>,
    view: ViewSpec,
    signals: BTreeMap<String, SignalSpec>,
    plugins: BTreeMap<String, NamedPlugin>,
}

/// One profile a request may name under a binding that says
/// `override: allowed` ([`AppliedSpec::take_named`]).
#[cfg(feature = "in-process")]
#[derive(Debug)]
pub(crate) struct NamedProfile {
    /// The binding's place in the document.
    pub(crate) binding: u32,
    /// The profile's name, as the document writes it.
    pub(crate) name: Box<str>,
    /// The document with that binding's `profile` written as this one,
    /// validated: what a request that names the profile is decided under.
    /// `None` for the binding's own profile, which the document itself
    /// decides.
    pub(crate) spec: Option<AppliedSpec>,
}

/// One generation as a store applies it: the engine validated from a
/// document, with the generation's number, its needs and its view's cap on
/// a request's block hashes.
///
/// One invariant: **a decision reads its gateway's vetoes, its engine and
/// its number in one load.** A store publishes every world under one of these
/// ([`StoreSnapshot::spec`](crate::store::StoreSnapshot::spec)), so no reader
/// pairs one generation's engine with rows published under another. The number
/// is the engine's own, the document's `generation` line: there is no second
/// holder.
///
/// A document becomes one by validation alone ([`AppliedSpec::validate`]):
/// one that fails validation never does. The other constructor validates
/// nothing: [`AppliedSpec::unbound`] is what a store holds before any
/// document is applied, and the only generation 0 a store ever holds. A
/// document that names no generation validates to number 0 too, and the
/// store's apply refuses it as not above the standing one.
///
/// It carries the document's digest beside the number ([`Digest`]): the
/// number says which generation a replica runs, the digest which document,
/// and one load reads the pair.
///
/// It also holds what pair classes are derived under, beside the engine: the
/// document's pairing mode ([`AppliedSpec::pairing`]). It says when a host
/// asks a pair's decode ([`AppliedSpec::decode_pick`]). And it says how deep
/// a host hashes a request for it ([`AppliedSpec::block_hashes_read`]).
#[derive(Debug)]
pub struct AppliedSpec {
    engine: Engine,
    /// What the engine's profiles were built from
    /// ([`AppliedSpec::keep_from`]).
    #[cfg(feature = "in-process")]
    built_from: BuiltFrom,
    /// The digest of the document the engine was validated from; none for
    /// the unbound start, which has no document.
    digest: Option<Digest>,
    /// How deep the engine's stages read a request's block hashes.
    depth: HashDepth,
    /// Whether no stage of the engine reads those hashes itself
    /// ([`Self::hashes_named_alone`]).
    named_alone: bool,
    /// Whether a hash ring keyed by a prefix alone reads those hashes
    /// ([`Self::hashes_keyed_on_rings_alone`]).
    rings_alone: bool,
    /// Whether nothing reads a block of a request
    /// ([`Self::reads_no_block`]).
    no_block: bool,
    /// The document's `view.max_block_hashes`: no read is past it.
    max_block_hashes: u32,
    /// The view's block size: a request that names none is counted by it.
    block_size: u32,
    /// The index settings a model takes where the in-process engine reads
    /// a pool's table.
    #[cfg(feature = "in-process")]
    index: BTreeMap<String, IndexSpec>,
    pairing: Pairing,
    /// The document's `plans.pd-pair.decode`.
    decode_pick: DecodePick,
    lists: ViewLists,
    /// The document's `view.headers`, in their order
    /// ([`AppliedSpec::view_headers`]).
    /// Each stands with its name as a map of headers finds it
    /// ([`AppliedSpec::view_headers_kept`]).
    view_headers: Box<[(Box<str>, KeptName)]>,
    /// Each binding's routing key sources, by the binding's place in the
    /// document; none where a binding names none
    /// ([`AppliedSpec::key_sources_for`]).
    key_sources: Box<[Option<KeySources>]>,
    /// Whether a binding names a key source at all
    /// ([`AppliedSpec::names_key_source`]).
    #[cfg(feature = "in-process")]
    names_key_source: bool,
    /// The number an engine in a host's own process holds the generation
    /// in force under ([`AppliedSpec::held_under`]): zero while none does.
    #[cfg(feature = "in-process")]
    held_under: u64,
    /// Whether a binding names a target source
    /// ([`AppliedSpec::names_target`]).
    names_target: bool,
    /// Whether an admission that is on states a limit of tokens
    /// ([`AppliedSpec::limits_tokens`]).
    limits_tokens: bool,
    /// The profiles a request may name, for each binding that says
    /// `override: allowed`, by the binding's place and then by name
    /// ([`AppliedSpec::take_named`]). Empty under a document none of whose
    /// bindings says so.
    #[cfg(feature = "in-process")]
    named: Box<[NamedProfile]>,
    /// Whether every binding's sources hand a header's value whole
    /// ([`AppliedSpec::hands_keys_whole`]).
    keys_whole: bool,
    /// What the bindings say of the overload switch, taken together
    /// ([`AppliedSpec::overload_switch`]).
    overload_switch: OverloadSwitch,
    /// The document's signals, resolved, in column order
    /// ([`AppliedSpec::signal_columns`]).
    signal_columns: Arc<[SignalColumn]>,
}

impl AppliedSpec {
    /// The generation `document` validates into ([`PolicySpec::validate`]).
    pub fn validate(document: &PolicySpec) -> Result<Self, SpecError> {
        Self::validate_with(document, &[])
    }

    /// [`AppliedSpec::validate`] with the host's own denied header names,
    /// as [`PolicySpec::validate_with`] takes them.
    pub fn validate_with(
        document: &PolicySpec,
        denied_headers: &[&str],
    ) -> Result<Self, SpecError> {
        Self::validate_in(document, &STOCK, denied_headers)
    }

    /// [`AppliedSpec::validate_with`] over the stages `catalog` holds,
    /// including stages the host registers.
    ///
    /// The caller assigns the document's generation number.
    /// [`MemoryStore::apply`](crate::store::MemoryStore::apply) accepts a
    /// generation whose number is above the standing one.
    pub fn validate_in(
        document: &PolicySpec,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<Self, SpecError> {
        let built = document.built(catalog, denied_headers)?;
        let spec = Self::of(document, document.digest()?, built);
        #[cfg(feature = "in-process")]
        spec.warn_at_check(document);
        Ok(spec.naming(document, catalog, denied_headers))
    }

    /// [`AppliedSpec::validate`] over the stages `catalog` holds, under a
    /// digest its caller took already: the operator door reads the
    /// document's digest against the standing one and hands it on, so an
    /// apply digests its document once.
    #[cfg(any(test, feature = "operator"))]
    pub(crate) fn validate_digested(
        document: &PolicySpec,
        digest: Digest,
        catalog: &StageRegistry,
        denied_headers: &[&str],
    ) -> Result<Self, SpecError> {
        let built = document.built(catalog, denied_headers)?;
        let spec = Self::of(document, digest, built);
        #[cfg(feature = "in-process")]
        spec.warn_at_check(document);
        Ok(spec.naming(document, catalog, denied_headers))
    }

    /// The generation of `document` under its `digest`: the engine it
    /// validated into, with the depth of that engine's stages.
    fn of(
        document: &PolicySpec,
        digest: Digest,
        (engine, depth, signal_columns): (Engine, HashDepths, Arc<[SignalColumn]>),
    ) -> Self {
        let sources = |binding| KeySources::of_binding(binding, &document.view);
        let key_sources: Box<[_]> = document.bindings.iter().map(sources).collect();
        // A prefix's depth is a ring's alone: every other stage that reads
        // the hashes reads them whole. The lookup of what the workers hold
        // reads them for its stage, whatever that stage declares of them.
        // A shadow's ring is stated apart from the live one, and may be
        // lent no place where the live ring is. So is the ring of a canary
        // profile that reads it by a place of its own, for the requests
        // the canary takes.
        let rings_alone = matches!(depth.read, HashDepth::Tokens(_))
            && !engine.needs().affinity
            && !engine.canary_places_apart()
            && document
                .bindings
                .iter()
                .all(|binding| binding.shadow.is_none());
        // A stage can read what the workers hold of a request and declare
        // none of its hashes: the lookup that names a request's holders
        // then reads the size of one block, whatever the depth says.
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
            limits_tokens: limits_tokens(document.admissions.values()),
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
            held_under: 0,
            key_sources,
        }
    }

    /// This generation with the profiles a request may name
    /// ([`NamedProfile`]): for each binding of `document` that says
    /// `override: allowed`, every profile of the document, in name order.
    ///
    /// A named profile decides its request as `document` would with that
    /// binding's `profile` written as the named one and its canary left
    /// out: a request that names another profile is not the canary's to
    /// draw. Under a pair plan the name is written on the prefill side and
    /// on the decode side, and the encode side of `epd` stays as it is.
    /// So that document is validated here, over the same `catalog`
    /// and denied headers, once for each such binding and each profile but
    /// the binding's own: the one profile of a single plan, and the one
    /// that both sides of a pair hold.
    ///
    /// A profile the binding could not name is left out: the validator
    /// refuses the rewritten document. A profile that a binding names as
    /// its shadow is one, since no live decision may use it. A request
    /// that names such a profile is declined.
    ///
    /// Each validation builds every profile's stages once more. The engine
    /// that takes this generation lets them go for this generation's own
    /// ([`Self::take_named`]).
    #[cfg(feature = "in-process")]
    fn naming(
        mut self,
        document: &PolicySpec,
        catalog: &StageRegistry,
        denied_headers: &[&str],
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
            // The single plan's two spellings of its profile. A pair's one
            // name speaks for its two sides: it is the binding's own where
            // both sides hold it.
            let single = binding.plan.unwrap_or_default() == PlanName::Single;
            let side = |side: &str| binding.profiles.get(side);
            let own = if single {
                binding.profile.as_ref().or_else(|| side("single"))
            } else {
                side("prefill").filter(|prefill| side("decode") == Some(prefill))
            };
            for name in document.profiles.keys() {
                let spec = if Some(name) == own {
                    None
                } else {
                    let mut rewritten = document.clone();
                    let turned = &mut rewritten.bindings[at];
                    if single {
                        turned.profile = Some(name.clone());
                        turned.profiles.clear();
                    } else {
                        // The encode side of `epd` stays the binding's.
                        for side in ["prefill", "decode"] {
                            turned.profiles.insert(side.into(), name.clone());
                        }
                    }
                    turned.canary = None;
                    let Ok(built) = rewritten.built(catalog, denied_headers) else {
                        continue;
                    };
                    Some(Self::of(&rewritten, digest, built))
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

    /// A build with no engine over worker lists names no profile: the one
    /// call that takes a name is that engine's.
    #[cfg(not(feature = "in-process"))]
    fn naming(self, _: &PolicySpec, _: &StageRegistry, _: &[&str]) -> Self {
        self
    }

    /// The generation a store holds before any document is applied: number
    /// 0, an engine with no profile and no binding, which declines every
    /// decision by name as an engine declines a model no binding covers,
    /// and the pair plan's rules a document that names none has.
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
            held_under: 0,
            names_target: false,
            limits_tokens: false,
            #[cfg(feature = "in-process")]
            named: Box::default(),
            keys_whole: true,
            overload_switch: OverloadSwitch::On,
        }
    }

    /// The document's signals, resolved, in column order: a signal's place
    /// here is its column's number. What a stage's build answered from
    /// ([`StageBuild::signal_column`](crate::stages::StageBuild::signal_column)),
    /// and the one reading of the names for whoever makes the cells: the
    /// engine over worker lists, or a host that builds its own.
    /// Empty for a document that declares none and for the unbound start.
    pub fn signal_columns(&self) -> &[SignalColumn] {
        &self.signal_columns
    }

    /// [`Self::signal_columns`] as the list is shared: what a worker list's
    /// records keep for a report's conversion.
    #[cfg(feature = "in-process")]
    pub(crate) fn shared_signal_columns(&self) -> Arc<[SignalColumn]> {
        Arc::clone(&self.signal_columns)
    }

    /// The generation's number: the engine's own.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.engine.generation()
    }

    /// The digest of the document this generation was validated from
    /// ([`PolicySpec::digest`]); `None` for the unbound start, which has no
    /// document.
    #[must_use]
    pub fn digest(&self) -> Option<Digest> {
        self.digest
    }

    /// The engine a decision under this generation runs.
    #[must_use]
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// The document's engine reads and writes `table` from here on
    /// ([`Engine::share_sessions`]): the session table of an engine object
    /// that outlives the document.
    #[cfg(feature = "in-process")]
    pub(crate) fn share_sessions(&mut self, table: Arc<SessionTable>) {
        // A named profile's document pins and reads the same keys.
        let named = self.named.iter_mut();
        for spec in named.filter_map(|named| named.spec.as_mut()) {
            spec.engine.share_sessions(Arc::clone(&table));
        }
        self.engine.share_sessions(table);
    }

    /// The profiles a request may name under this generation, taken out of
    /// it. They stand by the binding's place and then by name: one search
    /// finds a binding's, and a second the name among them.
    ///
    /// Each one's document keeps this generation's stage objects
    /// ([`Self::keep_from`]), and with them what the stages hold. So a
    /// profile decides with one set of stages, whichever binding's request
    /// names it.
    ///
    /// Each one's document takes this generation's admissions as well
    /// ([`Engine::share_admitted`]): a request that names its profile is
    /// judged over the load limits every request of its binding reads, and is
    /// held by them.
    ///
    /// A document that kept another object for a profile is let go, and a
    /// request that names its profile is declined. A word of a lease
    /// reaches this generation's stages alone: a second set would hear a
    /// request's issue and never its end. A host's factory that builds
    /// another stage at each call makes such a document.
    ///
    /// The engine calls it once, where it takes the generation, behind
    /// this generation's own keep.
    #[cfg(feature = "in-process")]
    pub(crate) fn take_named(&mut self) -> Vec<NamedProfile> {
        let mut named = std::mem::take(&mut self.named).into_vec();
        named.retain_mut(|named| {
            let Some(spec) = named.spec.as_mut() else {
                return true;
            };
            spec.keep_from(self);
            // One set of admissions too: the hold is the admission's,
            // whichever profile a request names.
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

    /// Keeps `standing`'s stage objects, and with them what the stages
    /// hold, for each profile whose name and text did not change
    /// ([`Engine::keep_from`]). A profile's build reads three blocks of its
    /// spec whole: its own, the spec's `view` and its `signals`. So a new
    /// spec that changes `signals` builds every profile anew, and so does
    /// one that changes `view`, with one exception.
    ///
    /// Of the spec's `plugins` it reads the entry of each plugin it names.
    /// So a changed entry builds anew the profiles that name its plugin,
    /// and no other. A plugin's stage built anew takes over the hearing of
    /// the standing stage of its name: its plugin hears a lease issued
    /// before to its end.
    ///
    /// The exception is a view that differs in its header list alone
    /// ([`ViewSpec::same_but_for_headers`]). No stage is built from that
    /// list: a factory is handed none, and the validator's own stages read
    /// four other values of the view. A stage that reads a request's header
    /// reads it by a place its host wrote, under the list of the spec its
    /// decision runs under. So a kept stage reads what one built anew
    /// would.
    ///
    /// The engine keeps no stage across two stage tables that may build
    /// another stage under one name. A count of sends goes on wherever
    /// the standing engine holds one under its settings.
    ///
    /// The engine is asked whatever the two blocks say. A spec that keeps
    /// no profile still hands on a hearing: what a standing stage heard
    /// for may outlive it, as a plugin does, and the stage of its name
    /// built anew then hears the leases in flight to their end
    /// ([`Engine::keep_from`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn keep_from(&mut self, standing: &Self) {
        let (new, old) = (&self.built_from, &standing.built_from);
        let read_alike = new.view.same_but_for_headers(&old.view) && new.signals == old.signals;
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

    /// The document's block size, in tokens: the size a request's blocks
    /// are counted by where neither the request nor a record says one.
    #[must_use]
    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    /// The most specific matching index settings, or the default.
    #[cfg(feature = "in-process")]
    pub(crate) fn index_for(&self, model: &str) -> IndexSpec {
        index_matching(&self.index, model)
            .map(|(_, spec)| spec.clone())
            .unwrap_or_default()
    }

    /// The document's `view.boundaries`, in tokens and ascending: where a
    /// hash index keys a request's head.
    #[cfg(feature = "in-process")]
    pub(crate) fn boundaries(&self) -> &[u32] {
        &self.built_from.view.boundaries
    }

    /// The most prefix block hashes of one request a decision under this
    /// generation reads: the document's `view.max_block_hashes`. What a
    /// decision reads of a request is [`Self::block_hashes_read`], this
    /// many at most.
    #[must_use]
    pub fn max_block_hashes(&self) -> usize {
        usize::try_from(self.max_block_hashes).unwrap_or(usize::MAX)
    }

    /// The document's `view.boundaries` that lie past the blocks a request
    /// is hashed to, ascending, as the view states them. A boundary is past
    /// where its count of blocks at the document's block size is over
    /// [`Self::max_block_hashes`]. A block size of 0 counts as 1.
    ///
    /// It reads no index entry: its caller asks where a hash entry stands.
    /// The boundaries are kept in an `in-process` build alone.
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

    /// How many of a request's prefix block hashes a decision under this
    /// generation reads, for a request counted in `kind` by blocks of
    /// `block_size`, `0` for the view's size. The generation's depth is in
    /// tokens, the deepest `prefix_tokens` of its consistent-hash stages,
    /// and the blocks are the request's own, counted as the key counts
    /// them. A stage that declares the request's hashes and names no depth
    /// reads to the cap ([`Self::max_block_hashes`]), which no depth is
    /// past, and a generation with no such stage reads none. A kind no
    /// stage of the generation declares is read by none
    /// ([`Needs::token_hashes`], [`Needs::text_hashes`]): `0`, whatever the
    /// other kind's depth. A host hashes that many blocks of a request and
    /// no more, and hands the engine the first that many of a longer list.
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

    /// Whether no stage reads a request's block hashes itself under this
    /// generation: the lookup that names the request's holders reads them
    /// where the prefix-affinity stage declares them, and nothing does
    /// where no stage declares any.
    /// The engine's own call then hashes a prompt where that lookup reads
    /// the list, and not for a request it decides inside a lent tree's
    /// match, where a request's size counts its prompt. A lent placement
    /// map reads no list either, yet a prompt whose
    /// caller states no entry for it (`Prompt::entry`) is hashed at its
    /// making all the same: the call's `leaves_hashes` states the rule
    /// whole. A request that call makes of a prompt's token ids, or of its
    /// text, with no block hashed is sized as the one it makes with its
    /// list (`HashDepths`).
    #[cfg_attr(
        not(feature = "in-process"),
        expect(dead_code, reason = "the engine's own placing call reads it")
    )]
    pub(crate) const fn hashes_named_alone(&self) -> bool {
        self.named_alone
    }

    /// Whether hash rings keyed by a prefix alone read a request's block
    /// hashes under this generation: its depth is a prefix's, no stage
    /// reads what the workers hold of a request
    /// ([`Needs::affinity`]), no binding names a shadow, and no canary
    /// profile reads a ring by a place of its own
    /// (`Engine::canary_places_apart`). Every other stage that reads the
    /// hashes reads them whole. The lookup of what the workers hold reads
    /// them for its stage, whatever that stage declares of them. A
    /// shadow's ring is stated apart from the live one, and so is such a
    /// canary's: a request the live statement placed may be keyed by its
    /// blocks on the second profile's own ring.
    ///
    /// Such a ring keys a request by its hashes on its own ring, and reads
    /// none of them for a request whose heads stand on a ring its caller
    /// lends
    /// ([`RequestFacts::ring_positions`](crate::engine::RequestFacts::ring_positions)):
    /// the lender placed the heads. The engine's own call hashes no block
    /// of that request.
    #[cfg_attr(
        not(feature = "in-process"),
        expect(dead_code, reason = "the engine's own placing call reads it")
    )]
    pub(crate) const fn hashes_keyed_on_rings_alone(&self) -> bool {
        self.rings_alone
    }

    /// Whether nothing under this generation reads a block of a request:
    /// no stage declares the hashes, so [`Self::block_hashes_read`]
    /// answers `0` for every kind and size, and no stage reads what the
    /// workers hold of a request. A stage can read that and declare no
    /// hash: the lookup that names a request's holders then counts the
    /// request's blocks by the size of one. Both are asked of every
    /// profile's stages, live and shadow, a plugin's row among them: the
    /// engine's needs fold them all in, as the depth does, so a shadow
    /// needs no test of its own here. The engine's own call makes
    /// no hashes' value of a prompt no block of which is read and looks up
    /// no model's block size for it: it writes the prompt's sizes into the
    /// request's facts, and no size of a block.
    #[cfg_attr(
        not(feature = "in-process"),
        expect(dead_code, reason = "the engine's own placing call reads it")
    )]
    pub(crate) const fn reads_no_block(&self) -> bool {
        self.no_block
    }

    /// What the host must feed under this generation
    /// ([`Engine::needs`]).
    #[must_use]
    pub fn needs(&self) -> Needs {
        self.engine.needs()
    }

    /// The sources a request of `phase` for `model` takes its routing key
    /// from: those of the first binding that matches it, a pair request's
    /// by its prefill lookup. The host reads the request by them
    /// ([`KeySources::derive`]) and hands the engine the one key
    /// ([`RequestFacts::session_key`](crate::engine::RequestFacts::session_key)).
    /// `None` where no binding matches or the binding names no source: the
    /// request carries no key.
    ///
    /// Under a document a binding of which matches by a fact of the
    /// request, no one binding answers for a model whose first binding
    /// asks such a fact. The answer is then the sources that every binding
    /// a request of the model can take names alike: the bindings that name
    /// the model and the phase, from the first to the first that asks
    /// nothing. `None` where two of them differ, or where they name none.
    /// [`Self::key_sources_of`] answers for a request there, whatever the
    /// bindings name.
    ///
    /// Over a catalog that does not say
    /// [`StageRegistry::keying_by_binding`] the validator holds the
    /// bindings one request can be taken by to one key. So a host that
    /// reads by this call under such a document states each request's key.
    ///
    /// The number a request names its worker by ([`KeySources::target`])
    /// is read off the key of the binding that takes the request: by the
    /// model's own lookup, this call's first step, and behind its miss
    /// for such a model by the request's own binding, at the place the
    /// request finds. It is never read off the sources a model's bindings
    /// name alike. So the validator takes a target source in such a
    /// document where it takes the key.
    #[must_use]
    pub fn key_sources_for(&self, model: &str, phase: Phase) -> Option<&KeySources> {
        match self.engine.binding_position(model, phase) {
            Some(at) => self.key_sources_at(at),
            None => self.key_sources_alike(model, phase),
        }
    }

    /// [`Self::key_sources_for`] where no one binding answers for `model`:
    /// the sources the bindings a request of the model can take name
    /// alike (`Engine::taker_places`), and `None` where they differ or
    /// name none. `None` too under a document that states no request
    /// field, at one test: a model no binding names walks no binding
    /// there. Under any other document such a model is answered `None`
    /// behind a walk of the bindings.
    ///
    /// Cold and out of line: a model one binding takes whole never comes
    /// here.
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

    /// [`Self::key_sources_for`]'s first step alone: the sources of the
    /// one binding that answers for `model` at `phase`, by the model's own
    /// lookup, and `None` where no one binding does.
    ///
    /// The engine's own calls ask this one. A placing call reads a
    /// request's sources by the model at a place that lookup found
    /// (`Engine::alone_for`). A worker named by a number is read by a
    /// target source: behind this lookup's miss, under a document that
    /// matches by a fact of the request, off the binding the request
    /// itself finds. So the second step could answer none of them, and it
    /// stays out of their code.
    #[cfg(feature = "in-process")]
    pub(crate) fn key_sources_by_lookup(&self, model: &str, phase: Phase) -> Option<&KeySources> {
        let at = self.engine.binding_position(model, phase)?;
        self.key_sources_at(at)
    }

    /// [`Self::key_sources_for`] by a request: the sources of the binding
    /// the request of `facts` resolves to at its phase, as its decision
    /// finds that binding. Under a document a binding of which matches by a
    /// fact of the request, that is the first binding of the request's
    /// model and phase whose every field holds for it.
    ///
    /// It reads of `facts` what a binding's match reads: the model, the
    /// phase, the prompt's sizes
    /// ([`RequestFacts::prompt_size`](crate::engine::RequestFacts::prompt_size)),
    /// the tenant, the priority band and the headers the view shows. It
    /// reads no key. So a host that makes its facts itself states those
    /// first, asks here, derives the request's key by the answer and
    /// writes the key into the same facts.
    ///
    /// `None` where no binding takes the request or its binding names no
    /// source: the request carries no key. Under a document that states no
    /// request field the answer is [`Self::key_sources_for`]'s, for every
    /// model and phase.
    ///
    /// A host that derives its keys by this call says so on its catalog
    /// ([`StageRegistry::keying_by_binding`]). Over that catalog alone the
    /// validator takes a routing key beside such a match, and sessions
    /// rules of two keys on the bindings one request can be taken by. A
    /// binding that names no source answers `None` here: its requests carry
    /// no key, whichever of the model's bindings names one.
    #[must_use]
    pub fn key_sources_of(&self, facts: &RequestFacts<'_>) -> Option<&KeySources> {
        let at = self.engine.binding_position_of(facts, facts.phase)?;
        self.key_sources_at(at)
    }

    /// The sources the binding at `at` names, by its place in the
    /// document: `None` where it names none.
    pub(crate) fn key_sources_at(&self, at: u32) -> Option<&KeySources> {
        self.key_sources.get(usize::try_from(at).ok()?)?.as_ref()
    }

    /// Whether a binding of this generation names a key source at all,
    /// decided when the document was applied. Under a generation where none
    /// does, no request carries a key: the engine's own placing call asks
    /// this first and looks no binding up for a request's sources.
    #[cfg(feature = "in-process")]
    pub(crate) const fn names_key_source(&self) -> bool {
        self.names_key_source
    }

    /// The warnings of `document`, which passes its check: each is said
    /// here, once ([`Self::warn_of_keyless_rings`],
    /// [`Self::warn_of_estimate_depth`]). A host checks each document it
    /// runs, so its start says each once, and a host that checks a
    /// document and starts nothing says them too. An engine adds none
    /// where it takes the checked document, and the documents held for
    /// named profiles say none.
    #[cfg(feature = "in-process")]
    fn warn_at_check(&self, document: &PolicySpec) {
        self.warn_of_keyless_rings(document);
        self.warn_of_estimate_depth();
    }

    /// One warning for the bindings that name no source of a routing key
    /// while a profile they name scores by a `consistent-hash` stage with
    /// no `prefix_tokens` ([`keyless_rings`]). No request of such a
    /// binding carries a key, and that stage scores every worker 0 for a
    /// request with none: the ring places nothing for the binding, and
    /// nothing else says so. The warning names each such binding by its
    /// place in the document, counted from zero.
    #[cfg(feature = "in-process")]
    fn warn_of_keyless_rings(&self, document: &PolicySpec) {
        let places = keyless_rings(document, &self.key_sources);
        if places.is_empty() {
            return;
        }
        let places: Vec<String> = places.iter().map(u32::to_string).collect();
        tracing::warn!(
            generation = self.generation(),
            bindings = %places.join(", "),
            "a binding names no source of a routing key, and a profile it names scores by a consistent-hash stage with no prefix_tokens: no request of the binding carries a key, and that stage scores every worker 0 for a request with none"
        );
    }

    /// One warning where the document reads a request's estimated uncached
    /// tokens and its view reads 256 block hashes of a prompt or fewer
    /// (`view.max_block_hashes`, written or left to the default). Two
    /// readers take that estimate: a binding that matches by it, and an
    /// admission's load limit that sizes a held request by the tokens left
    /// to prefill (`sent.uncached_tokens`). The warning names which of the
    /// two the document holds. No hashed source of the estimate matches
    /// deeper, so what a worker holds of a longer prompt past that depth
    /// counts as uncached there, and nothing else says so. The warning
    /// says the depth in blocks: a block's size in tokens may be learned
    /// only as the engine runs.
    ///
    /// The words name the hashed sources alone. A match reads no other.
    /// A load limit's estimate may come off a tree that its host lends,
    /// which reads by its own bound, or stand at the whole prompt under a
    /// profile that reads no holders: the document does not say which
    /// road its host has, so the warning is said for every such load
    /// limit.
    #[cfg(feature = "in-process")]
    fn warn_of_estimate_depth(&self) {
        let depth_blocks = self.max_block_hashes();
        let by_match = self.engine.matches_by_estimate();
        let by_line = self
            .engine
            .admitted()
            .is_some_and(|admitted| admitted.sized());
        if (by_match || by_line) && depth_blocks <= ESTIMATE_DEPTH_WARNED {
            tracing::warn!(
                generation = self.generation(),
                depth_blocks,
                by_match,
                by_line,
                "a binding's match or an admission's load limit reads a request's estimated uncached tokens, and a hashed source of that estimate reads no deeper than `view.max_block_hashes` blocks of a prompt: what a worker holds past that depth counts as uncached there"
            );
        }
    }

    /// The number an engine in a host's own process holds this generation
    /// in force under, which no other document of the process has: zero
    /// while no engine holds it. A list's value is made and read under
    /// that number. A request's maker is handed its decision's document as
    /// this value alone, and finds its list's value by the number where it
    /// takes the estimate of a request's uncached tokens.
    #[cfg(feature = "in-process")]
    pub(crate) const fn held_under(&self) -> u64 {
        self.held_under
    }

    /// Says the number its engine holds this generation in force under
    /// ([`Self::held_under`]): the engine's one call, where it takes the
    /// generation.
    #[cfg(feature = "in-process")]
    pub(crate) fn hold_under(&mut self, number: u64) {
        self.held_under = number;
    }

    /// Whether a binding of this generation issues a session id: its
    /// sessions rule says `issue_session_id`, over sources one of which
    /// takes an id back ([`KeySources::issues`]). Asked once where the
    /// generation is put in force: the engine keeps the word for its host.
    #[cfg(feature = "in-process")]
    pub(crate) fn issues_session_ids(&self) -> bool {
        let mut sources = self.key_sources.iter().flatten();
        sources.any(|sources| sources.issues().is_some())
    }

    /// Whether a binding of this generation takes a routing key from the
    /// request's own id ([`KeySources::reads_rid`]). A host that learns
    /// which binding a request meets from its body alone, where the model
    /// stands, keeps every request's body readable while this generation
    /// stands. A binding no request reaches counts too.
    #[must_use]
    pub fn reads_request_id(&self) -> bool {
        let mut sources = self.key_sources.iter().flatten();
        sources.any(KeySources::reads_rid)
    }

    /// Whether a binding of this generation names a target source
    /// ([`KeySourceSpec::target`]), decided when the document was applied.
    /// A request under a document that names none pays this one test, and
    /// no header of it is read for a target.
    #[must_use]
    pub fn names_target(&self) -> bool {
        self.names_target
    }

    /// Whether an admission of this generation that is on states a limit
    /// of tokens, decided when the document was applied: a budget of
    /// tokens of every kind together, or of one kind. A request is charged
    /// against it by the size of its body, and by its end's counts. A host
    /// that hands the engine less than a body as the prompt states that
    /// size apart (`Stated::sized`) for every request while this
    /// generation stands, and reads a body that it would send on unread.
    /// An admission no binding names counts too.
    ///
    /// A host that counts no limit holds no such generation: its
    /// validator refuses an admission that is on and states a limit.
    #[must_use]
    pub const fn limits_tokens(&self) -> bool {
        self.limits_tokens
    }

    /// What the bindings of this generation say of the overload switch,
    /// taken together ([`OverloadSwitch`]), decided when the document was
    /// applied. A host that builds its workers with a default set of
    /// thresholds reads it where it builds that default. The unbound start
    /// says on, as a document with no binding does.
    #[must_use]
    pub fn overload_switch(&self) -> OverloadSwitch {
        self.overload_switch
    }

    /// The mode a model's pair classes are derived under while this
    /// generation stands: the document's `plans.pd-pair.pairing`.
    #[must_use]
    pub fn pairing(&self) -> Pairing {
        self.pairing
    }

    /// When a pair's decode side is picked while this generation stands:
    /// the document's `plans.pd-pair.decode`. A host whose route sends a
    /// pair's decode behind its prefill states
    /// [`Constraints::decode_later`](crate::engine::view::Constraints::decode_later)
    /// under [`DecodePick::AfterPrefill`], and asks the decode again when
    /// the prefill has answered.
    #[must_use]
    pub fn decode_pick(&self) -> DecodePick {
        self.decode_pick
    }

    /// The lists this generation declares: a worker's candidate row is
    /// written under them, and a store counts the members outside them.
    #[must_use]
    pub fn lists(&self) -> &ViewLists {
        &self.lists
    }

    /// The request headers a stage may read (`view.headers`), in the
    /// document's order. A host states each one a request carries as a
    /// [`Header`](crate::engine::view::Header), which names its header by
    /// its place here.
    pub fn view_headers(&self) -> impl Iterator<Item = &str> {
        self.view_headers.iter().map(|(name, _)| &**name)
    }

    /// [`Self::view_headers`], each with its name as a map of headers
    /// finds it ([`KeptName`]): the engine's own placing call reads a
    /// request's headers by them.
    #[cfg_attr(
        not(feature = "in-process"),
        expect(dead_code, reason = "the engine's own placing call reads it")
    )]
    pub(crate) fn view_headers_kept(&self) -> impl Iterator<Item = (&str, &KeptName)> {
        self.view_headers.iter().map(|(name, kept)| (&**name, kept))
    }

    /// Whether a routing key a header hands under this generation is that
    /// header's whole value: no binding's sources take a lineage suffix off
    /// ([`KeySources::derive`]). A key that leaves in the clear is then the
    /// text of its header, and the engine's own call states that header to
    /// a stage by the key's text: the header is read once a request.
    #[cfg_attr(
        not(feature = "in-process"),
        expect(dead_code, reason = "the engine's own placing call reads it")
    )]
    pub(crate) const fn hands_keys_whole(&self) -> bool {
        self.keys_whole
    }
}

/// Whether one of `admissions` is on and states a limit of tokens: a limit
/// that writes `tokens_per_minute`, or the budget of one kind of token.
fn limits_tokens<'a>(mut admissions: impl Iterator<Item = &'a Admission>) -> bool {
    let of_tokens = AdmissionRateLimit::counts_tokens;
    admissions.any(|admission| admission.enabled && admission.rate_limits.iter().any(of_tokens))
}

/// The read depth, in block hashes, at or under which a document that
/// reads a request's estimated uncached tokens is warned of at its check
/// ([`AppliedSpec::warn_of_estimate_depth`]): the default of
/// `view.max_block_hashes`.
#[cfg(feature = "in-process")]
const ESTIMATE_DEPTH_WARNED: usize = 256;

/// The profiles `binding` names for the requests a routing key keys: its
/// own, each side's, its shadow's and its canary's. The encode side of an
/// `epd` plan is left out: a ring places an item there by the item's
/// content, whatever keys the request.
#[cfg(feature = "in-process")]
fn keyed_profiles(binding: &BindingSpec) -> Vec<&String> {
    fn keyed<'a>((side, name): (&String, &'a String)) -> Option<&'a String> {
        (side != "encode").then_some(name)
    }
    let mut names: Vec<&String> = binding.profile.iter().collect();
    names.extend(binding.profiles.iter().filter_map(keyed));
    match &binding.shadow {
        Some(ShadowSpec::Profile(name)) => names.push(name),
        Some(ShadowSpec::Sides(sides)) => names.extend(sides.iter().filter_map(keyed)),
        None => {}
    }
    if let Some(canary) = &binding.canary {
        // Empty where the canary names its profiles by side: no profile's.
        names.push(&canary.profile);
        names.extend(canary.profiles.iter().filter_map(keyed));
    }
    names
}

/// The places of `document`'s bindings that name no source of a routing
/// key, by `key_sources` place for place, while a profile they name scores
/// by a `consistent-hash` stage with no `prefix_tokens`: what the
/// document's check warns of. A stage named bare stands at its
/// defaults, which name no depth. A binding of one profile counts at
/// every phase it covers, the encode phase among them: its request stands
/// alone there, keyed by the binding's own sources.
#[cfg(feature = "in-process")]
fn keyless_rings(document: &PolicySpec, key_sources: &[Option<KeySources>]) -> Box<[u32]> {
    let by_key_alone = |name: &String| {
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
