//! Static routing pools and adapter counts for one membership generation.

use std::{
    collections::hash_map::Entry,
    fmt,
    hash::{Hash, Hasher},
    sync::Arc,
};

use rustc_hash::{FxHashMap, FxHasher};

use super::{ConnectionMode, Generation, RuntimeType, Worker, WorkerType};
use crate::{
    inference_pool::{is_inference_pool_spec, InferencePoolKey, INFERENCE_POOL_LABEL},
    model_card::ModelCard,
    worker::{ProviderType, WorkerSpec},
    UNKNOWN_MODEL_ID,
};

type Workers = Arc<[Arc<dyn Worker>]>;

/// A worker's runtime and transport.
type Wire = (RuntimeType, ConnectionMode);

/// A pool's workers by base URL: each engine's ranks.
type RanksByUrl = FxHashMap<Box<str>, Box<[Arc<dyn Worker>]>>;

fn worker_key(worker: &Arc<dyn Worker>) -> usize {
    Arc::as_ptr(worker).cast::<()>() as usize
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HolderKey {
    worker: usize,
    generation: u64,
}

impl HolderKey {
    const STALE: Self = Self {
        worker: 0,
        generation: u64::MAX,
    };

    fn of(worker: &Arc<dyn Worker>, generation: u64) -> Self {
        Self {
            worker: worker_key(worker),
            generation,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CardOwner {
    member_at: usize,
    key: HolderKey,
}

impl CardOwner {
    const STALE: Self = Self {
        member_at: usize::MAX,
        key: HolderKey::STALE,
    };
}

/// Published card metadata and owner identity, tied to the [`ServedCards`] it
/// was read from so that owner's handle stays live while this token is held.
#[derive(Clone, Copy, Debug)]
pub struct CardHolder<'a> {
    card: &'a ModelCard,
    hash: u64,
    owner: HolderKey,
}

impl PartialEq for CardHolder<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash
            && self.owner == other.owner
            && same_card_metadata(self.card, other.card)
    }
}

impl Eq for CardHolder<'_> {}

#[derive(Debug)]
struct CardRepresentative {
    card: ModelCard,
    member_at: usize,
    generation: u64,
}

#[derive(Debug)]
enum CardRepresentativeSlot {
    One(Box<CardRepresentative>),
    Many(Vec<CardRepresentative>),
}

impl CardRepresentativeSlot {
    fn find(&self, card: &ModelCard) -> Option<&CardRepresentative> {
        match self {
            Self::One(rep) => same_card_metadata(&rep.card, card).then_some(rep),
            Self::Many(reps) => reps.iter().find(|rep| same_card_metadata(&rep.card, card)),
        }
    }

    fn contains(&self, card: &ModelCard) -> bool {
        self.find(card).is_some()
    }

    fn insert(&mut self, rep: CardRepresentative) {
        if self.contains(&rep.card) {
            return;
        }
        match self {
            Self::One(_) => {
                let first = std::mem::replace(self, Self::Many(Vec::new()));
                if let Self::One(first) = first {
                    *self = Self::Many(vec![*first, rep]);
                }
            }
            Self::Many(reps) => reps.push(rep),
        }
    }
}

fn hash_json_value(value: &serde_json::Value, hasher: &mut impl Hasher) {
    match value {
        serde_json::Value::Null => 0u8.hash(hasher),
        serde_json::Value::Bool(b) => {
            1u8.hash(hasher);
            b.hash(hasher);
        }
        serde_json::Value::Number(n) => {
            2u8.hash(hasher);
            if let Some(u) = n.as_u64() {
                0u8.hash(hasher);
                u.hash(hasher);
            } else if let Some(i) = n.as_i64() {
                1u8.hash(hasher);
                i.hash(hasher);
            } else if let Some(f) = n.as_f64() {
                2u8.hash(hasher);
                let normalized = if f == 0.0 { 0.0f64 } else { f };
                normalized.to_bits().hash(hasher);
            }
        }
        serde_json::Value::String(s) => {
            3u8.hash(hasher);
            s.hash(hasher);
        }
        serde_json::Value::Array(items) => {
            4u8.hash(hasher);
            items.len().hash(hasher);
            for item in items {
                hash_json_value(item, hasher);
            }
        }
        serde_json::Value::Object(map) => {
            5u8.hash(hasher);
            map.len().hash(hasher);
            let mut combined = 0u64;
            for (k, v) in map {
                let mut entry = FxHasher::default();
                k.hash(&mut entry);
                hash_json_value(v, &mut entry);
                combined ^= entry.finish();
            }
            combined.hash(hasher);
        }
    }
}

fn card_metadata_hash(card: &ModelCard) -> u64 {
    let ModelCard {
        id,
        display_name,
        aliases: _,
        model_type,
        hf_model_type,
        architectures,
        provider,
        context_length,
        tokenizer_path,
        chat_template,
        reasoning_parser,
        tool_parser,
        metadata,
        id2label,
        num_labels,
    } = card;
    let mut hasher = FxHasher::default();
    id.hash(&mut hasher);
    display_name.hash(&mut hasher);
    model_type.hash(&mut hasher);
    hf_model_type.hash(&mut hasher);
    architectures.hash(&mut hasher);
    provider.hash(&mut hasher);
    context_length.hash(&mut hasher);
    tokenizer_path.hash(&mut hasher);
    chat_template.hash(&mut hasher);
    reasoning_parser.hash(&mut hasher);
    tool_parser.hash(&mut hasher);
    if let Some(meta) = metadata {
        1u8.hash(&mut hasher);
        hash_json_value(meta, &mut hasher);
    } else {
        0u8.hash(&mut hasher);
    }
    id2label.len().hash(&mut hasher);
    let mut labels_hash = 0u64;
    for (k, v) in id2label {
        let mut entry = FxHasher::default();
        k.hash(&mut entry);
        v.hash(&mut entry);
        labels_hash ^= entry.finish();
    }
    labels_hash.hash(&mut hasher);
    num_labels.hash(&mut hasher);
    hasher.finish()
}

fn clone_without_aliases(card: &ModelCard) -> ModelCard {
    let ModelCard {
        id,
        display_name,
        aliases: _,
        model_type,
        hf_model_type,
        architectures,
        provider,
        context_length,
        tokenizer_path,
        chat_template,
        reasoning_parser,
        tool_parser,
        metadata,
        id2label,
        num_labels,
    } = card;
    ModelCard {
        id: id.clone(),
        display_name: display_name.clone(),
        aliases: Vec::new(),
        model_type: *model_type,
        hf_model_type: hf_model_type.clone(),
        architectures: architectures.clone(),
        provider: provider.clone(),
        context_length: *context_length,
        tokenizer_path: tokenizer_path.clone(),
        chat_template: chat_template.clone(),
        reasoning_parser: reasoning_parser.clone(),
        tool_parser: tool_parser.clone(),
        metadata: metadata.clone(),
        id2label: id2label.clone(),
        num_labels: *num_labels,
    }
}

fn same_card_metadata(a: &ModelCard, b: &ModelCard) -> bool {
    let ModelCard {
        id,
        display_name,
        aliases: _,
        model_type,
        hf_model_type,
        architectures,
        provider,
        context_length,
        tokenizer_path,
        chat_template,
        reasoning_parser,
        tool_parser,
        metadata,
        id2label,
        num_labels,
    } = a;
    *id == b.id
        && *display_name == b.display_name
        && *model_type == b.model_type
        && *hf_model_type == b.hf_model_type
        && *architectures == b.architectures
        && *provider == b.provider
        && *context_length == b.context_length
        && *tokenizer_path == b.tokenizer_path
        && *chat_template == b.chat_template
        && *reasoning_parser == b.reasoning_parser
        && *tool_parser == b.tool_parser
        && *metadata == b.metadata
        && *id2label == b.id2label
        && *num_labels == b.num_labels
}

/// Whether `worker` shows a model `pick` takes: one of its cards, or its
/// primary model, under which a request that names no model is placed even
/// where its cards leave that model out.
pub(super) fn any_model_shown(worker: &dyn Worker, pick: &mut dyn FnMut(&str) -> bool) -> bool {
    worker.any_model(&mut |card| pick(&card.id)) || pick(worker.model_id())
}

/// Transport and role determine one pool. External providers also belong to `External`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoutingPool {
    HttpRegular,
    GrpcPipelineRegular,
    GrpcPrefill,
    GrpcDecode,
    GrpcEncode,
    HttpPrefill,
    HttpDecode,
    External,
}

impl RoutingPool {
    pub const COUNT: usize = Self::External as usize + 1;

    pub const fn index(self) -> usize {
        self as usize
    }

    fn of(worker: &dyn Worker, runtime: RuntimeType) -> Option<Self> {
        use ConnectionMode::{Grpc, Http, Zmq};
        use WorkerType::{Decode, Encode, Prefill, Regular};

        Some(match (*worker.worker_type(), *worker.connection_mode()) {
            (Regular, Http) => Self::HttpRegular,
            (Regular, Grpc | Zmq) => Self::GrpcPipelineRegular,
            (Prefill, Http) => Self::HttpPrefill,
            (Decode, Http) => Self::HttpDecode,
            (Encode, Http) => return None,
            // Only TokenSpeed's ZMQ wire carries the disaggregation rendezvous.
            (_, Zmq) if runtime != RuntimeType::TokenSpeed => return None,
            (Prefill, Grpc | Zmq) => Self::GrpcPrefill,
            (Decode, Grpc | Zmq) => Self::GrpcDecode,
            (Encode, Grpc | Zmq) => Self::GrpcEncode,
        })
    }

    pub fn matches(self, worker: &dyn Worker) -> bool {
        let runtime = worker.metadata().spec.runtime_type;
        match self {
            Self::External => runtime == RuntimeType::External,
            _ => Self::of(worker, runtime) == Some(self),
        }
    }
}

/// IGW weights regular families. A single router recognizes adapters on every role.
#[derive(Debug, Default)]
pub struct InferencePoolCounts {
    http: usize,
    grpc: usize,
    sglang_grpc_regular: usize,
    has_sglang_grpc: bool,
    model: Option<String>,
    multiple_models: bool,
}

impl InferencePoolCounts {
    fn add(&mut self, worker: &dyn Worker, pool: Option<RoutingPool>, sglang_grpc: bool) {
        self.has_sglang_grpc |= sglang_grpc;
        match pool {
            Some(RoutingPool::HttpRegular) => self.http += 1,
            Some(RoutingPool::GrpcPipelineRegular) => {
                self.grpc += 1;
                self.sglang_grpc_regular += usize::from(sglang_grpc);
            }
            _ => {}
        }
        if !self.multiple_models {
            let mut has_card = false;
            let mut second = |id: &str| {
                id != UNKNOWN_MODEL_ID && self.model.get_or_insert_with(|| id.to_owned()) != id
            };
            self.multiple_models = worker.any_model(&mut |card| {
                has_card = true;
                second(&card.id)
            }) || (!has_card && second(worker.model_id()));
        }
    }

    pub fn http(&self) -> usize {
        self.http
    }

    pub fn grpc(&self) -> usize {
        self.grpc
    }

    pub fn sglang_grpc_regular(&self) -> usize {
        self.sglang_grpc_regular
    }

    pub fn has_sglang_grpc(&self) -> bool {
        self.has_sglang_grpc
    }

    pub fn multiple_models(&self) -> bool {
        self.multiple_models
    }

    pub fn sole_model(&self) -> Option<&str> {
        self.model.as_deref().filter(|_| !self.multiple_models)
    }
}

/// The registry builds the lists and their counts together, before any request can read them.
pub struct RoutingSnapshot {
    members: Workers,
    pools: [Workers; RoutingPool::COUNT],
    on_wire: FxHashMap<(RoutingPool, Wire), Workers>,
    ranks: [RanksByUrl; RoutingPool::COUNT],
    empty: Workers,
    sglang_grpc: [usize; RoutingPool::COUNT],
    scoped: FxHashMap<InferencePoolKey, InferencePoolCounts>,
    several_models: bool,
    /// The positions of the self-hosted members with a card.
    carded_self_hosted: Box<[usize]>,
    /// The position of each self-hosted member, keyed by handle identity.
    self_hosted_at: FxHashMap<usize, usize>,
    /// One live self-hosted representative per distinct card metadata hash in
    /// per-model generations, enabling O(1) validation in [`Self::holds_self_hosted`].
    card_representatives: FxHashMap<u64, CardRepresentativeSlot>,
    fleet: FleetLookups,
}

/// The indexes are left out: they repeat the members, and the base URLs keyed
/// raw would show what a worker's own `Debug` redacts.
impl fmt::Debug for RoutingSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RoutingSnapshot")
            .field("members", &self.members)
            .field("pools", &self.pools)
            .field("sglang_grpc", &self.sglang_grpc)
            .field("scoped", &self.scoped)
            .field("several_models", &self.several_models)
            .finish_non_exhaustive()
    }
}

impl Generation for RoutingSnapshot {
    fn of(members: Workers) -> Self {
        Self::over(members, FleetLookups::default(), true)
    }

    fn of_fleet(members: Workers) -> Self {
        let fleet = FleetLookups::of(&members);
        Self::over(members, fleet, false)
    }

    fn members(&self) -> &Workers {
        &self.members
    }
}

impl RoutingSnapshot {
    fn over(members: Workers, fleet: FleetLookups, index_card_representatives: bool) -> Self {
        let mut pools: [Vec<_>; RoutingPool::COUNT] = Default::default();
        let mut parts = FxHashMap::<(RoutingPool, Wire), Vec<_>>::default();
        let mut ranks: [FxHashMap<&str, Vec<_>>; RoutingPool::COUNT] = Default::default();
        let mut sglang_grpc = [0; RoutingPool::COUNT];
        let mut scoped = FxHashMap::<&str, InferencePoolCounts>::default();
        let mut carded_self_hosted = Vec::new();
        let mut self_hosted_at = FxHashMap::default();
        let mut card_representatives = FxHashMap::<u64, CardRepresentativeSlot>::default();
        for (at, worker) in members.iter().enumerate() {
            let spec = &worker.metadata().spec;
            let pool = RoutingPool::of(worker.as_ref(), spec.runtime_type);
            let wire = Self::wire_of(worker.as_ref());
            let adapter = wire == (RuntimeType::Sglang, ConnectionMode::Grpc);
            let external = spec.runtime_type == RuntimeType::External;
            if !external {
                self_hosted_at.insert(worker_key(worker), at);
                if index_card_representatives {
                    let before = worker.models_generation();
                    let mut has_any = false;
                    let mut pending = Vec::new();
                    worker.any_model(&mut |card| {
                        has_any = true;
                        if before & 1 == 0 {
                            let hash = card_metadata_hash(card);
                            if !card_representatives
                                .get(&hash)
                                .is_some_and(|slot| slot.contains(card))
                            {
                                pending.push((hash, clone_without_aliases(card)));
                            }
                        }
                        false
                    });
                    if has_any {
                        carded_self_hosted.push(at);
                    }
                    if before & 1 == 0
                        && !pending.is_empty()
                        && worker.models_generation() == before
                    {
                        for (hash, card) in pending {
                            let rep = CardRepresentative {
                                card,
                                member_at: at,
                                generation: before,
                            };
                            match card_representatives.entry(hash) {
                                Entry::Vacant(slot) => {
                                    slot.insert(CardRepresentativeSlot::One(Box::new(rep)));
                                }
                                Entry::Occupied(mut slot) => {
                                    slot.get_mut().insert(rep);
                                }
                            }
                        }
                    }
                } else if worker.any_model(&mut |_| true) {
                    carded_self_hosted.push(at);
                }
            }
            for pool in pool
                .into_iter()
                .chain(external.then_some(RoutingPool::External))
            {
                pools[pool.index()].push(worker);
                parts.entry((pool, wire)).or_default().push(worker);
                ranks[pool.index()]
                    .entry(worker.base_url())
                    .or_default()
                    .push(worker);
            }
            if let Some(pool) = pool {
                sglang_grpc[pool.index()] += usize::from(adapter);
            }
            if !external && is_inference_pool_spec(spec) {
                if let Some(label) = spec.labels.get(INFERENCE_POOL_LABEL) {
                    scoped
                        .entry(label)
                        .or_default()
                        .add(worker.as_ref(), pool, adapter);
                }
            }
        }
        let scoped = scoped
            .into_iter()
            .filter_map(|(label, counts)| Some((InferencePoolKey::parse(label).ok()?, counts)))
            .collect();
        // A reader may keep state on a pool list until it drops, so none outlives its generation.
        let empty: Workers = Arc::from([]);
        let part_of = |part: Vec<&Arc<dyn Worker>>, whole: &Workers| {
            if part.len() == whole.len() {
                Arc::clone(whole)
            } else if part.is_empty() {
                Arc::clone(&empty)
            } else {
                part.into_iter().cloned().collect()
            }
        };
        let pools = pools.map(|pool| part_of(pool, &members));
        let on_wire = parts
            .into_iter()
            .map(|((pool, wire), part)| ((pool, wire), part_of(part, &pools[pool.index()])))
            .collect();
        let ranks = ranks.map(|engines| {
            engines
                .into_iter()
                .map(|(url, ranks)| (url.into(), ranks.into_iter().cloned().collect()))
                .collect()
        });
        let mut first = None;
        let several_models = members.iter().any(|worker| {
            any_model_shown(worker.as_ref(), &mut |model_id| {
                *first.get_or_insert_with(|| model_id.to_owned()) != model_id
            })
        });
        Self {
            members,
            pools,
            on_wire,
            ranks,
            empty,
            sglang_grpc,
            scoped,
            several_models,
            carded_self_hosted: carded_self_hosted.into_boxed_slice(),
            self_hosted_at,
            card_representatives,
            fleet,
        }
    }

    pub fn pool(&self, pool: RoutingPool) -> &Workers {
        &self.pools[pool.index()]
    }

    /// The part of `pool` on `runtime` over `connection`, in the pool's
    /// order: the pool's own list where all of it is on that wire.
    pub fn pool_on(
        &self,
        pool: RoutingPool,
        runtime: RuntimeType,
        connection: ConnectionMode,
    ) -> &Workers {
        self.on_wire
            .get(&(pool, (runtime, connection)))
            .unwrap_or(&self.empty)
    }

    /// The wire [`Self::pool_on`] files `worker` under: its runtime and
    /// its transport.
    pub fn wire_of(worker: &dyn Worker) -> (RuntimeType, ConnectionMode) {
        (
            worker.metadata().spec.runtime_type,
            *worker.connection_mode(),
        )
    }

    /// The workers of `pool` at `base_url`, each rank of a data-parallel
    /// engine, in the pool's order.
    pub fn ranks_at(&self, pool: RoutingPool, base_url: &str) -> &[Arc<dyn Worker>] {
        self.ranks[pool.index()]
            .get(base_url)
            .map_or(&[][..], |ranks| &**ranks)
    }

    pub fn sglang_grpc_count(&self, pool: RoutingPool) -> usize {
        self.sglang_grpc[pool.index()]
    }

    pub fn has_sglang_grpc(&self) -> bool {
        self.sglang_grpc != [0; RoutingPool::COUNT]
    }

    pub fn inference_pool(&self, key: &InferencePoolKey) -> Option<&InferencePoolCounts> {
        self.scoped.get(key)
    }

    /// Whether the members show more than one model, untagged ones
    /// `unknown`. A reader that places by the fleet's sole model asks the
    /// fleet it places over, not a count kept beside it.
    pub fn several_models(&self) -> bool {
        self.several_models
    }

    /// The card of id `model_id` of the first self-hosted member that has
    /// one, with aliases omitted. It reads only the self-hosted members with a
    /// card.
    pub fn self_hosted_card(&self, model_id: &str) -> Option<ModelCard> {
        let mut card = None;
        self.carded_self_hosted
            .iter()
            .filter_map(|&at| self.members.get(at))
            .any(|worker| {
                worker.any_model(&mut |candidate| {
                    let hit = candidate.id == model_id;
                    if hit {
                        card = Some(clone_without_aliases(candidate));
                    }
                    hit
                })
            });
        card
    }

    /// Whether any unchanged self-hosted member of this generation serves a
    /// card with the same metadata as `holder` (O(1) via pre-indexed
    /// per-card representatives, with a single owner-identity fallback for the
    /// brief `refresh_models` publish window).
    pub fn holds_self_hosted(&self, holder: CardHolder<'_>) -> bool {
        #[cfg(test)]
        {
            self.holds_self_hosted_with_probes(holder).0
        }
        #[cfg(not(test))]
        {
            if self.self_hosted_at.is_empty() {
                return false;
            }
            if let Some(rep) = self
                .card_representatives
                .get(&holder.hash)
                .and_then(|slot| slot.find(holder.card))
            {
                if rep.generation & 1 == 0
                    && self
                        .members
                        .get(rep.member_at)
                        .is_some_and(|worker| worker.models_generation() == rep.generation)
                {
                    return true;
                }
            }
            holder.owner.generation & 1 == 0
                && self
                    .self_hosted_at
                    .get(&holder.owner.worker)
                    .and_then(|&at| self.members.get(at))
                    .is_some_and(|worker| worker.models_generation() == holder.owner.generation)
        }
    }

    #[cfg(test)]
    fn holds_self_hosted_with_probes(&self, holder: CardHolder<'_>) -> (bool, usize) {
        if self.self_hosted_at.is_empty() {
            return (false, 0);
        }
        let mut probes = 1;
        if let Some(rep) = self
            .card_representatives
            .get(&holder.hash)
            .and_then(|slot| slot.find(holder.card))
        {
            if rep.generation & 1 == 0
                && self
                    .members
                    .get(rep.member_at)
                    .is_some_and(|worker| worker.models_generation() == rep.generation)
            {
                return (true, probes);
            }
        }
        if holder.owner.generation & 1 == 0 {
            probes += 1;
            let hit = self
                .self_hosted_at
                .get(&holder.owner.worker)
                .and_then(|&at| self.members.get(at))
                .is_some_and(|worker| worker.models_generation() == holder.owner.generation);
            return (hit, probes);
        }
        (false, probes)
    }

    /// The published card of `id` together with its fleet owner and card
    /// generation when that owner was read cleanly at publication time.
    pub fn served_card_owner(&self, id: &str) -> Option<(&ModelCard, &Arc<dyn Worker>, u64)> {
        let served = &self.fleet.served_cards;
        let &at = served.by_id.get(id)?;
        let owner = served.card_owners.get(at)?;
        if owner.key.generation & 1 != 0 {
            return None;
        }
        let card = served.cards.get(at)?;
        let worker = self.members.get(owner.member_at)?;
        Some((card, worker, owner.key.generation))
    }

    /// The members that serve `model_id`, in member order: those with a card
    /// of that id or alias, and those with no card. Each comes with the
    /// providers it serves the model as.
    /// Kept by the fleet's generation only, as are the reads below.
    pub fn serving(
        &self,
        model_id: &str,
    ) -> impl Iterator<Item = (&Arc<dyn Worker>, ServedAs<'_>)> {
        let serving = &self.fleet.serving;
        let mut carded = serving.carded.get(model_id).map_or(&[][..], |at| at);
        let mut wildcard = &serving.wildcard[..];
        std::iter::from_fn(move || {
            let take_carded = match (carded.first(), wildcard.first()) {
                (Some(server), Some(&any)) => server.at < any,
                (carded, _) => carded.is_some(),
            };
            let (at, provider) = if take_carded {
                let (server, rest) = carded.split_first()?;
                carded = rest;
                (server.at, server.provider.as_ref())
            } else {
                let (&any, rest) = wildcard.split_first()?;
                wildcard = rest;
                (any, None)
            };
            let worker = self.members.get(at)?;
            let served_as = ServedAs {
                named: provider.or_else(|| worker.default_provider()),
                by_url: serving.by_url.get(&at),
                carded: take_carded,
            };
            Some((worker, served_as))
        })
    }

    /// Whether the members name more than one default provider.
    pub fn several_providers(&self) -> bool {
        self.fleet.serving.several_providers
    }

    /// The cards the self-hosted members serve.
    pub fn served_cards(&self) -> &ServedCards {
        &self.fleet.served_cards
    }

    /// The external members whose reached provider `wanted` takes: the one
    /// their spec names, else their URL's. `wanted` is asked once for each
    /// provider the members reach.
    pub fn external_reaching(
        &self,
        wanted: impl Fn(Option<&ProviderType>) -> bool,
    ) -> impl Iterator<Item = &Arc<dyn Worker>> {
        self.fleet
            .external
            .iter()
            .filter(move |&(reached, _)| wanted(reached.as_ref()))
            .flat_map(|(_, positions)| positions.iter())
            .filter_map(|&at| self.members.get(at))
    }
}

/// The lookups across every member, which only the fleet's generation
/// builds: a worker of many models is not indexed again for each of them.
#[derive(Debug, Default)]
struct FleetLookups {
    serving: ServingIndex,
    served_cards: ServedCards,
    /// The positions of the external members, by their reached provider: as
    /// few groups as there are providers, however many members each has.
    external: FxHashMap<Option<ProviderType>, Box<[usize]>>,
}

impl FleetLookups {
    fn of(members: &Workers) -> Self {
        let mut external = FxHashMap::<Option<ProviderType>, Vec<usize>>::default();
        for (at, worker) in members.iter().enumerate() {
            let spec = &worker.metadata().spec;
            if spec.runtime_type == RuntimeType::External {
                external.entry(reached_provider(spec)).or_default().push(at);
            }
        }
        Self {
            serving: ServingIndex::of(members),
            served_cards: ServedCards::of(members),
            external: external
                .into_iter()
                .map(|(reached, positions)| (reached, positions.into_boxed_slice()))
                .collect(),
        }
    }
}

/// The provider an external worker reaches: the one its spec names, else
/// its URL's.
fn reached_provider(spec: &WorkerSpec) -> Option<ProviderType> {
    spec.provider.clone().or_else(|| url_provider(spec))
}

/// The provider an external worker's URL reaches, where its spec names none.
/// A self-hosted worker's host names none: the gateway speaks its engine's
/// protocol to it, whatever the host.
fn url_provider(spec: &WorkerSpec) -> Option<ProviderType> {
    if spec.runtime_type != RuntimeType::External || spec.provider.is_some() {
        return None;
    }
    ProviderType::from_url(&spec.url)
}

/// The positions in the members of the workers that serve each model.
#[derive(Debug, Default)]
struct ServingIndex {
    /// Keyed by every id and alias of the members' cards, in member order.
    carded: FxHashMap<String, Box<[Server]>>,
    /// The members with no card, which serve any model.
    wildcard: Box<[usize]>,
    /// The provider of each external member's URL, where its spec names none.
    by_url: FxHashMap<usize, ProviderType>,
    several_providers: bool,
}

impl ServingIndex {
    fn of(members: &Workers) -> Self {
        let mut carded = FxHashMap::<String, Vec<Server>>::default();
        let mut wildcard = Vec::new();
        let mut by_url = FxHashMap::default();
        for (at, worker) in members.iter().enumerate() {
            let spec = &worker.metadata().spec;
            if let Some(provider) = url_provider(spec) {
                by_url.insert(at, provider);
            }
            let mut has_card = false;
            worker.any_model(&mut |card| {
                has_card = true;
                for name in std::iter::once(&card.id).chain(&card.aliases) {
                    let server = Server { at, provider: None };
                    match carded.get_mut(name.as_str()) {
                        Some(servers) if servers.last().is_some_and(|last| last.at == at) => {}
                        Some(servers) => servers.push(server),
                        None => {
                            carded.insert(name.clone(), vec![server]);
                        }
                    }
                }
                false
            });
            if !has_card {
                wildcard.push(at);
            }
            // The first registration card naming a model gives its provider:
            // in reverse, the first one writes last.
            for card in spec.models.all().iter().rev() {
                for name in std::iter::once(&card.id).chain(&card.aliases) {
                    let server = carded
                        .get_mut(name.as_str())
                        .and_then(|servers| servers.last_mut());
                    if let Some(server) = server.filter(|server| server.at == at) {
                        server.provider.clone_from(&card.provider);
                    }
                }
            }
        }
        let first = members.first().map(|worker| worker.default_provider());
        Self {
            carded: carded
                .into_iter()
                .map(|(name, positions)| (name, positions.into_boxed_slice()))
                .collect(),
            wildcard: wildcard.into_boxed_slice(),
            by_url,
            several_providers: members
                .iter()
                .any(|worker| Some(worker.default_provider()) != first),
        }
    }
}

/// The providers a member serves a model as.
#[derive(Clone, Copy, Debug)]
pub struct ServedAs<'a> {
    /// Its card's for the model, else its spec's: the one the gateway picks
    /// the model's router by.
    named: Option<&'a ProviderType>,
    /// Its URL's, where it is external and its spec names none.
    by_url: Option<&'a ProviderType>,
    /// Whether this member matched by an explicit card in this snapshot rather than wildcard.
    carded: bool,
}

impl ServedAs<'_> {
    /// Whether a router that `takes` providers takes the member: by the
    /// provider it names, or, naming none, by its URL's too. Neither depends
    /// on the other members.
    pub fn taken_by(self, takes: impl Fn(Option<&ProviderType>) -> bool) -> bool {
        takes(self.named)
            || (self.named.is_none() && self.by_url.is_some_and(|url| takes(Some(url))))
    }

    /// Whether the member matched via an explicit model card in this snapshot rather than wildcard.
    pub fn is_carded(self) -> bool {
        self.carded
    }
}

/// A member that serves a model.
#[derive(Debug)]
struct Server {
    /// Its position in the members.
    at: usize,
    /// The provider its registration card of the model names.
    provider: Option<ProviderType>,
}

/// The self-hosted members' cards, one per id: the first member's.
#[derive(Debug, Default)]
pub struct ServedCards {
    /// Sorted by id.
    cards: Box<[ModelCard]>,
    /// Precomputed metadata hash for each card in `cards` (matching
    /// [`same_card_metadata`]).
    card_hashes: Box<[u64]>,
    /// First non-stale self-hosted fleet owner of each card in `cards`.
    card_owners: Box<[CardOwner]>,
    /// Each id's position in `cards`.
    by_id: FxHashMap<String, usize>,
    /// Each alias as a card of its own, with the id of the card that
    /// declares it, sorted by alias.
    aliases: Box<[(String, ModelCard)]>,
    /// The external members' registration cards, one per id, sorted by id:
    /// the first member's, with its reached provider where the card names
    /// none.
    external: Box<[ModelCard]>,
}

impl ServedCards {
    fn of(members: &Workers) -> Self {
        let mut raw_cards = Vec::new();
        let mut external = Vec::new();
        for (member_at, worker) in members.iter().enumerate() {
            let spec = &worker.metadata().spec;
            if spec.runtime_type == RuntimeType::External {
                let reached = reached_provider(spec);
                external.extend(spec.models.iter().map(|card| {
                    let mut card = card.clone();
                    if card.provider.is_none() {
                        card.provider.clone_from(&reached);
                    }
                    card
                }));
            } else {
                let start = raw_cards.len();
                let before = worker.models_generation();
                let owner = CardOwner {
                    member_at,
                    key: HolderKey::of(worker, before),
                };
                worker.any_model(&mut |card| {
                    raw_cards.push((card.clone(), owner));
                    false
                });
                if before & 1 != 0 || worker.models_generation() != before {
                    for (_, entry_owner) in &mut raw_cards[start..] {
                        *entry_owner = CardOwner::STALE;
                    }
                }
            }
        }
        raw_cards.sort_by(|(a, _), (b, _)| a.id.cmp(&b.id));
        // Every card's aliases, before the duplicates of an id go: two
        // members may give one id different aliases.
        let mut declared: Vec<(String, String)> = raw_cards
            .iter()
            .flat_map(|(card, _)| {
                card.aliases
                    .iter()
                    .map(|alias| (card.id.clone(), alias.clone()))
            })
            .collect();
        declared.sort_unstable();
        declared.dedup();
        let mut cards = Vec::new();
        let mut card_hashes = Vec::new();
        let mut card_owners = Vec::new();
        let mut entries = raw_cards.into_iter().peekable();
        while let Some((winner, mut owner)) = entries.next() {
            while let Some((card, other_owner)) = entries.next_if(|(card, _)| card.id == winner.id)
            {
                if owner == CardOwner::STALE
                    && other_owner != CardOwner::STALE
                    && same_card_metadata(&winner, &card)
                {
                    owner = other_owner;
                }
            }
            card_hashes.push(card_metadata_hash(&winner));
            card_owners.push(owner);
            cards.push(winner);
        }
        // An alias's card is the one its id answers with.
        let mut declared = declared.into_iter().peekable();
        let mut aliases = Vec::<(String, ModelCard)>::new();
        for card in &mut cards {
            let own = std::mem::take(&mut card.aliases);
            while let Some((id, alias)) = declared.next_if(|(id, _)| *id == card.id) {
                aliases.push((
                    id,
                    ModelCard {
                        id: alias,
                        ..card.clone()
                    },
                ));
            }
            card.aliases = own;
        }
        aliases.sort_by(|(a_id, a), (b_id, b)| a.id.cmp(&b.id).then_with(|| a_id.cmp(b_id)));
        external.sort_by(|a, b| a.id.cmp(&b.id));
        external.dedup_by(|a, b| a.id == b.id);
        let by_id = cards
            .iter()
            .enumerate()
            .map(|(at, card)| (card.id.clone(), at))
            .collect();
        Self {
            cards: cards.into_boxed_slice(),
            card_hashes: card_hashes.into_boxed_slice(),
            card_owners: card_owners.into_boxed_slice(),
            by_id,
            aliases: aliases.into_boxed_slice(),
            external: external.into_boxed_slice(),
        }
    }

    /// The external members' registration cards, one per id, sorted by id.
    pub fn external(&self) -> &[ModelCard] {
        &self.external
    }

    /// One card per id, sorted by id.
    pub fn cards(&self) -> &[ModelCard] {
        &self.cards
    }

    /// The card of `id`, not of an alias.
    pub fn card(&self, id: &str) -> Option<&ModelCard> {
        self.by_id.get(id).and_then(|&at| self.cards.get(at))
    }

    /// The card of `id` and its validation token for [`RoutingSnapshot::holds_self_hosted`].
    pub fn card_with_holder(&self, id: &str) -> Option<(&ModelCard, CardHolder<'_>)> {
        let &at = self.by_id.get(id)?;
        let card = self.cards.get(at)?;
        Some((
            card,
            CardHolder {
                card,
                hash: *self.card_hashes.get(at)?,
                owner: self.card_owners.get(at)?.key,
            },
        ))
    }

    /// Each alias's card, sorted by alias, with the id of the card that
    /// declares it. An alias two ids declare is listed under both.
    pub fn aliases(&self) -> impl Iterator<Item = (&str, &ModelCard)> {
        self.aliases.iter().map(|(id, card)| (id.as_str(), card))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{registry::WorkerRegistry, test_support::BasicWorkerBuilder, UNKNOWN_MODEL_ID};

    #[test]
    fn a_removal_cannot_publish_ahead_of_a_join_already_in_the_map() {
        use std::{cell::RefCell, sync::mpsc, thread};

        type Pause = (mpsc::Sender<()>, mpsc::Receiver<()>);
        thread_local! {
            static PAUSE: RefCell<Option<Pause>> = const { RefCell::new(None) };
        }

        #[derive(Debug)]
        struct Paused(RoutingSnapshot);

        impl Generation for Paused {
            fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
                if members.len() == 2 {
                    if let Some((entered, resume)) = PAUSE.take() {
                        entered.send(()).expect("join visible");
                        resume.recv().expect("resume join");
                    }
                }
                Self(RoutingSnapshot::of(members))
            }

            fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
                self.0.members()
            }
        }

        let registry = WorkerRegistry::<Paused>::new();
        let regular = |url, model| {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new(model))
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .build(),
            )
        };
        let first = registry
            .register(regular("grpc://old:1", UNKNOWN_MODEL_ID))
            .expect("first");
        let count = || {
            registry
                .global_generation()
                .0
                .sglang_grpc_count(RoutingPool::GrpcPipelineRegular)
        };
        let (entered, visible) = mpsc::channel();
        thread::scope(|threads| {
            let (resume, paused) = mpsc::channel();
            let workers = &registry;
            threads.spawn(move || {
                PAUSE.set(Some((entered, paused)));
                workers
                    .register(regular("grpc://new:1", "other"))
                    .expect("new");
            });
            visible.recv().expect("the join publishes both workers");
            assert!(registry.get_by_url("grpc://new:1").is_some());
            let (removing, started) = mpsc::channel();
            threads.spawn(move || {
                workers
                    .remove_if(&first, |_| {
                        removing.send(()).expect("remove started");
                        true
                    })
                    .expect("removed");
            });
            started.recv().expect("removal attempted");
            assert!(registry.global_routing_update.try_lock().is_none());
            assert_eq!(count(), 1);
            resume.send(()).expect("resume");
        });
        assert_eq!(count(), 1);
        assert_eq!(
            registry.global_generation().members()[0].url(),
            "grpc://new:1"
        );
    }

    #[test]
    fn every_pool_falls_with_its_generation() {
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://a:1").build());
        let snapshot = RoutingSnapshot::of(Arc::from([worker]));
        let pools = [
            RoutingPool::HttpRegular,
            RoutingPool::GrpcPipelineRegular,
            RoutingPool::GrpcPrefill,
            RoutingPool::GrpcDecode,
            RoutingPool::GrpcEncode,
            RoutingPool::HttpPrefill,
            RoutingPool::HttpDecode,
            RoutingPool::External,
        ]
        .map(|pool| (pool, Arc::downgrade(snapshot.pool(pool))));
        drop(snapshot);
        for (pool, list) in pools {
            assert_eq!(list.strong_count(), 0, "{pool:?}");
        }
    }

    #[test]
    fn a_generation_indexes_its_ranks_by_base_url_and_its_pools_by_wire() {
        let worker = |url: &str, runtime, connection, rank| -> Arc<dyn Worker> {
            let builder = BasicWorkerBuilder::new(url)
                .runtime_type(runtime)
                .connection_mode(connection);
            Arc::new(match rank {
                Some(rank) => builder.dp_config(rank, 2).build(),
                None => builder.build(),
            })
        };
        let (grpc, http) = (ConnectionMode::Grpc, ConnectionMode::Http);
        let members: Workers = Arc::from([
            worker("http://a:1", RuntimeType::Sglang, grpc, Some(0)),
            worker("http://a:1", RuntimeType::Sglang, grpc, Some(1)),
            worker("http://b:1", RuntimeType::Vllm, grpc, None),
            worker("http://c:1", RuntimeType::Sglang, http, None),
        ]);
        let snapshot = RoutingSnapshot::of(Arc::clone(&members));
        let urls = |workers: &[Arc<dyn Worker>]| -> Vec<String> {
            workers
                .iter()
                .map(|worker| worker.url().to_owned())
                .collect()
        };

        let regular = RoutingPool::GrpcPipelineRegular;
        let at = |pool, url| urls(snapshot.ranks_at(pool, url));
        assert_eq!(at(regular, "http://a:1"), urls(&members[..2]));
        assert!(at(RoutingPool::HttpRegular, "http://a:1").is_empty());
        assert!(at(regular, "http://gone:1").is_empty());
        let sglang = snapshot.pool_on(regular, RuntimeType::Sglang, grpc);
        assert_eq!(urls(sglang), urls(&members[..2]));
        let vllm = snapshot.pool_on(regular, RuntimeType::Vllm, grpc);
        assert_eq!(urls(vllm), urls(&members[2..3]));
        assert!(snapshot
            .pool_on(regular, RuntimeType::Sglang, http)
            .is_empty());
        let whole = snapshot.pool(RoutingPool::HttpRegular);
        let on_wire = snapshot.pool_on(RoutingPool::HttpRegular, RuntimeType::Sglang, http);
        assert!(
            Arc::ptr_eq(on_wire, whole),
            "a pool on one wire is its own part"
        );

        let rebuilt = RoutingSnapshot::of(Arc::from([Arc::clone(&members[2])]));
        assert!(rebuilt.ranks_at(regular, "http://a:1").is_empty());
        assert!(rebuilt
            .pool_on(regular, RuntimeType::Sglang, grpc)
            .is_empty());
        assert_eq!(
            urls(rebuilt.ranks_at(regular, "http://b:1")),
            urls(&members[2..3])
        );
    }

    #[test]
    fn sglang_grpc_counts_follow_model_membership() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let worker = |url: &str, role, connection, runtime| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .models(vec![
                        ModelCard::new("base").with_alias("alias"),
                        ModelCard::new("other"),
                    ])
                    .worker_type(role)
                    .connection_mode(connection)
                    .runtime_type(runtime)
                    .build(),
            )
        };
        let counts = |model| {
            let snapshot = registry.generation(model);
            [
                RoutingPool::GrpcPipelineRegular,
                RoutingPool::GrpcPrefill,
                RoutingPool::GrpcDecode,
                RoutingPool::GrpcEncode,
            ]
            .map(|pool| snapshot.sglang_grpc_count(pool))
        };
        for (url, connection, runtime) in [
            ("http://a:1", ConnectionMode::Http, RuntimeType::Sglang),
            ("grpc://b:1", ConnectionMode::Grpc, RuntimeType::Vllm),
            ("tcp://c:1", ConnectionMode::Zmq, RuntimeType::Sglang),
        ] {
            registry
                .register(worker(url, WorkerType::Regular, connection, runtime))
                .expect("register");
        }
        assert!(!registry.generation("base").has_sglang_grpc());
        let grpc = |url, role| worker(url, role, ConnectionMode::Grpc, RuntimeType::Sglang);
        let first = registry
            .register(grpc("grpc://d:1", WorkerType::Prefill))
            .expect("first");
        let second = registry
            .register(grpc("grpc://e:1", WorkerType::Prefill))
            .expect("second");
        assert!(registry.generation("alias").has_sglang_grpc());
        assert!(registry.model_generation(UNKNOWN_MODEL_ID).is_none());
        assert_eq!(counts("missing"), [0; 4]);
        for model in ["base", "alias", "other", UNKNOWN_MODEL_ID] {
            assert_eq!(counts(model), [0, 2, 0, 0]);
        }
        let held = registry.generation("base");
        assert!(registry.replace(&first, grpc("grpc://d:1", WorkerType::Decode)));
        registry.publish_again();
        assert_eq!(held.sglang_grpc_count(RoutingPool::GrpcPrefill), 2);
        assert_eq!(counts("alias"), [0, 1, 1, 0]);
        assert_eq!(counts(UNKNOWN_MODEL_ID), [0, 1, 1, 0]);
        registry.remove(&second).expect("remove prefill");
        assert_eq!(counts("other"), [0, 0, 1, 0]);
        let vllm = worker(
            "grpc://d:1",
            WorkerType::Decode,
            ConnectionMode::Grpc,
            RuntimeType::Vllm,
        );
        assert!(registry.replace(&first, vllm));
        assert!(!registry.generation("base").has_sglang_grpc());
        assert_eq!(counts(UNKNOWN_MODEL_ID), [0; 4]);
    }

    #[test]
    fn a_fleet_shows_several_models_where_its_primaries_or_cards_differ() {
        use crate::test_support::ready_worker;

        let untagged_serving_m = || {
            let worker = ready_worker("http://u:8000", UNKNOWN_MODEL_ID);
            worker.set_models(vec![ModelCard::new("m")]);
            worker
        };
        let cases = [
            ("one model", vec![ready_worker("http://a:8000", "m")], false),
            (
                "untagged workers alone",
                vec![ready_worker("http://u:8000", UNKNOWN_MODEL_ID)],
                false,
            ),
            (
                "two models",
                vec![
                    ready_worker("http://a:8000", "m"),
                    ready_worker("http://b:8000", "n"),
                ],
                true,
            ),
            (
                "an untagged worker whose cards name the other's model",
                vec![ready_worker("http://a:8000", "m"), untagged_serving_m()],
                true,
            ),
        ];
        let wrong: Vec<_> = cases
            .into_iter()
            .filter(|(_, members, several)| {
                RoutingSnapshot::of(members.clone().into()).several_models() != *several
            })
            .map(|(case, ..)| case)
            .collect();
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    #[test]
    fn a_model_is_served_by_the_members_that_support_it_in_member_order() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        for (url, card) in [
            ("http://a:1", Some(ModelCard::new("m").with_alias("alias"))),
            ("http://b:1", None),
            ("http://c:1", Some(ModelCard::new("n"))),
            ("http://d:1", Some(ModelCard::new("m"))),
        ] {
            let builder = BasicWorkerBuilder::new(url);
            let builder = match card {
                Some(card) => builder.model(card),
                None => builder,
            };
            registry.register(Arc::new(builder.build()));
        }
        let fleet = registry.global_generation();
        for model in ["m", "alias", "n", "other"] {
            let urls = |workers: &mut dyn Iterator<Item = &Arc<dyn Worker>>| {
                workers.map(|w| w.url().to_owned()).collect::<Vec<_>>()
            };
            let supporting = urls(&mut fleet.members().iter().filter(|w| w.supports_model(model)));
            let serving = &mut fleet.serving(model).map(|(worker, _)| worker);
            assert_eq!(urls(serving), supporting, "{model}");
            let carded_flags: Vec<_> = fleet
                .serving(model)
                .map(|(worker, served_as)| (worker.url(), served_as.is_carded()))
                .collect();
            for (url, is_carded) in carded_flags {
                assert_eq!(is_carded, url != "http://b:1", "{model} {url}");
            }
        }
    }

    #[test]
    fn the_served_cards_are_the_self_hosted_ones_one_per_id_by_id() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        for (url, runtime, cards) in [
            (
                "http://a:1",
                RuntimeType::Sglang,
                vec![ModelCard::new("n").with_alias("x")],
            ),
            (
                "http://b:1",
                RuntimeType::Sglang,
                vec![
                    ModelCard::new("m").with_alias("y"),
                    ModelCard::new("n").with_alias("z"),
                ],
            ),
            (
                "http://c:1",
                RuntimeType::External,
                vec![ModelCard::new("e")],
            ),
        ] {
            let builder = BasicWorkerBuilder::new(url).runtime_type(runtime);
            registry.register(Arc::new(builder.models(cards).build()));
        }
        let fleet = registry.global_generation();
        let served = fleet.served_cards();
        let ids: Vec<_> = served.cards().iter().map(|card| card.id.as_str()).collect();
        assert_eq!(ids, ["m", "n"]);
        assert_eq!(served.card("m").map(|card| card.id.as_str()), Some("m"));
        assert!(served.card("e").is_none() && served.card("y").is_none());
        let aliases: Vec<_> = served
            .aliases()
            .map(|(id, alias)| (id, alias.id.as_str()))
            .collect();
        assert_eq!(aliases, [("n", "x"), ("m", "y"), ("n", "z")]);
        let external: Vec<_> = served.external().iter().map(|card| &card.id).collect();
        assert_eq!(external, ["e"]);
    }

    #[test]
    fn the_external_members_are_found_by_the_provider_they_reach() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        for (url, provider) in [
            ("https://api.anthropic.com", None),
            ("http://a:1", Some(ProviderType::OpenAI)),
            ("http://b:1", None),
        ] {
            let mut spec = WorkerSpec::new(url);
            spec.provider = provider;
            let builder = BasicWorkerBuilder::from_spec(spec).runtime_type(RuntimeType::External);
            registry.register(Arc::new(builder.build()));
        }
        registry.register(Arc::new(BasicWorkerBuilder::new("http://self:1").build()));
        let fleet = registry.global_generation();
        let urls = |workers: &mut dyn Iterator<Item = &Arc<dyn Worker>>| {
            let mut urls: Vec<_> = workers.map(|w| w.url().to_owned()).collect();
            urls.sort();
            urls
        };
        let unnamed = urls(&mut fleet.external_reaching(|provider| provider.is_none()));
        assert_eq!(unnamed, ["http://b:1"]);
        let anthropic = Some(&ProviderType::Anthropic);
        let reaching = urls(&mut fleet.external_reaching(|provider| provider == anthropic));
        assert_eq!(reaching, ["https://api.anthropic.com"]);
        assert_eq!(urls(&mut fleet.external_reaching(|_| true)).len(), 3);
    }

    #[test]
    fn the_providers_are_several_when_the_workers_defaults_differ_not_their_cards() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let worker = |url: &str, provider: ProviderType| {
            let mut spec = WorkerSpec::new(url);
            spec.provider = Some(provider);
            let anthropic = ModelCard::new("claude").with_provider(ProviderType::Anthropic);
            Arc::new(BasicWorkerBuilder::from_spec(spec).model(anthropic).build())
        };
        registry.register(worker("http://a:1", ProviderType::OpenAI));
        registry.register(worker("http://b:1", ProviderType::OpenAI));
        assert!(!registry.global_generation().several_providers());
        registry.register(worker("http://c:1", ProviderType::Anthropic));
        assert!(registry.global_generation().several_providers());
    }

    #[test]
    fn the_external_members_are_asked_for_once_a_provider_however_many_members() {
        let oci = ProviderType::Custom("oci".to_owned());
        let together = ProviderType::Custom("together".to_owned());
        for members in [8, 512] {
            let registry = WorkerRegistry::<RoutingSnapshot>::new();
            for at in 0..members {
                let mut spec = WorkerSpec::new(format!("http://w{at}:1"));
                spec.provider = Some(if at % 2 == 0 { &oci } else { &together }.clone());
                let builder =
                    BasicWorkerBuilder::from_spec(spec).runtime_type(RuntimeType::External);
                registry.register(Arc::new(builder.build()));
            }
            let fleet = registry.global_generation();
            let asked = std::cell::Cell::new(0);
            let taken = fleet.external_reaching(|provider| {
                asked.set(asked.get() + 1);
                provider == Some(&oci)
            });
            assert_eq!(taken.count(), members / 2);
            assert_eq!(asked.get(), 2, "{members} members");
            let reaching = fleet.external_reaching(|provider| provider == Some(&together));
            assert_eq!(reaching.count(), members / 2);
        }
    }

    #[test]
    fn holds_self_hosted_tracks_worker_identity_and_card_generation() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://a:1")
                .model(ModelCard::new("m").with_context_length(32_768))
                .build(),
        );
        registry.register(Arc::clone(&worker)).expect("register");
        let before = registry.global_generation();
        let (_, holder_before) = before.served_cards().card_with_holder("m").expect("card");
        assert!(registry
            .model_generation("m")
            .expect("model")
            .holds_self_hosted(holder_before));

        assert!(registry.refresh_models(
            &worker,
            vec![ModelCard::new("m").with_context_length(4_096)]
        ));
        let live = registry.model_generation("m").expect("model");
        assert!(!live.holds_self_hosted(holder_before));
        let after = registry.global_generation();
        let (_, holder_after) = after.served_cards().card_with_holder("m").expect("card");
        assert!(live.holds_self_hosted(holder_after));

        let replacement: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://a:1")
                .model(ModelCard::new("m").with_context_length(8_192))
                .build(),
        );
        registry.register_or_replace(replacement);
        assert!(!registry
            .model_generation("m")
            .expect("model")
            .holds_self_hosted(holder_after));
    }

    #[test]
    fn self_hosted_card_omits_aliases_while_preserving_metadata() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        registry
            .register(Arc::new(
                BasicWorkerBuilder::new("http://a:1")
                    .model(
                        ModelCard::new("m")
                            .with_alias("x")
                            .with_alias("y")
                            .with_context_length(4_096),
                    )
                    .build(),
            ))
            .expect("register");
        let card = registry
            .model_generation("m")
            .expect("model")
            .self_hosted_card("m")
            .expect("card");
        assert_eq!(card.id, "m");
        assert_eq!(card.context_length, Some(4_096));
        assert!(card.aliases.is_empty(), "aliases should not be cloned");
    }

    #[test]
    fn holds_self_hosted_retains_equivalent_indexed_holders() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        for url in ["http://w1:1", "http://w2:1", "http://w3:1"] {
            registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(url)
                        .model(ModelCard::new("q"))
                        .build(),
                ))
                .expect("register");
        }
        let urls: Vec<String> = registry
            .global_generation()
            .members()
            .iter()
            .map(|w| w.url().to_owned())
            .collect();
        let (url_c, url_a, url_b) = (&urls[0], &urls[1], &urls[2]);
        registry.register_or_replace(Arc::new(
            BasicWorkerBuilder::new(url_a)
                .model(ModelCard::new("m").with_context_length(32_768))
                .build(),
        ));
        registry.register_or_replace(Arc::new(
            BasicWorkerBuilder::new(url_b)
                .model(
                    ModelCard::new("m")
                        .with_alias("x")
                        .with_context_length(4_096),
                )
                .build(),
        ));
        let worker_c = registry.get_by_url(url_c).expect("worker c");
        assert!(registry.refresh_models(
            &worker_c,
            vec![ModelCard::new("m").with_context_length(4_096)]
        ));
        let fleet = registry.global_generation();
        let (card, holder) = fleet.served_cards().card_with_holder("m").expect("card");
        assert_eq!(card.context_length, Some(4_096));
        assert!(registry
            .model_generation("m")
            .expect("model")
            .holds_self_hosted(holder));
    }

    #[test]
    fn holds_self_hosted_probes_smaller_live_set_during_batch_removal() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let urls: Vec<String> = (0..16).map(|i| format!("http://r-{i}:8000")).collect();
        for url in &urls {
            registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(url)
                        .model(ModelCard::new("m").with_context_length(4_096))
                        .build(),
                ))
                .expect("register");
        }
        let fleet = registry.global_generation();
        let (_, holder) = fleet.served_cards().card_with_holder("m").expect("card");

        let fleet_urls: Vec<String> = fleet.members().iter().map(|w| w.url().to_owned()).collect();
        let survivor_url = fleet_urls.last().expect("survivor").clone();
        let survivor = registry.get_by_url(&survivor_url).expect("survivor worker");

        registry.batch_membership(15, || {
            for url in &fleet_urls[..15] {
                assert!(registry.remove_by_url(url).is_some());
            }
            let live = registry.model_generation("m").expect("survivor generation");
            assert_eq!(live.members().len(), 1);
            let (hit, probes) = live.holds_self_hosted_with_probes(holder);
            assert!(hit);
            assert_eq!(probes, 1);

            // Once the sole survivor's cards change in place, the older holder must fail.
            survivor.set_models(vec![ModelCard::new("m").with_context_length(8_192)]);
            assert!(!live.holds_self_hosted(holder));
        });
    }

    #[test]
    fn holds_self_hosted_stays_constant_probes_with_many_equivalent_and_distinct_replicas() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        for i in 0..101 {
            registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(format!("http://eq-{i}:8000"))
                        .model(ModelCard::new("m").with_context_length(4_096))
                        .build(),
                ))
                .expect("register equivalent");
        }
        for i in 0..99 {
            registry
                .register(Arc::new(
                    BasicWorkerBuilder::new(format!("http://diff-{i}:8000"))
                        .model(ModelCard::new("m").with_context_length(10_000 + i))
                        .build(),
                ))
                .expect("register distinct");
        }
        let fleet = registry.global_generation();
        // Force a 4_096 card to win `ServedCards` by finding the first fleet member and checking
        // which card won; if a distinct worker won, replace it with 4_096 so we have 101+
        // equivalent 4_096 holders and 99 distinct workers.
        let fleet_urls: Vec<String> = fleet.members().iter().map(|w| w.url().to_owned()).collect();
        let first_url = fleet_urls[0].clone();
        if first_url.starts_with("http://diff-") {
            registry.register_or_replace(Arc::new(
                BasicWorkerBuilder::new(&first_url)
                    .model(ModelCard::new("m").with_context_length(4_096))
                    .build(),
            ));
            registry
                .register(Arc::new(
                    BasicWorkerBuilder::new("http://diff-extra:8000")
                        .model(ModelCard::new("m").with_context_length(99_999))
                        .build(),
                ))
                .expect("register replacement distinct");
        }
        let fleet = registry.global_generation();
        let (card, holder) = fleet.served_cards().card_with_holder("m").expect("card");
        assert_eq!(card.context_length, Some(4_096));

        let eq_urls: Vec<String> = fleet
            .members()
            .iter()
            .filter(|w| w.models().first().and_then(|c| c.context_length) == Some(4_096))
            .map(|w| w.url().to_owned())
            .collect();
        assert!(eq_urls.len() >= 101);

        // Leave only the first equivalent holder alongside 99 distinct replicas during a batch.
        registry.batch_membership(eq_urls.len() + 1, || {
            for url in &eq_urls[1..] {
                assert!(registry.remove_by_url(url).is_some());
            }
            let live = registry.model_generation("m").expect("live generation");
            assert_eq!(live.members().len(), 100);
            let (hit, probes) = live.holds_self_hosted_with_probes(holder);
            assert!(hit, "surviving first equivalent holder must validate");
            assert!(
                probes <= 2,
                "holds_self_hosted must stay O(1) during batch removal, got {probes} probes"
            );

            // Removing the last equivalent holder must also miss in O(1), not scan 99 replicas.
            assert!(registry.remove_by_url(&eq_urls[0]).is_some());
            let live = registry.model_generation("m").expect("distinct generation");
            assert_eq!(live.members().len(), 99);
            let (hit, probes) = live.holds_self_hosted_with_probes(holder);
            assert!(
                !hit,
                "distinct-only generation must not validate 4_096 card"
            );
            assert!(
                probes <= 2,
                "holds_self_hosted miss must stay O(1) across 99 replicas, got {probes} probes"
            );
        });
    }
}
