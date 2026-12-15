//! An in-process host for single workers, prefill/decode pairs and pairs behind encoders.
//! [`Program::start`] shares the registry with the engine, so the host need not report
//! membership changes separately.
//!
//! [`Program::serve`] uses the same placement call for all three plans. A route handles
//! circuit breaker counts and rank selection after placement. This example omits both.
//! The only demand is a retry's wire. Encode requests carry no images or item references.

use std::{
    borrow::Cow,
    future::Future,
    sync::{Arc, OnceLock},
};

use http::HeaderMap;
use kv_index::{ModelTrees, TenantId, TokenTree};
use smg_grand_central::{
    document::{AppliedSpec, ModeSettings, PolicySettings, RoutingSettings},
    engine::{
        CacheIndex, CacheIndexes, Demands, EncodeClasses, EncodeItems, EncodeLists, EncodeMember,
        EncoderFacts, FixedFacts, HeaderRead, Identity, InProcess, LentList, ModelLists,
        PairAdmission, PairLists, PartnerClasses, Phase, PlaceRequest, Prompt, PromptEntry,
        PublishedList, TokenKey, Unplaced, WorkerData, WorkerId, WorkerLists, WorkerRule,
    },
    policies::consistent_hashing::LentRing,
    store::{EncodeHandoff, EncodeOffer},
    tracking::{Outcome, Placement, Side, TransportClass},
};
use smg_worker::{
    identity::basic::Worker,
    load::{inflight::WorkerLoadGuard, state::LoadReceiver},
    registry::{Generation, WorkerRegistry},
    worker::WorkerType,
};

use crate::ring::Ring;

pub const ATTEMPTS: usize = 3;

/// Default when [`Program::serve`] cannot place an attempt. See [`Answer::status`].
pub const NO_WORKER: u16 = 503;

/// Must match `is_retryable_status` in the gateway's shared retry layer.
pub const ASKED_AGAIN: [u16; 6] = [408, 429, 500, 502, 503, 504];

/// This host treats a worker's 500 as work that would fail again on the same engine.
/// Other [`ASKED_AGAIN`] replies mean the request went unserved and may return to that worker.
pub const OWN_ANSWER: u16 = 500;

/// A send returns this sentinel when it reached no worker.
pub const UNANSWERED: u16 = 0;

/// Client status for [`UNANSWERED`]. It belongs to [`ASKED_AGAIN`].
pub const NOT_REACHED: u16 = 502;

/// Must match `emptied_by` when the engine sheds under the route's rule.
const RULED_OUT: &str = "admits";

/// Convert a send's number once so [`UNANSWERED`] stays distinct from a worker reply.
#[derive(Clone, Copy)]
pub enum Reply {
    Status(u16),
    Unanswered,
}

impl From<u16> for Reply {
    fn from(answered: u16) -> Self {
        if answered == UNANSWERED {
            Self::Unanswered
        } else {
            Self::Status(answered)
        }
    }
}

impl Reply {
    const fn status(self) -> u16 {
        match self {
            Self::Status(status) => status,
            Self::Unanswered => NOT_REACHED,
        }
    }

    /// Only a worker reply can rule out its engine, regardless of the client status.
    const fn own(self) -> bool {
        matches!(self, Self::Status(OWN_ANSWER))
    }

    const fn class(self) -> TransportClass {
        match self {
            Self::Unanswered => TransportClass::ConnectFailed,
            Self::Status(..400) => TransportClass::Ok,
            Self::Status(408 | 504) => TransportClass::Timeout,
            Self::Status(400..500) => TransportClass::ClientError,
            Self::Status(_) => TransportClass::ServerError,
        }
    }
}

/// As in the gateway, a base address identifies all ranks of one engine. Each recorded
/// [`OWN_ANSWER`] excludes only the answering engine for the rest of this request.
/// The HTTP gateway may exclude the partner instead if that is the only way to keep an
/// available pair its ledger admits. With no such alternative it may stop before retrying.
fn note(own_answers: &mut Vec<String>, worker: &dyn Worker, reply: Reply) {
    if reply.own() {
        own_answers.push(worker.base_url().to_owned());
    }
}

/// Rendezvous handoff compares nonempty runtime names for equality without interpreting them.
const RUNTIME: &str = "example";

/// The host assigns each runtime and transport pair a distinct nonzero wire number.
/// A nonzero demand requires an exact match before any stage. Hosts with unbound retries
/// can pass zero for no wire demand. This example models a route reusing a request built
/// for its first worker's wire. On pair retries the first prefill's wire binds both sides,
/// including any second decode decision.
fn wire(worker: &dyn Worker) -> u32 {
    let runtime = worker.metadata().spec.runtime_type as u32;
    let transport = *worker.connection_mode() as u32;
    ((runtime + 1) << 8) | (transport + 1)
}

fn facts_of(worker: &Arc<dyn Worker>) -> FixedFacts {
    let mut facts = FixedFacts::default();
    facts.demands.runtime = wire(worker.as_ref());
    facts
}

/// Gateway defaults except for `policy`. The default mode routes to single workers.
pub fn settings(policy: PolicySettings) -> RoutingSettings {
    RoutingSettings {
        policy,
        ..RoutingSettings::default()
    }
}

/// Use `policy` on both sides of a prefill/decode pair. Keep other gateway defaults.
pub fn pair_settings(policy: PolicySettings) -> RoutingSettings {
    RoutingSettings {
        mode: ModeSettings::PrefillDecode {
            prefill_policy: None,
            decode_policy: None,
        },
        ..settings(policy)
    }
}

/// As in [`pair_settings`], both sides use `policy`. Encoders default to `consistent_hashing`.
pub fn encode_settings(policy: PolicySettings) -> RoutingSettings {
    RoutingSettings {
        mode: ModeSettings::EncodePrefillDecode {
            encode_policy: None,
            prefill_policy: None,
            decode_policy: None,
        },
        ..settings(policy)
    }
}

/// As in the gateway, the configured mode selects lists when the model has a generation.
/// The plan does not depend on which workers are present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    Single,
    Pair,
    Encode,
}

impl Plan {
    /// Returns `None` for modes this example does not serve.
    pub fn of(settings: &RoutingSettings) -> Option<Self> {
        match settings.mode {
            ModeSettings::Regular => Some(Self::Single),
            ModeSettings::PrefillDecode { .. } => Some(Self::Pair),
            ModeSettings::EncodePrefillDecode { .. } => Some(Self::Encode),
            _ => None,
        }
    }
}

/// Requests and upkeep share one model generation's lists and cells. The only fixed fact
/// this host adds is the wire, omitted for encoders because retries carry no items.
#[derive(Debug)]
pub struct Lists {
    members: Arc<[Arc<dyn Worker>]>,
    cut: OnceLock<Cut>,
}

/// Each list keeps registry order and starts with its own empty cell. The host lends each
/// list in full and allows every prefill to pair with every decode.
/// With one runtime and rendezvous handoff, [`EncodeClasses::derive`] lets every encoder
/// hand items to every prefill.
#[derive(Debug)]
struct Cut {
    single: PublishedList,
    prefill: PublishedList,
    decode: PublishedList,
    encode: PublishedList,
    classes: PartnerClasses,
    /// Indexed by position in `encode`.
    encoder_facts: Box<[EncoderFacts]>,
    /// Encode class by position in `prefill`.
    prefill_classes: Box<[u32]>,
    ring: Ring,
}

impl Generation for Lists {
    /// Under the registry guard, read no worker and take no lock. Build lists in `Lists::cut`.
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        Self {
            members,
            cut: OnceLock::new(),
        }
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.members
    }
}

impl Lists {
    /// The first caller builds the lists while others wait. A request does this work only
    /// if it beats the engine's task after a membership change.
    fn cut(&self) -> &Cut {
        self.cut.get_or_init(|| {
            let of = |kind: WorkerType| -> Arc<[Arc<dyn Worker>]> {
                let members = self.members.iter();
                let of_kind = members.filter(|worker| *worker.worker_type() == kind);
                of_kind.cloned().collect()
            };
            let (prefills, decodes) = (of(WorkerType::Prefill), of(WorkerType::Decode));
            let encoders = of(WorkerType::Encode);
            let every: Vec<u32> = (0u32..).take(decodes.len()).collect();
            let partners = prefills.iter().map(|_| every.as_slice());
            let mut offer = EncodeOffer::default();
            offer.handoff = EncodeHandoff::Rendezvous;
            let member = EncodeMember::of(RUNTIME, &offer);
            let ends = EncodeClasses::derive(
                encoders.iter().map(|_| member),
                prefills.iter().map(|_| member),
            );
            let classed = (0..prefills.len()).map(|place| ends.prefill_class(place));
            Cut {
                classes: PartnerClasses::number(decodes.len(), partners),
                encoder_facts: ends.encoder_facts(encoders.iter().map(|_| &offer)),
                prefill_classes: classed.collect(),
                ring: Ring::of(self.members.iter().map(|worker| worker.url())),
                single: PublishedList::with_facts(of(WorkerType::Regular), facts_of),
                prefill: PublishedList::with_facts(prefills, facts_of),
                decode: PublishedList::with_facts(decodes, facts_of),
                encode: PublishedList::new(encoders),
            }
        })
    }

    /// One ring covers all worker kinds in this generation.
    pub fn ring(&self) -> &Ring {
        &self.cut().ring
    }

    fn lent(&self) -> LentList<'_> {
        self.cut().single.lent()
    }

    fn pair(&self) -> PairLists<'_> {
        let cut = self.cut();
        PairLists::of(
            cut.prefill.lent(),
            cut.decode.lent(),
            &cut.classes,
            &NoLimit,
        )
    }

    fn encode(&self) -> EncodeLists<'_> {
        let cut = self.cut();
        EncodeLists::of(
            self.pair(),
            cut.encode.lent(),
            &cut.encoder_facts,
            &cut.prefill_classes,
        )
    }
}

/// The gateway checks its prefill queue and decode rooms. This host limits neither side.
/// For whole-list decisions, reporting both sides open skips per-worker calls to this gate.
#[derive(Debug)]
struct NoLimit;

impl PairAdmission for NoLimit {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }

    fn open_sides(&self) -> (bool, bool) {
        (true, true)
    }
}

/// After a membership change the engine's task tries to fill the current generation's
/// empty cells for nonempty lists. A request can reuse a cell if the task fills it first.
#[derive(Debug)]
struct PublishedLists(Arc<WorkerRegistry<Lists>>);

impl ModelLists for PublishedLists {
    fn lists_of(&self, model: &str, hand: &mut dyn FnMut(LentList<'_>)) {
        // Release the registry guard before building lists or handing them off for worker reads.
        let Some(lists) = self.0.model_generation(model) else {
            return;
        };
        let cut = lists.cut();
        for list in [&cut.single, &cut.prefill, &cut.decode, &cut.encode] {
            if !list.workers().is_empty() {
                hand(list.lent());
            }
        }
    }
}

/// Reuse the host's token tree per model for sent prefixes. This host always creates the
/// empty store. If trees need a task, check `Needs::sent_prefixes` first, as the gateway does.
/// The engine only calls the tree's match, which can pick a single worker and record the
/// prompt in one descent. The host handles [`Program::trim`] and [`Program::leave`].
/// Pairs can borrow a tree per phase ([`CacheIndexes::token_tree`]). This host lends none
/// for pairs, so they use the engine's record when reading sent prefixes.
/// This host uses token IDs only, so it needs no text tree. It assumes workers publish
/// no cache events and keeps no index of them.
struct Trees(Arc<ModelTrees>);

impl CacheIndexes for Trees {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        None
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }

    fn token_tree(&self, model: &str, phase: Phase) -> Option<Arc<TokenTree>> {
        match phase {
            Phase::Single => Some(self.0.token_tree_or_new(model)),
            Phase::Prefill | Phase::Decode | Phase::Encode => None,
        }
    }
}

/// Expose only `place` after startup. A second decode decision goes through its placement.
struct Engine(&'static InProcess);

impl Engine {
    fn place<'a>(&self, request: &PlaceRequest<'a>) -> Result<Placement<'a>, Unplaced> {
        self.0.place(request)
    }
}

/// The first attempt uses zero for both attempt number and wire, with no tried workers or rule.
/// Count attempts separately from tried workers. On retry, list each failed attempt's single
/// worker or both workers of its pair, even if prefill failed before decode. Omit encoders.
/// The first recorded [`OWN_ANSWER`] activates the route's rule for all subsequent retries.
#[derive(Clone, Copy, Default)]
pub struct Stated<'a> {
    number: u8,
    tried: &'a [WorkerId],
    wire: u32,
    admits: Option<WorkerRule<'a>>,
}

/// Keep client tokens out of logs.
#[derive(Clone, Copy)]
pub struct Asked<'a> {
    pub model: &'a str,
    pub headers: Option<&'a HeaderMap>,
    /// Caller-supplied content hashes, empty for no items. Only the encode plan uses them.
    pub items: &'a [Identity<'a>],
    /// Tokenized prompt. Use `None` to omit both the prompt and its tree entry.
    pub tokens: Option<&'a [u32]>,
}

/// This host's workers share one cache partition, so plain hash seeds and no marker suffice.
/// With partitioned caches, prefix the token IDs with a marker filling whole pages and
/// supply the partition's seeds with the prompt.
impl PromptEntry for Asked<'_> {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        Some(TokenKey::of(Cow::Borrowed(self.tokens?), 0))
    }
}

/// Keep the placement and load guards through the response, including streaming.
/// Sequential dispatch releases the prefill guard early, at its reported end.
/// As in the gateway, count the decode from placement even for sequential dispatch.
/// If a second decision changes the decode or its key, move the count in `Self::follow_decode`.
/// Count each item on its encoder only during its send, with no routing key, as the gateway does.
pub struct InFlight {
    pub placement: Placement<'static>,
    /// The single worker or the pair's prefill.
    first: Option<WorkerLoadGuard>,
    decode: Option<WorkerLoadGuard>,
}

impl InFlight {
    /// Sides in send order.
    pub fn sides(&self) -> &'static [Side] {
        if self.placement.decode.is_some() {
            &[Side::Prefill, Side::Decode]
        } else {
            &[Side::Single]
        }
    }

    pub fn worker(&self, side: Side) -> &Arc<dyn Worker> {
        match (side, &self.placement.decode) {
            (Side::Decode, Some(decode)) => decode,
            _ => &self.placement.worker,
        }
    }

    /// Report the single worker or both sides of a joint dispatch before the first send.
    /// Guard creation counts load. [`Placement::sent`] reports dispatch.
    pub fn sent(&mut self) {
        for &side in self.sides() {
            self.placement.sent(side);
        }
    }

    /// `Placement::decode_again_keyed` can return a different key even for the same decode.
    /// Keep the old key on `None`. Count a new key before releasing the old key. If the
    /// decode changes, count it before releasing the old worker. Otherwise keep the guard.
    fn follow_decode(&mut self, key: Option<&str>) {
        let Some(decode) = &self.placement.decode else {
            return;
        };
        let Some(guard) = self.decode.take() else {
            return;
        };
        let guard = match key {
            Some(key) => guard.under_key(key),
            None => guard,
        };
        self.decode = Some(if guard.counts(decode) {
            guard
        } else {
            guard.onto(Arc::clone(decode))
        });
    }

    /// Report the send's client status and transport class. Pass the raw send result or a reply.
    pub fn ended(&mut self, side: Side, reply: impl Into<Reply>) {
        let reply = reply.into();
        let outcome = Outcome::reported(reply.status(), reply.class());
        self.placement.ended(side, outcome);
    }

    /// Sequential dispatch frees the drained prefill as in the gateway. Here the prefill still
    /// counts during the second decision because this placement reports its end afterward.
    /// A host holding the sides separately may release the prefill before that decision.
    fn prefill_ended(&mut self, reply: Reply) {
        self.ended(Side::Prefill, reply);
        drop(self.first.take());
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Answer {
    /// Addresses in send order, including encode items before the pair. See [`Program::serve`].
    pub sent: Vec<String>,
    /// Last attempt's status. If placement fails, return [`NO_WORKER`] unless the engine
    /// sheds under `admits` because the rule left no worker. Then return [`OWN_ANSWER`].
    pub status: u16,
    pub unplaced: Option<Unplaced>,
}

type Sends = Box<dyn Fn(&dyn Worker) -> u16 + Send + Sync>;

pub struct Program {
    registry: Arc<WorkerRegistry<Lists>>,
    engine: Engine,
    plan: Plan,
    sends: Sends,
    in_turn: bool,
    trees: Arc<ModelTrees>,
}

impl Program {
    /// The engine lives until process exit. Use the same settings for [`Plan::of`]
    /// and [`RoutingSettings::policy_document`]. Pass the load monitor's channel if present.
    /// Sends return a worker status or [`UNANSWERED`]. Token tree pages use the spec's block size.
    ///
    /// Spawn the returned task on the host runtime before serving requests. It handles load
    /// snapshot updates and upkeep, including stage notifications for joins and departures.
    pub fn start(
        plan: Plan,
        spec: AppliedSpec,
        loads: Option<LoadReceiver>,
        sends: impl Fn(&dyn Worker) -> u16 + Send + Sync + 'static,
    ) -> (Self, impl Future<Output = ()> + Send + 'static) {
        let registry = Arc::new(WorkerRegistry::new());
        let handed: Arc<WorkerRegistry<Lists>> = Arc::clone(&registry);
        let trees = Arc::new(ModelTrees::new(spec.block_size() as usize));
        let lent: Arc<dyn CacheIndexes> = Arc::new(Trees(Arc::clone(&trees)));
        let data = WorkerData::of(handed, loads, Some(lent));
        let (engine, task) = InProcess::start(spec, data);
        engine.set_lists(Arc::new(PublishedLists(Arc::clone(&registry))));
        let program = Self {
            registry,
            engine: Engine(engine),
            plan,
            sends: Box::new(sends),
            in_turn: false,
            trees,
        };
        (program, task)
    }

    /// Send the decode after a successful prefill. By default the route dispatches both sides
    /// together. Sequential dispatch sets [`PlaceRequest::decode_again`] on pair requests.
    /// To allow a second decision, also set `plans.pd-pair.decode` in the generated spec to
    /// pick the decode after prefill. Routing settings express neither choice. [`Self::serve`]
    /// asks again only if the placement still reports the decode as chosen.
    #[must_use]
    pub fn in_turn(mut self) -> Self {
        self.in_turn = true;
        self
    }

    /// Publish a new model generation. Return `false` if a worker already holds the address.
    pub fn join(&self, worker: Arc<dyn Worker>) -> bool {
        self.registry.register(worker).is_some()
    }

    /// The registry also accepts addresses without a scheme. Return `false` on no match.
    /// Use the removed worker's own URL for the tree purge, as the engine does for prompt
    /// entries and stage notifications. Size eviction alone can leave stale entries indefinitely.
    /// As in the gateway, a worker rejoining at that address starts without prompts unless
    /// a decision in flight at removal writes one after the purge.
    pub fn leave(&self, address: &str) -> bool {
        let Some(left) = self.registry.remove_by_url(address) else {
            return false;
        };
        self.trees.remove_tenant(&TenantId::from(left.url()));
        true
    }

    /// Limit each model's tree to `tokens` tokens. The caller runs this pass explicitly.
    /// A host can schedule it on its own timer with its configured limit.
    pub fn trim(&self, tokens: usize) {
        self.trees.evict_token_trees(tokens, |_, _| {});
    }

    /// `None` until the engine asks for the tree. Specs that ignore sent prefixes never ask.
    pub fn tree(&self, model: &str) -> Option<Arc<TokenTree>> {
        self.trees.token_tree(model)
    }

    pub fn published(&self, model: &str) -> Option<Arc<Lists>> {
        self.registry.model_generation(model)
    }

    /// Fetch the model generation for each call, including a second decode decision.
    /// Without one, lend no lists or items. Only attempt zero can carry items, and only
    /// with encode lists. Without items those lists route as a pair.
    /// Supply prompt tokens and the tree entry on every attempt when available. Here only
    /// decisions that read the tree consult the entry.
    fn request<'a>(
        &self,
        asked: &'a Asked<'a>,
        lists: Option<&'a Lists>,
        stated: Stated<'a>,
    ) -> PlaceRequest<'a> {
        let lent = match (lists, self.plan) {
            (None, _) => WorkerLists::None,
            (Some(lists), Plan::Single) => WorkerLists::Single(lists.lent()),
            (Some(lists), Plan::Pair) => WorkerLists::Pair(lists.pair()),
            (Some(lists), Plan::Encode) => WorkerLists::Encode(lists.encode()),
        };
        let headers: &dyn HeaderRead = match asked.headers {
            Some(headers) => headers,
            None => &(),
        };
        // `EncodeItems` cannot be constructed by struct literal outside the crate.
        let mut items = EncodeItems::default();
        items.keys = asked.items;
        let lends = matches!(lent, WorkerLists::Encode(_));
        let carries = stated.number == 0 && lends && !asked.items.is_empty();
        let ring = lists.map(|lists| lists.ring() as &dyn LentRing);
        let mut demands = Demands::default();
        demands.runtime = stated.wire;
        let mut prompt = Prompt::NONE;
        if asked.tokens.is_some() {
            prompt.tokens = asked.tokens;
            prompt.entry = Some(asked);
        }
        let mut request = PlaceRequest::of(asked.model, lent);
        request.prompt = prompt;
        request.headers = headers;
        request.demands = demands;
        request.encode = carries.then_some(items);
        request.attempt = stated.number;
        request.tried = stated.tried;
        request.decode_again = self.in_turn;
        request.ring = ring;
        request.admits = stated.admits;
        request
    }

    /// Ask once on the current generation. Use [`Stated::default`] for the first attempt.
    /// [`InFlight`] initially counts the single worker or pair under the placement's routing key.
    /// The guards take that key before [`Placement::kept`] discards it.
    ///
    /// # Errors
    ///
    /// Why the engine named no worker.
    pub fn place(&self, asked: &Asked<'_>, stated: Stated<'_>) -> Result<InFlight, Unplaced> {
        let lists = self.published(asked.model);
        let request = self.request(asked, lists.as_deref(), stated);
        let placement = self.engine.place(&request)?;
        let key = placement.routing_key;
        let guard = placement.guard_ahead(key);
        let decode = placement.decode.as_ref();
        let decode = decode.map(|decode| WorkerLoadGuard::with_key(Arc::clone(decode), key));
        Ok(InFlight {
            placement: placement.kept(),
            first: Some(guard),
            decode,
        })
    }

    fn send(&self, worker: &dyn Worker) -> Reply {
        (self.sends)(worker).into()
    }

    /// Retry single or pair sends on [`ASKED_AGAIN`] up to [`ATTEMPTS`] total attempts.
    /// This example omits the gateway's retry delay and response flags that can forbid retries.
    /// Where used, `not-tried` skips tried workers on a side while that side has an eligible
    /// untried worker on the retry's wire. A lone eligible worker can serve again.
    /// An empty wire leaves no endpoint. Retries ask the engine even if the rule may exclude all.
    ///
    /// Send all placed items once before the pair. If any fail, return the first failure
    /// without sending the pair or retrying. As in the gateway, pair retries omit items.
    ///
    /// A failed prefill sets the status even if the jointly dispatched decode also fails.
    /// [`Self::in_turn`] skips decode on prefill failure. After prefill success, decode sets
    /// the status. Only an [`OWN_ANSWER`] from the side that sets the status excludes its engine.
    pub fn serve(&self, asked: &Asked<'_>) -> Answer {
        let (mut tried, mut sent, mut attempts) = (Vec::new(), Vec::new(), 0u8);
        let mut pinned = 0;
        let mut own_answers = Vec::new();
        loop {
            // During `place` the rule must be read-only and may see workers in any state.
            let rule: WorkerRule<'_> =
                &|worker: &dyn Worker| !own_answers.iter().any(|noted| noted == worker.base_url());
            let stated = Stated {
                number: attempts,
                tried: &tried,
                wire: pinned,
                admits: (!own_answers.is_empty()).then_some(rule),
            };
            let placed = self.place(asked, stated);
            attempts += 1;
            let mut attempt = match placed {
                Ok(attempt) => attempt,
                Err(unplaced) => {
                    let ruled_out = matches!(
                        unplaced,
                        Unplaced::Shed {
                            emptied_by: RULED_OUT,
                            ..
                        }
                    );
                    return Answer {
                        sent,
                        status: if ruled_out { OWN_ANSWER } else { NO_WORKER },
                        unplaced: Some(unplaced),
                    };
                }
            };
            // A gateway with rendezvous handoff launches items alongside the pair.
            let mut status = 0;
            for encoder in attempt.placement.encoders.workers() {
                let reply = {
                    // Encoders have no lease to report.
                    let _counted = WorkerLoadGuard::with_key(Arc::clone(encoder), None);
                    self.send(encoder.as_ref())
                };
                sent.push(encoder.url().to_owned());
                if status < 400 {
                    status = reply.status();
                }
            }
            if status >= 400 {
                // Dropping the placement releases the unsent pair.
                return Answer {
                    sent,
                    status,
                    unplaced: None,
                };
            }
            if self.in_turn && attempt.placement.decode.is_some() {
                let (side, reply) = self.sent_in_turn(asked, &mut attempt, stated, &mut sent);
                note(&mut own_answers, attempt.worker(side).as_ref(), reply);
                status = reply.status();
            } else {
                attempt.sent();
                for &side in attempt.sides() {
                    let worker = Arc::clone(attempt.worker(side));
                    let reply = self.send(worker.as_ref());
                    attempt.ended(side, reply);
                    sent.push(worker.url().to_owned());
                    if status < 400 {
                        status = reply.status();
                        note(&mut own_answers, worker.as_ref(), reply);
                    }
                }
            }
            if !ASKED_AGAIN.contains(&status) || usize::from(attempts) == ATTEMPTS {
                return Answer {
                    sent,
                    status,
                    unplaced: None,
                };
            }
            if pinned == 0 {
                pinned = wire(attempt.placement.worker.as_ref());
            }
            tried.push(attempt.placement.id());
            tried.extend(attempt.placement.decode_id());
        }
    }

    /// Report prefill dispatch before sending. If prefill fails, dropping the attempt releases
    /// the decode guard and any decode booking. After success, check `Placement::decode_chosen`
    /// as the gateway does. Ask again only if chosen, before reporting prefill end.
    /// If the second ask succeeds, report prefill end before decode dispatch. Otherwise report
    /// the original decode's dispatch first, as prefill end would release a decode still chosen.
    fn sent_in_turn(
        &self,
        asked: &Asked<'_>,
        attempt: &mut InFlight,
        stated: Stated<'_>,
        sent: &mut Vec<String>,
    ) -> (Side, Reply) {
        attempt.placement.sent(Side::Prefill);
        let prefill = Arc::clone(attempt.worker(Side::Prefill));
        let reply = self.send(prefill.as_ref());
        sent.push(prefill.url().to_owned());
        if reply.status() >= 400 {
            attempt.prefill_ended(reply);
            return (Side::Prefill, reply);
        }
        // A spec may book both sides together, or the engine may book the whole request
        // regardless of the route. A second ask would then be refused without a decision.
        let taken = attempt.placement.decode_chosen() && {
            let lists = self.published(asked.model);
            let mut request = self.request(asked, lists.as_deref(), stated);
            // The first decode still has the guard. Discount one in flight if its ID is listed.
            request.counted_on_decode = true;
            // Apply any borrowed key while `request` lives.
            let keyed = attempt.placement.decode_again_keyed(&request);
            keyed.is_ok_and(|key| {
                attempt.follow_decode(key);
                true
            })
        };
        if taken {
            attempt.prefill_ended(reply);
            attempt.placement.sent(Side::Decode);
        } else {
            attempt.placement.sent(Side::Decode);
            attempt.prefill_ended(reply);
        }
        let decode = Arc::clone(attempt.worker(Side::Decode));
        let reply = self.send(decode.as_ref());
        attempt.ended(Side::Decode, reply);
        sent.push(decode.url().to_owned());
        (Side::Decode, reply)
    }
}
