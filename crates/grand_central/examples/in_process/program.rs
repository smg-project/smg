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
    runtime::PoolRoutingSummary,
    worker::WorkerType,
};

use crate::ring::Ring;

pub const ATTEMPTS: usize = 3;

/// The status [`Program::serve`] answers when it cannot place an attempt, unless the route's rule
/// left no worker.
pub const NO_WORKER: u16 = 503;

/// Must match `is_retryable_status` in the gateway's shared retry layer.
pub const ASKED_AGAIN: [u16; 6] = [408, 429, 500, 502, 503, 504];

/// This host treats a worker's 500 as work that would fail again on the same engine.
pub const OWN_ANSWER: u16 = 500;

/// A send returns this sentinel when it reached no worker.
pub const UNANSWERED: u16 = 0;

/// The client status reported for a send that reached no worker ([`UNANSWERED`]).
pub const NOT_REACHED: u16 = 502;

/// Must match `emptied_by` when the engine sheds under the route's rule.
const RULED_OUT: &str = "admits";

/// A send's result: a worker's status, or no worker reached.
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

fn note(own_answers: &mut Vec<String>, worker: &dyn Worker, reply: Reply) {
    if reply.own() {
        own_answers.push(worker.base_url().to_owned());
    }
}

const RUNTIME: &str = "example";

/// A nonzero wire demand requires an exact match before any stage; zero means no wire demand.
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

/// Gateway defaults except for `policy`.
pub fn settings(policy: PolicySettings) -> RoutingSettings {
    RoutingSettings {
        policy,
        ..RoutingSettings::default()
    }
}

/// Prefill/decode settings with `policy` on both sides and gateway defaults otherwise.
pub fn pair_settings(policy: PolicySettings) -> RoutingSettings {
    RoutingSettings {
        mode: ModeSettings::PrefillDecode {
            prefill_policy: None,
            decode_policy: None,
        },
        ..settings(policy)
    }
}

/// Encode/prefill/decode settings with `policy` for prefill and decode, gateway defaults otherwise.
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

/// The routing mode this example serves, which picks the worker lists a request is placed on.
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

/// One model generation's worker lists, built on first use and shared by requests and upkeep.
#[derive(Debug)]
pub struct Lists {
    members: Arc<[Arc<dyn Worker>]>,
    summaries: [Option<Arc<PoolRoutingSummary>>; 4],
    cut: OnceLock<Cut>,
}

const fn role_slot(kind: WorkerType) -> usize {
    match kind {
        WorkerType::Regular => 0,
        WorkerType::Prefill => 1,
        WorkerType::Decode => 2,
        WorkerType::Encode => 3,
    }
}

#[derive(Debug)]
struct Cut {
    single: PublishedList,
    prefill: PublishedList,
    decode: PublishedList,
    encode: PublishedList,
    classes: PartnerClasses,
    encoder_facts: Box<[EncoderFacts]>,
    prefill_classes: Box<[u32]>,
    ring: Ring,
}

impl Generation for Lists {
    /// Under the registry guard, attach role summaries without blocking; build lists in `Lists::cut`.
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        let summaries = PoolRoutingSummary::by_worker_type(&members, role_slot);
        Self {
            members,
            summaries,
            cut: OnceLock::new(),
        }
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.members
    }
}

impl Lists {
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
            let summary_of = |kind: WorkerType| self.summaries[role_slot(kind)].clone();
            let with_facts = |kind: WorkerType, workers: Arc<[Arc<dyn Worker>]>| {
                let facts = workers.iter().map(facts_of).collect();
                PublishedList::stating_with_summary(workers, facts, summary_of(kind))
            };
            Cut {
                classes: PartnerClasses::number(decodes.len(), partners),
                encoder_facts: ends.encoder_facts(encoders.iter().map(|_| &offer)),
                prefill_classes: classed.collect(),
                ring: Ring::of(self.members.iter().map(|worker| worker.url())),
                single: with_facts(WorkerType::Regular, of(WorkerType::Regular)),
                prefill: with_facts(WorkerType::Prefill, prefills),
                decode: with_facts(WorkerType::Decode, decodes),
                encode: PublishedList::with_summary(encoders, summary_of(WorkerType::Encode)),
            }
        })
    }

    /// One ring covers all worker kinds in this generation.
    pub fn ring(&self) -> &Ring {
        &self.cut().ring
    }

    pub(crate) fn lent(&self) -> LentList<'_> {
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

    pub(crate) fn encode(&self) -> EncodeLists<'_> {
        let cut = self.cut();
        EncodeLists::of(
            self.pair(),
            cut.encode.lent(),
            &cut.encoder_facts,
            &cut.prefill_classes,
        )
    }
}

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

struct Engine(&'static InProcess);

impl Engine {
    fn place<'a>(&self, request: &PlaceRequest<'a>) -> Result<Placement<'a>, Unplaced> {
        self.0.place(request)
    }
}

/// What the host states about an attempt: its number, tried workers, wire and rule; the default is
/// a first attempt.
#[derive(Clone, Copy, Default)]
pub struct Stated<'a> {
    number: u8,
    tried: &'a [WorkerId],
    wire: u32,
    admits: Option<WorkerRule<'a>>,
}

/// A client request to place: its model, headers, encode items and prompt tokens.
#[derive(Clone, Copy)]
pub struct Asked<'a> {
    pub model: &'a str,
    pub headers: Option<&'a HeaderMap>,
    pub items: &'a [Identity<'a>],
    pub tokens: Option<&'a [u32]>,
}

impl PromptEntry for Asked<'_> {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        Some(TokenKey::of(Cow::Borrowed(self.tokens?), 0))
    }
}

/// Keep the placement and load guards through the response, including streaming.
pub struct InFlight {
    pub placement: Placement<'static>,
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
    pub fn sent(&mut self) {
        for &side in self.sides() {
            self.placement.sent(side);
        }
    }

    /// Count a new key before releasing the old key, and a changed decode before releasing the old
    /// worker; keep the old key on `None`.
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

    /// Report the send's client status and transport class.
    pub fn ended(&mut self, side: Side, reply: impl Into<Reply>) {
        let reply = reply.into();
        let outcome = Outcome::reported(reply.status(), reply.class());
        self.placement.ended(side, outcome);
    }

    fn prefill_ended(&mut self, reply: Reply) {
        self.ended(Side::Prefill, reply);
        drop(self.first.take());
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Answer {
    pub sent: Vec<String>,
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
    /// Starts the engine, which lives until process exit; spawn the returned task before serving.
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

    /// Send the decode after a successful prefill.
    #[must_use]
    pub fn in_turn(mut self) -> Self {
        self.in_turn = true;
        self
    }

    /// Registers `worker` and publishes a new model generation; `false` if its address is taken.
    pub fn join(&self, worker: Arc<dyn Worker>) -> bool {
        self.registry.register(worker).is_some()
    }

    /// Removes the worker at `address`, with or without a scheme, and its tree entries; `false` if
    /// none matches.
    pub fn leave(&self, address: &str) -> bool {
        let Some(left) = self.registry.remove_by_url(address) else {
            return false;
        };
        self.trees.remove_tenant(&TenantId::from(left.url()));
        true
    }

    /// Limit each model's tree to `tokens` tokens.
    pub fn trim(&self, tokens: usize) {
        self.trees.evict_token_trees(tokens, |_, _| {});
    }

    /// The token tree of `model`, or `None` until the engine has asked for it.
    pub fn tree(&self, model: &str) -> Option<Arc<TokenTree>> {
        self.trees.token_tree(model)
    }

    pub fn published(&self, model: &str) -> Option<Arc<Lists>> {
        self.registry.model_generation(model)
    }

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

    /// The guards take the placement's routing key before [`Placement::kept`] discards it.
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
            let mut status = 0;
            for encoder in attempt.placement.encoders.workers() {
                let reply = {
                    let _counted = WorkerLoadGuard::with_key(Arc::clone(encoder), None);
                    self.send(encoder.as_ref())
                };
                sent.push(encoder.url().to_owned());
                if status < 400 {
                    status = reply.status();
                }
            }
            if status >= 400 {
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

    /// If the second ask succeeds, report prefill end before decode dispatch; otherwise report the
    /// original decode's dispatch first, as prefill end would release a decode still chosen.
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
        let taken = attempt.placement.decode_chosen() && {
            let lists = self.published(asked.model);
            let mut request = self.request(asked, lists.as_deref(), stated);
            // The first decode still has the guard. Discount one in flight if its ID is listed.
            request.counted_on_decode = true;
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
