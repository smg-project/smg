//! What a placement function states of its request to Grand Central.
//!
//! The placement functions take one [`PlacementInputs`] from their route:
//! what a classic policy reads of a request. Where the engine decides, they
//! ask it with a [`PlaceRequest`] instead. This file fills that request from
//! the same inputs, each under the name the engine reads it by, and from
//! what the route states for the engine alone ([`Stated`]), which a classic
//! placement is handed nothing of.
//!
//! A request pinned to a wire stays on it by its demand: a retry pinned to
//! its retained plan's wire, and a first attempt its route pins. One
//! function gives each runtime and transport this gateway dials a number
//! ([`wire_number`]). The gateway states that number of every worker of a
//! list it lends ([`stated_facts`]) and as the demand of a pinned request
//! ([`place_request`]), and the engine compares the two.

use std::sync::Arc;

use smg_grand_central::engine::{
    worker_id, FixedFacts, HashSeeds, HeaderRead, PlaceRequest, PromptEntry, TextKey, TokenKey,
    WorkerId, WorkerLists, WorkerRule,
};
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, Worker};

use super::placement::{was_tried, PlacementInputs, Stated, WireConstraint};
use crate::{middleware::request_id, policies::CacheNamespace};

/// The workers at the engines a request's failed attempts were sent to,
/// each by the id the engine knows it by ([`tried_ids`]): every rank of a
/// tried engine is among them. A first attempt leaves it empty and
/// allocates nothing.
pub(crate) type TriedIds = Vec<WorkerId>;

/// Writes into `ids` the workers of `workers` at the engines `tried` names
/// ([`PlacementInputs::tried`]), each by the id the engine knows it by: the
/// fingerprint of the worker's address.
///
/// A route names a tried engine by its base URL, which the ranks of a
/// DP-aware worker share: such an engine names every worker at it, as
/// classic placement steps aside from all of them. An engine that left the
/// list names nobody. A first attempt reads no worker.
pub(crate) fn tried_ids(workers: &[Arc<dyn Worker>], tried: &[String], ids: &mut TriedIds) {
    ids.clear();
    if tried.is_empty() {
        return;
    }
    ids.extend(
        workers
            .iter()
            .filter(|worker| was_tried(worker.as_ref(), tried))
            .map(|worker| worker_id(worker.as_ref())),
    );
}

/// A request's entry in the trees the gateway lends the engine: the key
/// the classic policy matches and writes its own trees by, under the
/// request's cache partition. A request with token ids names its entry in
/// the token tree, at the tree's page ([`CacheNamespace::keyed_tokens`]).
/// One that holds its prompt as text alone names its entry in the string
/// tree ([`CacheNamespace::keyed_text`]): token ids win, as in the classic
/// policy's selection. A request that holds neither names none.
impl PromptEntry for PlacementInputs<'_> {
    fn token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        let (tokens, marker) =
            CacheNamespace::keyed_tokens(self.cache_namespace, self.tokens?, page);
        Some(TokenKey::of(tokens, marker))
    }

    fn text_key(&self) -> Option<TextKey<'_>> {
        if self.tokens.is_some() {
            return None;
        }
        let (text, marker) = CacheNamespace::keyed_text(self.cache_namespace, self.text?);
        Some(TextKey::of(text, marker))
    }
}

/// The number Grand Central knows a runtime and transport by: one for
/// each pair this gateway dials, and never zero, which states none. Two
/// workers have one number exactly where a retained plan's wire holds them
/// alike ([`WireConstraint::admits`]): the engine compares the numbers and
/// reads no more of them.
#[must_use]
pub(crate) const fn wire_number(runtime: RuntimeType, connection: ConnectionMode) -> u32 {
    // Every runtime and transport by its name and no rest: one added later
    // does not build until it has a number of its own.
    let runtime = match runtime {
        RuntimeType::Unspecified => 0,
        RuntimeType::Sglang => 1,
        RuntimeType::Vllm => 2,
        RuntimeType::Trtllm => 3,
        RuntimeType::Mlx => 4,
        RuntimeType::TokenSpeed => 5,
        RuntimeType::Generic => 6,
        RuntimeType::External => 7,
    };
    let connection = match connection {
        ConnectionMode::Http => 1,
        ConnectionMode::Grpc => 2,
        ConnectionMode::Zmq => 3,
    };
    // The transport stands in the low byte: one added later takes the next
    // number, and no two pairs share one.
    (runtime << 8) | connection
}

/// What this gateway states of each worker of `workers` beside its object,
/// one a worker in the list's order: the number of the runtime and
/// transport it is dialed on ([`wire_number`]), and nothing else. A list is
/// lent with them, made once a list at its first lending: the engine reads
/// them where it makes its value of the list, under each document.
#[must_use]
pub(crate) fn stated_facts(workers: &[Arc<dyn Worker>]) -> Box<[FixedFacts]> {
    let stated = |worker: &Arc<dyn Worker>| {
        let mut facts = FixedFacts::default();
        facts.demands.runtime = wire_number(
            worker.metadata().spec.runtime_type,
            *worker.connection_mode(),
        );
        facts
    };
    workers.iter().map(stated).collect()
}

/// The request `inputs` and `stated` state for `model_id` over `lists`, as
/// the engine reads it. `tried` are the workers at the engines the
/// request's failed attempts were sent to ([`tried_ids`]), and `wire` the
/// wire the request is pinned to, where it is pinned to one.
///
/// - The prompt's text and token ids, and the two seeds of its cache
///   partition. The engine hashes the prompt under them, where a classic
///   policy keys its trees under the partition's marker.
/// - The prompt's entry in the tree or the placement map the gateway lends
///   the engine for it ([`PromptEntry`]): the inputs themselves, which name
///   the classic policy's key, by the prompt's token ids or by its text.
///   The engine asks for it where a decision reads that tree or that map,
///   and of no other request.
/// - The headers, and the body's `rid` as the request states it
///   ([`PlacementInputs::rid`]). The engine derives the request's routing
///   value from the sources its document names, and takes the id's retry
///   and turn suffixes off by its document's own rule. The key classic
///   placement derives of the id ([`PlacementInputs::rid_key`]) is not
///   handed: it lost its suffixes once, and stands only under the sticky
///   override. The one exception is the HTTP pair route: its attempt holds
///   the derived key alone, and states it as the id.
/// - The name of the header that holds the gateway's own id of the request
///   ([`request_id::OWN_REQUEST_ID`]): the id the response's `x-request-id`
///   header shows. The gateway restates it on the request under a policy
///   spec that keeps a sample ([`request_id::restate`]), and under no other.
///   The engine reads the id there, off the same headers, where the
///   request states no id of its own: it finds a kept decision by the
///   id, and reads it for nothing else. This function reads the header
///   for no request. No route hands the id on by a word of its own, and a
///   request whose route hands no headers holds none.
/// - The route's own rule for a worker (the candidate filter). The engine
///   asks it of the worker it picked, where classic placement narrows the
///   list by it.
/// - The retry number, as the count of engines the request tried: the
///   inputs hold no other. It is the retry number where each attempt took
///   an engine of its own, and less where an engine was tried twice. A
///   pair's failed attempt can name two engines, so a pair's caller states
///   the number over this request's.
/// - The most tokens the answer may hold, as the route states the body's
///   limit for the engine alone ([`Stated::max_output_tokens`]). Zero
///   states none: a body with no limit, a route that parsed no body.
/// - The wire the request is pinned to, as the one hard demand it states:
///   the number of the wire's runtime and transport ([`wire_number`]). The
///   engine holds the request to the workers that state the same number
///   ([`stated_facts`]), a pair's request a side at a time, and decides
///   among them. A request pinned to no wire states no demand.
///
/// Neither the inputs nor what a route states hold a tenant, a priority, a
/// media count or a budget, so the request states none.
#[must_use]
pub(crate) fn place_request<'a>(
    model_id: &'a str,
    lists: WorkerLists<'a>,
    inputs: &'a PlacementInputs<'a>,
    tried: &'a [WorkerId],
    wire: Option<WireConstraint>,
    stated: Stated,
) -> PlaceRequest<'a> {
    let headers: &'a dyn HeaderRead = match inputs.headers {
        Some(headers) => headers,
        None => &(),
    };
    let mut request = PlaceRequest::of(model_id, lists);
    request.prompt.tokens = inputs.tokens;
    request.prompt.text = inputs.text;
    request.prompt.seeds = seeds(inputs.cache_namespace);
    request.prompt.entry = Some(inputs);
    request.headers = headers;
    request.request_id = inputs.rid;
    request.attempt = u8::try_from(inputs.tried.len()).unwrap_or(u8::MAX);
    request.tried = tried;
    request.admits = inputs
        .candidate_filter
        .map(|rule| -> WorkerRule<'a> { rule });
    request.max_output_tokens = stated.max_output_tokens;
    request.explain_id_header = Some(request_id::OWN_REQUEST_ID.as_str());
    request.demands.runtime = wire.map_or(0, |wire| wire_number(wire.runtime, wire.connection));
    request
}

/// The two seeds of a request's cache partition, and the plain ones for a
/// request with none: the seed its workers hash the partition's blocks
/// under, and the partition's whole identity.
fn seeds(namespace: Option<CacheNamespace>) -> HashSeeds {
    namespace.map_or(HashSeeds::PLAIN, |namespace| {
        let mut seeds = HashSeeds::PLAIN;
        seeds.event = namespace.event_seed();
        seeds.partition = namespace.partition_seed();
        seeds
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/place_request/tests.rs"]
mod tests;
