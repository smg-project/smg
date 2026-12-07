//! An `epd` binding's canary beside a match on the request, over the gRPC
//! stage of the encode mode. One spec stands at a gateway that decides by
//! itself and at a gateway under a controller. Its two `epd` bindings are
//! told apart by the prompt's size, and each names a canary by a header
//! value of its own. An encode request is asked the canary of the binding it
//! takes: that canary's profiles place its decode and its item's encoder,
//! and the other binding's canary takes nothing of it.

use super::*;
use crate::{
    config::types::{PolicyConfig, RoutingKeyOverrideConfig},
    routers::common::placement::tests::engine_on,
};

/// The least count of token ids of a prompt the first binding of
/// [`canaried_by_size`] takes.
const LONG: usize = 1024;

/// The workers of a case by their roles, at six ports in a row: two
/// encoders, a prefill and three decodes.
const ROLES: [WorkerType; 6] = [
    WorkerType::Encode,
    WorkerType::Encode,
    WorkerType::Prefill,
    WorkerType::Decode,
    WorkerType::Decode,
    WorkerType::Decode,
];

/// How many of a case's workers decode, and how many encode.
const TAKING_TURNS: (usize, usize) = (3, 2);

/// A spec whose two `epd` bindings are told apart by the prompt's size, and
/// each names a canary by the header [`CANARY_HEADER`]. `first` keeps the
/// first worker that stands, and the two other profiles take theirs in
/// turn: the decodes one, and the encoders the other.
///
/// A prompt of [`LONG`] token ids or more takes the first binding. Its own
/// profiles keep the first decode and the first encoder, and its canary,
/// which takes the requests that carry the header under `long`, takes both
/// in turn. Every other request takes the second binding, which is laid out
/// the other way round: its own profiles take turns, and its canary, which
/// takes the requests that carry the header under `rest`, keeps the first.
/// So what a few requests of one kind take says which profile placed them.
fn canaried_by_size() -> PolicySpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-canary"]},
        "profiles":{
            "decodes-in-turn":{"filter":["healthy"],"pick":"round-robin"},
            "first":{"filter":["healthy"],"pick":"passthrough"},
            "items-in-turn":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
            {"match":{"model":"*","prompt_tokens":{"min":1024}},"plan":"epd",
             "profiles":{"encode":"first","prefill":"first","decode":"first"},
             "canary":{"header":{"name":"x-canary","values":["long"]},
                       "profiles":{"encode":"items-in-turn","decode":"decodes-in-turn"}}},
            {"match":{"model":"*"},"plan":"epd",
             "profiles":{"encode":"items-in-turn","prefill":"first",
                         "decode":"decodes-in-turn"},
             "canary":{"header":{"name":"x-canary","values":["rest"]},
                       "profiles":{"encode":"first","decode":"first"}}}]}"#;
    serde_json::from_str(text).expect("a policy spec")
}

/// The requests a case asks, each by its prompt's size and the value it
/// carries under [`CANARY_HEADER`], with whether its decodes and its
/// encoders come in turn under [`canaried_by_size`].
///
/// A long prompt keeps one of each, as its binding's own profiles do, also
/// where it carries the other binding's value: that canary is not asked of
/// it. Under its own binding's value the canary takes it, and both come in
/// turn. A shorter prompt is the other way round on each of the three rows.
const ROWS: [(usize, Option<&str>, bool); 6] = [
    (LONG, None, false),
    (LONG, Some("long"), true),
    (LONG, Some("rest"), false),
    (LONG - 1, None, true),
    (LONG - 1, Some("rest"), false),
    (LONG - 1, Some("long"), true),
];

/// Holds each row of [`ROWS`] at `stage`, a stage of the encode mode under
/// [`canaried_by_size`]. Each request carries one image, and the stage's ask
/// states its prompt's size and its headers.
///
/// A row is asked six times at the least, and a row whose workers come in
/// turn until each decode and each encoder has taken one. The decodes and
/// the encoders those selections took are then counted: one of each where
/// the deciding profiles keep the first, and all of them where they take
/// turns. A wait that runs out says the row and what it took.
///
/// `by_controller` says who decides. Under a controller every counted
/// request is one its controller's own answer placed
/// ([`the_controller_places_by`]). At a gateway alone the gateway's own
/// engine places each.
async fn each_row_is_decided_by_its_own_binding(stage: &WorkerSelectionStage, by_controller: bool) {
    const ASKS: usize = 6;
    for (tokens, carried, in_turn) in ROWS {
        let prompt = vec![7_u32; tokens];
        let headers = carried.map(|value| carrying(CANARY_HEADER, value));
        let inputs = PlacementInputs {
            tokens: Some(&prompt),
            headers: headers.as_ref(),
            ..PlacementInputs::default()
        };
        let (items, demand) = ([vec![7]], one_image(None));
        let (mut decodes, mut encoders) = (BTreeSet::new(), BTreeSet::new());
        let asked = async {
            let mut asks = 0;
            while asks < ASKS || (in_turn && (decodes.len(), encoders.len()) != TAKING_TURNS) {
                let (selected, placed) = if by_controller {
                    let theirs = the_controller_places_by(stage, inputs, &items, demand);
                    (theirs.await.0, (1, 0))
                } else {
                    let own = select_held_of(stage, inputs, &items, demand).await;
                    let own = own.expect("the gateway's own engine places the request");
                    (own.0, (0, 1))
                };
                assert_eq!(selected.placed, placed, "one ask, and its decider's");
                decodes.insert(selected.pair.1);
                encoders.insert(selected.encoder);
                asks += 1;
            }
        };
        let asked = tokio::time::timeout(WITHIN, asked).await;
        let row = format!("{tokens} token ids, {carried:?}");
        let took = (decodes.len(), encoders.len());
        assert!(asked.is_ok(), "{row}: timed out behind {took:?}");
        let stands = if in_turn { TAKING_TURNS } else { (1, 1) };
        assert_eq!(took, stands, "{row}: its decodes and its encoders");
    }
}

/// At a gateway that decides by itself, an encode request is asked the
/// canary of the binding it takes. The gateway's own check takes the spec
/// of [`canaried_by_size`]: an `epd` binding names a canary beside a match
/// on the request there. The gateway's own engine then places each row of
/// [`ROWS`] by the profiles of the request's own binding, or of that
/// binding's canary where the request carries its value
/// ([`each_row_is_decided_by_its_own_binding`]).
#[tokio::test]
async fn an_encode_request_at_a_gateway_is_asked_the_canary_of_the_binding_it_takes() {
    let document = canaried_by_size();
    let config = encode_config(None);
    let stages = config.stage_table(None);
    let spec = config.hosted_policy(&document, &stages);
    let spec = spec.expect("the gateway's own check takes an epd canary beside a match");
    let policies = PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    );
    engine_on(&policies, spec);
    let workers = (9250..).zip(ROLES);
    let workers: Vec<_> = workers
        .map(|(port, role)| (port, role, "ECCPUConnector"))
        .collect();
    let registry = ec_registry(MODEL, &workers);
    let stage = WorkerSelectionStage::new(
        registry,
        Arc::new(policies),
        WorkerSelectionMode::EncodePrefillDecode,
        None,
    );

    each_row_is_decided_by_its_own_binding(&stage, false).await;
}

/// Under a controller, an encode request is asked the canary of the binding
/// it takes. The controller serves the spec of [`canaried_by_size`] and is
/// told the six workers, and the gateway takes that spec as its controller
/// pushes it. The gateway's ask states each request's prompt size and its
/// headers, and the controller's own answer places each counted request of
/// [`ROWS`] by the profiles of the request's own binding, or of that
/// binding's canary where the request carries its value
/// ([`each_row_is_decided_by_its_own_binding`]).
#[tokio::test]
async fn an_encode_request_under_a_controller_is_asked_the_canary_of_the_binding_it_takes() {
    let document = canaried_by_size();
    let pushed = document.digest().expect("the spec's digest");
    let served = served_under(document).await;
    for (port, role) in (9260..).zip(ROLES) {
        served.tell(fit(port, role).as_ref());
    }
    let (app, stage) = encode_gateway(Some(served.address)).await;
    joined(&app, ROLES.len()).await;
    let engine = app.policy_registry.engine();
    let engine = engine.expect("the gateway's own engine");
    let held = || engine.spec().digest() == Some(pushed);
    until("the controller's spec in force", held).await;

    each_row_is_decided_by_its_own_binding(&stage, true).await;
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}
