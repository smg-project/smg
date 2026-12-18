//! Prompt size selects the `epd` binding. Its canary places the decode and encoder only for
//! its own header value. The other binding's value leaves the selected binding's profiles in use.
//! Sharing these cases limits the standalone test to targets that build a controller.

use super::*;
use crate::{
    config::types::{PolicyConfig, RoutingKeyOverrideConfig},
    routers::common::placement::tests::engine_on,
};

/// Must match the first binding's minimum prompt length in tokens in [`canaried_by_size`].
const LONG: usize = 1024;

const ROLES: [WorkerType; 6] = [
    WorkerType::Encode,
    WorkerType::Encode,
    WorkerType::Prefill,
    WorkerType::Decode,
    WorkerType::Decode,
    WorkerType::Decode,
];

const LONG_OWN: (usize, usize) = (1, 1);

const LONG_CANARY: (usize, usize) = (3, 2);

const REST_OWN: (usize, usize) = (3, 1);

const REST_CANARY: (usize, usize) = (1, 2);

/// `first` keeps the first eligible worker. Round-robin on decode, encode, both or neither
/// gives each binding and its canary a distinct pair of worker counts.
fn canaried_by_size() -> PolicySpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-canary"]},
        "profiles":{
            "decodes-in-turn":{"filter":["healthy"],"pick":"round-robin"},
            "first":{"filter":["healthy"],"pick":"passthrough"},
            "items-in-turn":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
            {"match":{"model":"*","prompt_tokens":{"min":1024}},"plan":"epd",
             "profile":{"encode":"first","prefill":"first","decode":"first"},
             "canary":{"header":{"name":"x-canary","values":["long"]},
                       "profile":{"encode":"items-in-turn","decode":"decodes-in-turn"}}},
            {"match":{"model":"*"},"plan":"epd",
             "profile":{"encode":"first","prefill":"first","decode":"decodes-in-turn"},
             "canary":{"header":{"name":"x-canary","values":["rest"]},
                       "profile":{"encode":"items-in-turn","decode":"first"}}}]}"#;
    serde_json::from_str(text).expect("a policy spec")
}

/// Prompt tokens, `x-canary` value and expected counts of distinct (decodes, encoders).
const ROWS: [(usize, Option<&str>, (usize, usize)); 6] = [
    (LONG, None, LONG_OWN),
    (LONG, Some("long"), LONG_CANARY),
    (LONG, Some("rest"), LONG_OWN),
    (LONG - 1, None, REST_OWN),
    (LONG - 1, Some("rest"), REST_CANARY),
    (LONG - 1, Some("long"), REST_OWN),
];

/// Six placements cover both round-robin cycles. Limit the count because local placement
/// does not yield to the timeout. With `by_controller`, count only placements made by the
/// controller from the prompt size and headers sent by the gateway.
async fn each_row_is_decided_by_its_own_binding(stage: &WorkerSelectionStage, by_controller: bool) {
    const ASKS: (usize, usize) = (6, 24);
    for (tokens, carried, stands) in ROWS {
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
            while asks < ASKS.0 || (asks < ASKS.1 && (decodes.len(), encoders.len()) != stands) {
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
        assert_eq!(took, stands, "{row}: its decodes and its encoders");
    }
}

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
