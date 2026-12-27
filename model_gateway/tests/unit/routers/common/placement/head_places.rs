#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::collections::BTreeSet;

use smg_grand_central::{
    document::PolicySpec,
    engine::{Role, WireModes},
    service::controller::{Controller, Scope, State},
};
use tokio::sync::oneshot;

use super::*;
use crate::{
    app_context::{
        worker_follower_tests::{
            controller_config, controller_shutdown, link, tell_over, until, MODEL,
        },
        AppContext,
    },
    config::RouterConfig,
};

const URLS: [&str; 5] = [
    "http://127.0.0.1:8411",
    "http://127.0.0.1:8412",
    "http://127.0.0.1:8413",
    "http://127.0.0.1:8414",
    "http://127.0.0.1:8415",
];

const WITHIN: Duration = Duration::from_secs(20);

fn placed(
    app: &AppContext,
    asking: &Asking,
    inputs: PlacementInputs<'_>,
    answer: Option<AskedSingle<'_>>,
) -> (String, bool) {
    let (workers, policies) = (&app.worker_registry, &app.policy_registry);
    let snapshot = workers.get_routing_snapshot(MODEL);
    let pool = RoutingPool::HttpRegular;
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let placed = metrics::with_local_recorder(&recorder, || {
        asking.placer().select_single_of(
            workers,
            policies,
            MODEL,
            &snapshot,
            pool,
            None,
            inputs,
            Stated::nothing,
            answer,
        )
    });
    let placed = placed.expect("a worker for the model");
    let counted = recorder.handle().render();
    let by_controller = counted.lines().any(|line| {
        line.starts_with("smg_worker_selection_total{") && line.contains("policy=\"controller\"")
    });
    (placed.worker().url().to_owned(), by_controller)
}

#[tokio::test]
async fn a_prompt_under_prefix_hash_keeps_its_gateways_worker_under_a_controller() {
    let mut document = PolicySpec::preset("prefix_hash").expect("a stock preset");
    let profile = document.profiles.get_mut("prefix_hash");
    let ring = &mut profile.expect("the preset's profile").score[0];
    // No load bound on the ring, so a lease left by a late controller answer moves no pick.
    let unbounded = r#"{"consistent-hash":{"weight":8,"prefix_tokens":256}}"#;
    *ring = serde_json::from_str(unbounded).expect("a scorer");
    // The file's reader takes JSON as it takes YAML.
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    let written = serde_json::to_vec(&document).expect("the spec's text");
    std::fs::write(file.path(), written).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes the file's spec");
    let address = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        for url in URLS {
            let wires = WireModes::default();
            tell_over(&store, &holder, url, Role::Single, MODEL, wires);
        }
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(address.to_string()),
            ..RouterConfig::default()
        };
        let app = AppContext::from_config(config, 60, None, None)
            .await
            .expect("the gateway starts");
        let (workers, policies) = (&app.worker_registry, &app.policy_registry);
        let followed = || {
            let told = workers.get_all();
            told.len() == URLS.len() && told.iter().all(|worker| worker.is_healthy())
        };
        until("the workers the controller told", followed).await;
        until("the session with the controller", || link(&app).stands()).await;
        let engine = policies.engine().expect("the gateway's own engine");
        let pushed = || engine.needs_ring(&[Phase::Single]);
        until("the controller's spec in force", pushed).await;
        let laid = || policies.hash_rings_are_current(workers);
        until("the model's ring", laid).await;
        let Decider::Controller(asking) = OwnPlacer(Some(engine)).decider(policies) else {
            panic!("a gateway under a controller asks it");
        };

        let mut owners = BTreeSet::new();
        let shared: Vec<u32> = (0..300).collect();
        for at in 0..6_u32 {
            let text = format!("{at}: a prompt whose head stands at a place of its own");
            let tokens: Vec<u32> = (0..300).map(|id| at * 1_000 + id).collect();
            let mut keyed = HeaderMap::new();
            let key = format!("session-{at}").parse().expect("a header value");
            keyed.insert("x-smg-routing-key", key);
            let of_text = PlacementInputs {
                text: Some(&text),
                ..Default::default()
            };
            let of_tokens = PlacementInputs {
                tokens: Some(&tokens),
                ..Default::default()
            };
            let of_key = PlacementInputs {
                tokens: Some(&shared),
                headers: Some(&keyed),
                ..Default::default()
            };
            for inputs in [of_text, of_tokens, of_key] {
                let (own, _) = placed(&app, &asking, inputs, None);
                let told = async {
                    loop {
                        let pool = RoutingPool::HttpRegular;
                        let ask =
                            asking.ask(workers, MODEL, pool, None, &inputs, Stated::nothing());
                        let answer = Some(ask.await);
                        let (url, by_controller) = placed(&app, &asking, inputs, answer);
                        if by_controller {
                            break url;
                        }
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                };
                let told = tokio::time::timeout(WITHIN, told)
                    .await
                    .expect("the controller's answer places the prompt");
                assert_eq!(told, own, "prompt {at}");
                owners.insert(own);
            }
        }
        assert!(owners.len() > 2, "the prompts spread: {owners:?}");
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}
