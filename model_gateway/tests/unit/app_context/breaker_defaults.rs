//! A stock gateway and a stock controller agree on circuit-breaker defaults.

use super::*;

async fn mismatches(client: &Client, admin: SocketAddr) -> (u64, Option<u64>) {
    let metrics = client
        .get(format!("http://{admin}/metrics"))
        .send()
        .await
        .expect("controller /metrics answers")
        .text()
        .await
        .expect("controller /metrics body");
    let gauge = metrics
        .lines()
        .find_map(|line| {
            line.strip_prefix("smg_grand_central_settings_mismatches ")
                .and_then(|value| value.parse::<u64>().ok())
        })
        .expect("smg_grand_central_settings_mismatches gauge");
    let readiness: serde_json::Value = client
        .get(format!("http://{admin}/readiness"))
        .send()
        .await
        .expect("controller /readiness answers")
        .json()
        .await
        .expect("controller /readiness json");
    let reported = readiness
        .get("settings_mismatches")
        .and_then(serde_json::Value::as_u64);
    (gauge, reported)
}

/// Stock gateway defaults match a stock controller, while a breaker override mismatches.
#[tokio::test]
async fn a_stock_gateway_matches_a_stock_controller_and_a_breaker_override_mismatches() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), PUSHED[0]).expect("the spec is written");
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
    let addresses = controller.addresses();
    let address = addresses
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let admin = addresses.admin;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let check = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, _) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let client = crate::server::http_client_builder()
            .no_proxy()
            .build()
            .expect("loopback http client");

        let stock_settings = RouterConfig {
            port: 0,
            ..RouterConfig::default()
        };
        let stock = gateway_of(stock_settings, address, &url).await;
        assert_eq!(
            mismatches(&client, admin).await,
            (0, None),
            "stock gateway must match stock controller breaker defaults"
        );

        let mut overridden = RouterConfig {
            port: 0,
            ..RouterConfig::default()
        };
        overridden.circuit_breaker.failure_threshold += 1;
        let custom = gateway_of(overridden, address, &url).await;
        assert_eq!(
            mismatches(&client, admin).await,
            (1, Some(1)),
            "gateway with overridden breaker must report a settings mismatch"
        );

        custom
            .worker_follower
            .as_ref()
            .expect("custom follower")
            .stop()
            .await;
        stock
            .worker_follower
            .as_ref()
            .expect("stock follower")
            .stop()
            .await;
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, check);
    served.expect("the controller stops clean");
}
