use std::collections::BTreeMap;

use metrics_exporter_prometheus::PrometheusBuilder;
use smg_worker::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};

use super::*;

const AUTO_WAIT: Duration = Duration::from_secs(30);

fn serving_facts(url: &str, role: Role, model: &str, window: Option<u16>) -> WorkerFacts {
    let mut labels = BTreeMap::new();
    if let Some(window) = window {
        labels.insert("max_running_requests".to_owned(), window.to_string());
    }
    WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role,
        wire_modes: WireModes::GRPC,
        models: vec![model.to_owned()],
        dp_size: 1,
        labels,
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    }
}

fn non_holding_spec(generation: u64) -> String {
    format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
    )
}

async fn wait_for(what: &str, mut cond: impl FnMut() -> bool) {
    let deadline = Instant::now() + AUTO_WAIT;
    while !cond() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn assert_hold_room(policies: &PolicyRegistry, expected: usize) {
    let mut held = Vec::with_capacity(expected);
    for idx in 0..expected {
        let place = policies
            .wait_place()
            .unwrap_or_else(|_| panic!("expected hold slot {idx}/{expected}"))
            .expect("controller gateway bounds held requests");
        held.push(place);
    }
    assert!(
        policies.wait_place().is_err(),
        "expected hold_room to reject at {expected}"
    );
    drop(held);
}

#[test]
fn controller_auto_bound_tracks_windows_multi_model_reloads_and_hold_room() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime");

    metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let file = tempfile::NamedTempFile::new().expect("spec file");
            std::fs::write(file.path(), non_holding_spec(1)).expect("write initial spec");

            let mut controller = Controller::bind(controller_config())
                .await
                .expect("controller binds");
            controller
                .identity_as_told("gateway")
                .expect("gateway listener");
            controller
                .spec_file(file.path())
                .await
                .expect("controller takes spec file");
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("gateway scope");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(controller_shutdown(stopped));

            let fallback = default_max_concurrent_requests();
            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));

                let reg_id = holder
                    .upsert(
                        &store,
                        serving_facts("grpc://127.0.0.1:19201", Role::Single, MODEL, Some(100)),
                        Registrant::Control,
                    )
                    .expect("register regular")
                    .id();
                let reg_rev = holder.read_row(reg_id).expect("row").revision;
                holder.connect_row(&store, reg_id, reg_rev);

                // Unlabelled decode worker gets its running window purely via a load report on
                // the controller, proving load-reported windows reach following gateways.
                let dec_id = holder
                    .upsert(
                        &store,
                        serving_facts("grpc://127.0.0.1:19202", Role::Decode, MODEL, None),
                        Registrant::Control,
                    )
                    .expect("register decode")
                    .id();
                let dec_rev = holder.read_row(dec_id).expect("row").revision;
                holder.connect_row(&store, dec_id, dec_rev);
                let dec_obj = holder
                    .registry()
                    .get_by_url("grpc://127.0.0.1:19202")
                    .expect("decode object");
                dec_obj
                    .reported_window()
                    .expect("reported window")
                    .record_for_term(
                        &WorkerLoadResponse {
                            dp_rank_count: 1,
                            loads: vec![SchedulerLoadSnapshot {
                                max_running_requests: 60,
                                ..Default::default()
                            }],
                            ..Default::default()
                        },
                        store.term(),
                    );

                // Prefill window must not count toward serving auto-bound.
                let pref_id = holder
                    .upsert(
                        &store,
                        serving_facts("grpc://127.0.0.1:19203", Role::Prefill, MODEL, Some(500)),
                        Registrant::Control,
                    )
                    .expect("register prefill")
                    .id();
                let pref_rev = holder.read_row(pref_id).expect("row").revision;
                holder.connect_row(&store, pref_id, pref_rev);

                let config = RouterConfig {
                    grand_central: true,
                    grand_central_address: Some(address.to_string()),
                    max_concurrent_requests: -1,
                    ..RouterConfig::default()
                };
                let app = AppContext::from_config(config, 60, None, None)
                    .await
                    .expect("gateway starts");
                let limiter = app.rate_limiter.as_ref().expect("rate limiter enabled");

                // 90% of (100 + 60) = 144, hold_room = 143.
                wait_for("initial controller auto-bound 144", || {
                    limiter.available_tokens() == 144.0
                })
                .await;
                assert!(
                    handle
                        .render()
                        .lines()
                        .any(|l| l == "smg_admission_inflight_limit 144"),
                    "metric missing 144:\n{}",
                    handle.render()
                );
                assert_hold_room(&app.policy_registry, 143);

                // Updating the decode worker's load-reported window to 100 moves bound to 180.
                dec_obj
                    .reported_window()
                    .expect("reported window")
                    .record_for_term(
                        &WorkerLoadResponse {
                            dp_rank_count: 1,
                            loads: vec![SchedulerLoadSnapshot {
                                max_running_requests: 100,
                                ..Default::default()
                            }],
                            ..Default::default()
                        },
                        store.term(),
                    );
                wait_for("load-record move to 180", || {
                    limiter.available_tokens() == 180.0
                })
                .await;
                assert_hold_room(&app.policy_registry, 179);

                // Second model triggers fallback and widens hold_room past 179.
                let other_id = holder
                    .upsert(
                        &store,
                        serving_facts("grpc://127.0.0.1:19204", Role::Single, "model-b", Some(100)),
                        Registrant::Control,
                    )
                    .expect("register second model")
                    .id();
                let other_rev = holder.read_row(other_id).expect("row").revision;
                holder.connect_row(&store, other_id, other_rev);
                wait_for("multi-model fallback", || {
                    limiter.available_tokens() == fallback as f64
                })
                .await;
                let widened: Vec<_> = (0..180)
                    .map(|i| {
                        app.policy_registry
                            .wait_place()
                            .unwrap_or_else(|_| panic!("expected widened hold slot {i}/180"))
                            .expect("controller gateway bounds held requests")
                    })
                    .collect();
                drop(widened);

                // Removing second model restores 180 and hold_room 179.
                let other_rev = holder.read_row(other_id).expect("row").revision;
                holder
                    .remove(&store, other_id, other_rev)
                    .expect("remove second model");
                wait_for("single-model restore to 180", || {
                    limiter.available_tokens() == 180.0
                })
                .await;
                assert_hold_room(&app.policy_registry, 179);

                // Controller reloads to a holding spec that the gateway refuses (header tenant
                // without trust_tenant_header): controller still sends serving_window = 0 so the
                // gateway reverts to fallback even though SpecPush was rejected.
                let rejected = spec_counted(&app).2;
                let mut refused_holding = bound_by_a_header_key(holding_spec(60_000, false));
                refused_holding.generation = 2;
                std::fs::write(
                    file.path(),
                    serde_json::to_vec(&refused_holding).expect("holding spec json"),
                )
                .expect("write holding spec");
                wait_for("controller holding spec fallback and rejection", || {
                    spec_counted(&app).2 > rejected && limiter.available_tokens() == fallback as f64
                })
                .await;
                assert!(
                    !limiter.is_bypassed(),
                    "rejected holding spec must not bypass outer limiter"
                );

                // Controller reloads back to a non-holding spec -> auto-bound returns to 180.
                std::fs::write(file.path(), non_holding_spec(3)).expect("write non-holding spec");
                wait_for("non-holding reload restore to 180", || {
                    limiter.available_tokens() == 180.0
                })
                .await;
                assert_hold_room(&app.policy_registry, 179);

                // Controller reloads to a labeled binding with a shadow (accepted by controller,
                // rejected by follower at bindings[0].shadow): controller masks serving_window to 0
                // so the follower reverts to fallback instead of enforcing a fleet-wide bound.
                let rejected = spec_counted(&app).2;
                let refused_labeled = r#"{"apiVersion":"smg.policy/v1","generation":4,
                    "view":{"labels":["tier=live","tier=shadow"]},
                    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                    "bindings":[{"match":{"model":"*"},"profile":"p","labels":["tier=live"],
                        "shadow":{"labels":["tier=shadow"],"percent":10}}]}"#;
                std::fs::write(file.path(), refused_labeled).expect("write labeled shadow spec");
                wait_for(
                    "controller rejected labeled shadow spec fallback and rejection",
                    || {
                        spec_counted(&app).2 > rejected
                            && limiter.available_tokens() == fallback as f64
                    },
                )
                .await;
                assert!(
                    !limiter.is_bypassed(),
                    "rejected labeled shadow spec must not bypass outer limiter"
                );

                std::fs::write(file.path(), non_holding_spec(5)).expect("write plain spec");
                wait_for("unlabeled reload restore to 180", || {
                    limiter.available_tokens() == 180.0
                })
                .await;
                assert_hold_room(&app.policy_registry, 179);

                drop(app);
                let _ = stop.send(());
            };
            let (served, ()) = tokio::join!(served, gateway);
            served.expect("controller shuts down cleanly");
        });
    });
}
