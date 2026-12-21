use std::collections::BTreeMap;

use metrics_exporter_prometheus::PrometheusBuilder;
use smg_grand_central::store::WorkerPatch;
use smg_worker::metrics::series::{self as worker_series, WorkerSeriesRecorder};

use super::*;
use crate::observability::logging::test_support::every_line;

fn window_gauge(rendered: &str, worker_url: &str) -> Option<f64> {
    let target = format!(r#"worker="{worker_url}""#);
    rendered.lines().find_map(|line| {
        if !line.starts_with("smg_pd_admission_window{") || !line.contains(&target) {
            return None;
        }
        line.rsplit(' ').next()?.parse().ok()
    })
}

fn render_worker_series(series: &worker_series::WorkerSeries) -> String {
    let mut rendered = String::new();
    series.render_into(&mut rendered);
    rendered
}

fn decode_facts(url: &str, wire: WireModes, window: Option<u16>) -> WorkerFacts {
    let mut labels = BTreeMap::new();
    if let Some(window) = window {
        labels.insert("max_running_requests".to_owned(), window.to_string());
    }
    WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role: Role::Decode,
        wire_modes: wire,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        labels,
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    }
}

fn prefill_facts(url: &str, wire: WireModes) -> WorkerFacts {
    WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role: Role::Prefill,
        wire_modes: wire,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    }
}

#[test]
fn remote_follower_publishes_decode_windows_warns_once_and_updates_on_change() {
    const D_BOUND: &str = "grpc://127.0.0.1:19101";
    const D_OPEN: &str = "grpc://127.0.0.1:19102";
    const P_ONLY: &str = "grpc://127.0.0.1:19103";
    const D_HTTP: &str = "http://127.0.0.1:19104";

    let logs = every_line();
    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime");

    metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let mut controller = Controller::bind(controller_config())
                .await
                .expect("controller binds");
            controller
                .identity_as_told("gateway")
                .expect("gateway listener");
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("gateway scope");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(async {
                let _ = stopped.await;
            });

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                let bound_id = holder
                    .upsert(
                        &store,
                        decode_facts(D_BOUND, WireModes::GRPC, Some(64)),
                        Registrant::Control,
                    )
                    .expect("bound decode row")
                    .id();
                let open_id = holder
                    .upsert(
                        &store,
                        decode_facts(D_OPEN, WireModes::GRPC, None),
                        Registrant::Control,
                    )
                    .expect("open decode row")
                    .id();
                holder
                    .upsert(
                        &store,
                        prefill_facts(P_ONLY, WireModes::GRPC),
                        Registrant::Control,
                    )
                    .expect("prefill row");
                holder
                    .upsert(
                        &store,
                        decode_facts(D_HTTP, WireModes::HTTP, Some(16)),
                        Registrant::Control,
                    )
                    .expect("http decode row");

                let config = RouterConfig {
                    grand_central: true,
                    grand_central_address: Some(address.to_string()),
                    ..RouterConfig::default()
                };
                let app = AppContext::from_config(config, 60, None, None)
                    .await
                    .expect("follower gateway starts");

                until("first snapshot with four workers", || {
                    app.worker_follower
                        .as_ref()
                        .is_some_and(|follower| follower.has_first_snapshot())
                        && app.worker_registry.get_all().len() == 4
                })
                .await;

                let rendered = render_worker_series(series);
                assert_eq!(
                    window_gauge(&rendered, D_BOUND),
                    Some(64.0),
                    "labelled gRPC decode publishes its window:\n{rendered}"
                );
                assert_eq!(
                    window_gauge(&rendered, D_OPEN),
                    Some(0.0),
                    "unbounded gRPC decode publishes zero:\n{rendered}"
                );
                assert_eq!(
                    window_gauge(&rendered, P_ONLY),
                    None,
                    "prefill worker publishes no decode window:\n{rendered}"
                );
                assert_eq!(
                    window_gauge(&rendered, D_HTTP),
                    Some(0.0),
                    "HTTP decode publishes zero (admission off):\n{rendered}"
                );

                logs.assert(|lines: &[&str]| {
                    let warned: Vec<&&str> = lines
                        .iter()
                        .filter(|line| line.contains("PD admission is off for this decode worker"))
                        .collect();
                    match warned.as_slice() {
                        [line]
                            if line.contains(D_OPEN)
                                && line.contains("max_running_requests")
                                && !line.contains("--disable-load-monitoring") =>
                        {
                            Ok(())
                        }
                        _ => Err(format!(
                            "expected one controller-follower warning for {D_OPEN}, got: {warned:?}"
                        )),
                    }
                });

                let open_rev = holder.read_row(open_id).expect("open row").revision;
                holder.connect_row(&store, open_id, open_rev);
                let open_rev = holder.read_row(open_id).expect("open row").revision;
                holder
                    .patch(
                        &store,
                        open_id,
                        WorkerPatch {
                            labels: Some(BTreeMap::from([("tier".to_owned(), "gold".to_owned())])),
                            ..WorkerPatch::default()
                        },
                        open_rev,
                    )
                    .expect("unrelated label patch");
                until("unrelated label patch reaches follower", || {
                    app.worker_registry
                        .get_by_url(D_OPEN)
                        .and_then(|w| w.metadata().spec.labels.get("tier").cloned())
                        .as_deref()
                        == Some("gold")
                })
                .await;

                let open_rev = holder.read_row(open_id).expect("open row").revision;
                holder
                    .patch(
                        &store,
                        open_id,
                        WorkerPatch {
                            labels: Some(BTreeMap::from([(
                                "max_running_requests".to_owned(),
                                "32".to_owned(),
                            )])),
                            ..WorkerPatch::default()
                        },
                        open_rev,
                    )
                    .expect("add window label");
                until("added window reaches follower", || {
                    app.worker_registry
                        .get_by_url(D_OPEN)
                        .and_then(|w| w.max_running_requests())
                        == Some(32)
                })
                .await;
                assert_eq!(
                    window_gauge(&render_worker_series(series), D_OPEN),
                    Some(32.0)
                );

                let open_rev = holder.read_row(open_id).expect("open row").revision;
                holder
                    .patch(
                        &store,
                        open_id,
                        WorkerPatch {
                            labels: Some(BTreeMap::from([(
                                "max_running_requests".to_owned(),
                                "12".to_owned(),
                            )])),
                            ..WorkerPatch::default()
                        },
                        open_rev,
                    )
                    .expect("resize window label");
                until("resized window reaches follower", || {
                    app.worker_registry
                        .get_by_url(D_OPEN)
                        .and_then(|w| w.max_running_requests())
                        == Some(12)
                })
                .await;
                assert_eq!(
                    window_gauge(&render_worker_series(series), D_OPEN),
                    Some(12.0)
                );

                let bound_rev = holder.read_row(bound_id).expect("bound row").revision;
                holder
                    .patch(
                        &store,
                        bound_id,
                        WorkerPatch {
                            labels: Some(BTreeMap::new()),
                            ..WorkerPatch::default()
                        },
                        bound_rev,
                    )
                    .expect("remove window label");
                until("removed window reaches follower", || {
                    app.worker_registry
                        .get_by_url(D_BOUND)
                        .is_some_and(|w| w.max_running_requests().is_none())
                })
                .await;
                assert_eq!(
                    window_gauge(&render_worker_series(series), D_BOUND),
                    Some(0.0)
                );

                logs.assert(|lines: &[&str]| {
                    let warned: Vec<&&str> = lines
                        .iter()
                        .filter(|line| line.contains("PD admission is off for this decode worker"))
                        .collect();
                    let open_warns = warned.iter().filter(|l| l.contains(D_OPEN)).count();
                    let bound_warns = warned.iter().filter(|l| l.contains(D_BOUND)).count();
                    let http_warns = warned.iter().filter(|l| l.contains(D_HTTP)).count();
                    let prefill_warns = warned.iter().filter(|l| l.contains(P_ONLY)).count();
                    if (open_warns, bound_warns, http_warns, prefill_warns) == (1, 1, 0, 0) {
                        Ok(())
                    } else {
                        Err(format!(
                            "expected (1, 1, 0, 0) warnings, got ({open_warns}, {bound_warns}, {http_warns}, {prefill_warns}): {warned:?}"
                        ))
                    }
                });

                app.worker_follower
                    .as_ref()
                    .expect("follower present")
                    .stop()
                    .await;
                stop.send(()).expect("controller still serves");
            };

            let (served, ()) = tokio::join!(served, gateway);
            served.expect("controller stops cleanly");
        });
    });
}

#[test]
fn remote_follower_clears_decode_window_on_removal_and_same_url_role_change() {
    const D_REMOVE: &str = "grpc://127.0.0.1:19111";
    const D_FLIP: &str = "grpc://127.0.0.1:19112";

    let logs = every_line();
    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime");

    metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let mut controller = Controller::bind(controller_config())
                .await
                .expect("controller binds");
            controller
                .identity_as_told("gateway")
                .expect("gateway listener");
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("gateway scope");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(async {
                let _ = stopped.await;
            });

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                let remove_id = holder
                    .upsert(
                        &store,
                        decode_facts(D_REMOVE, WireModes::GRPC, Some(48)),
                        Registrant::Control,
                    )
                    .expect("removable decode row")
                    .id();
                holder
                    .upsert(
                        &store,
                        decode_facts(D_FLIP, WireModes::GRPC, Some(24)),
                        Registrant::Control,
                    )
                    .expect("flippable decode row");

                let config = RouterConfig {
                    grand_central: true,
                    grand_central_address: Some(address.to_string()),
                    ..RouterConfig::default()
                };
                let app = AppContext::from_config(config, 60, None, None)
                    .await
                    .expect("follower gateway starts");

                until("first snapshot with two decoders", || {
                    app.worker_follower
                        .as_ref()
                        .is_some_and(|follower| follower.has_first_snapshot())
                        && app.worker_registry.get_all().len() == 2
                })
                .await;

                let rendered = render_worker_series(series);
                assert_eq!(window_gauge(&rendered, D_REMOVE), Some(48.0));
                assert_eq!(window_gauge(&rendered, D_FLIP), Some(24.0));

                let rev = holder.read_row(remove_id).expect("remove row").revision;
                holder
                    .remove(&store, remove_id, rev)
                    .expect("controller removes decode");
                until("removed decode leaves follower registry", || {
                    app.worker_registry.get_by_url(D_REMOVE).is_none()
                })
                .await;
                assert_eq!(
                    window_gauge(&render_worker_series(series), D_REMOVE),
                    None,
                    "removed decode drops smg_pd_admission_window"
                );

                holder
                    .upsert(
                        &store,
                        decode_facts(D_REMOVE, WireModes::GRPC, None),
                        Registrant::Control,
                    )
                    .expect("re-register unbounded decode");
                until("re-registered decode enters follower registry", || {
                    app.worker_registry.get_by_url(D_REMOVE).is_some()
                })
                .await;
                assert_eq!(
                    window_gauge(&render_worker_series(series), D_REMOVE),
                    Some(0.0)
                );

                let mut flipped = prefill_facts(D_FLIP, WireModes::GRPC);
                flipped.incarnation = 2;
                holder
                    .upsert(&store, flipped, Registrant::Control)
                    .expect("replace decode with prefill at same URL");
                until("role flip reaches follower registry", || {
                    app.worker_registry
                        .get_by_url(D_FLIP)
                        .is_some_and(|w| *w.worker_type() == WorkerType::Prefill)
                })
                .await;
                assert_eq!(
                    window_gauge(&render_worker_series(series), D_FLIP),
                    None,
                    "same-URL role change away from Decode drops smg_pd_admission_window"
                );

                logs.assert(|lines: &[&str]| {
                    let warns = lines
                        .iter()
                        .filter(|line| {
                            line.contains("PD admission is off for this decode worker")
                                && line.contains(D_REMOVE)
                        })
                        .count();
                    if warns == 1 {
                        Ok(())
                    } else {
                        Err(format!(
                            "expected one warning for re-registered unbounded {D_REMOVE}, got {warns}"
                        ))
                    }
                });

                app.worker_follower
                    .as_ref()
                    .expect("follower present")
                    .stop()
                    .await;
                stop.send(()).expect("controller still serves");
            };

            let (served, ()) = tokio::join!(served, gateway);
            served.expect("controller stops cleanly");
        });
    });
}

#[test]
fn remote_follower_with_pd_admission_disabled_publishes_zero_and_never_warns() {
    const D_BOUND: &str = "grpc://127.0.0.1:19121";
    const D_OPEN: &str = "grpc://127.0.0.1:19122";

    let logs = every_line();
    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime");

    metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let mut controller = Controller::bind(controller_config())
                .await
                .expect("controller binds");
            controller
                .identity_as_told("gateway")
                .expect("gateway listener");
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("gateway scope");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(async {
                let _ = stopped.await;
            });

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                holder
                    .upsert(
                        &store,
                        decode_facts(D_BOUND, WireModes::GRPC, Some(64)),
                        Registrant::Control,
                    )
                    .expect("bound decode row");
                holder
                    .upsert(
                        &store,
                        decode_facts(D_OPEN, WireModes::GRPC, None),
                        Registrant::Control,
                    )
                    .expect("open decode row");

                let config = RouterConfig {
                    grand_central: true,
                    grand_central_address: Some(address.to_string()),
                    disable_pd_admission: true,
                    ..RouterConfig::default()
                };
                let registry = Arc::new(WorkerRegistry::new());
                let policies = Arc::new(PolicyRegistry::of_config(&config));
                AppContextBuilder::start_engine_for_bench(&config, &policies, &registry, None)
                    .expect("engine starts");
                let builder = AppContextBuilder::new()
                    .worker_registry(Arc::clone(&registry))
                    .policy_registry(policies)
                    .with_worker_follower(&config, None, None)
                    .expect("follower starts");
                let follower = builder.worker_follower.expect("follower present");

                until("first snapshot with two decoders", || {
                    follower.has_first_snapshot() && registry.get_all().len() == 2
                })
                .await;

                let rendered = render_worker_series(series);
                assert_eq!(window_gauge(&rendered, D_BOUND), Some(0.0));
                assert_eq!(window_gauge(&rendered, D_OPEN), Some(0.0));
                assert!(!logs.contain("PD admission is off for this decode worker"));

                follower.stop().await;
                stop.send(()).expect("controller still serves");
            };

            let (served, ()) = tokio::join!(served, gateway);
            served.expect("controller stops cleanly");
        });
    });
}

#[test]
fn remote_follower_warns_again_for_new_controller_incarnation_at_same_url() {
    const D_REINC: &str = "grpc://127.0.0.1:19131";

    let logs = every_line();
    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime");

    metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let mut controller = Controller::bind(controller_config())
                .await
                .expect("controller binds");
            controller
                .identity_as_told("gateway")
                .expect("gateway listener");
            let address = controller
                .addresses()
                .of(Scope::Gateway)
                .expect("gateway scope");
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let (stop, stopped) = oneshot::channel::<()>();
            let served = controller.serve(async {
                let _ = stopped.await;
            });

            let gateway = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                holder
                    .upsert(
                        &store,
                        decode_facts(D_REINC, WireModes::GRPC, None),
                        Registrant::Control,
                    )
                    .expect("incarnation 1 row");

                let config = RouterConfig {
                    grand_central: true,
                    grand_central_address: Some(address.to_string()),
                    ..RouterConfig::default()
                };
                let app = AppContext::from_config(config, 60, None, None)
                    .await
                    .expect("follower gateway starts");

                until("incarnation 1 reaches follower", || {
                    app.worker_follower
                        .as_ref()
                        .is_some_and(|follower| follower.has_first_snapshot())
                        && app.worker_registry.get_by_url(D_REINC).is_some()
                })
                .await;
                let first = app
                    .worker_registry
                    .get_by_url(D_REINC)
                    .expect("incarnation 1 standing");
                assert_eq!(
                    window_gauge(&render_worker_series(series), D_REINC),
                    Some(0.0)
                );

                let mut second_facts = decode_facts(D_REINC, WireModes::GRPC, None);
                second_facts.incarnation = 2;
                let second_id = holder
                    .upsert(&store, second_facts, Registrant::Control)
                    .expect("incarnation 2 replacement")
                    .id();
                until("incarnation 2 replaces incarnation 1 at same URL", || {
                    app.worker_registry
                        .get_by_url(D_REINC)
                        .is_some_and(|current| !Arc::ptr_eq(&current, &first))
                })
                .await;
                assert_eq!(
                    window_gauge(&render_worker_series(series), D_REINC),
                    Some(0.0)
                );

                let second_rev = holder.read_row(second_id).expect("incarnation 2").revision;
                holder
                    .patch(
                        &store,
                        second_id,
                        WorkerPatch {
                            labels: Some(BTreeMap::from([(
                                "tier".to_owned(),
                                "silver".to_owned(),
                            )])),
                            ..WorkerPatch::default()
                        },
                        second_rev,
                    )
                    .expect("in-place relabel on incarnation 2");
                until("in-place relabel reaches follower", || {
                    app.worker_registry
                        .get_by_url(D_REINC)
                        .and_then(|w| w.metadata().spec.labels.get("tier").cloned())
                        .as_deref()
                        == Some("silver")
                })
                .await;

                logs.assert(|lines: &[&str]| {
                    let warns = lines
                        .iter()
                        .filter(|line| {
                            line.contains("PD admission is off for this decode worker")
                                && line.contains(D_REINC)
                        })
                        .count();
                    if warns == 2 {
                        Ok(())
                    } else {
                        Err(format!(
                            "expected 2 warnings (one per controller incarnation, none for relabel), got {warns}"
                        ))
                    }
                });

                app.worker_follower
                    .as_ref()
                    .expect("follower present")
                    .stop()
                    .await;
                stop.send(()).expect("controller still serves");
            };

            let (served, ()) = tokio::join!(served, gateway);
            served.expect("controller stops cleanly");
        });
    });
}
