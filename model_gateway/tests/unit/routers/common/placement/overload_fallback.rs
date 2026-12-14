use super::*;

#[test]
fn a_spec_counts_an_overload_fallback_once_at_selection() {
    for preset in ["round_robin", "power_of_two"] {
        let (registry, workers) = fleet(1);
        let worker = &workers[0];
        let document = PolicySpec::preset(preset).expect("a stock preset");
        let policies = supplied_with(&document, false);
        let spec = AppliedSpec::validate(&document).expect("a valid preset");
        engine_on(&policies, spec);
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let select = || pick(&registry, &policies, PlacementInputs::default());
        let wedged = Some(StallReason::Wedged);
        for (overloaded, stall) in [(true, None), (true, wedged), (false, None)] {
            registry.set_worker_overloaded(worker, overloaded);
            worker.set_stall(stall);
            let selected = metrics::with_local_recorder(&recorder, select);
            assert_eq!(selected.url(), worker.url(), "{preset}");
            assert_eq!(overload_fallbacks(&handle.render()), 1, "{preset}");
        }
        assert_eq!(selections_by_policy(&handle.render()).get(preset), Some(&3));
    }
}

#[test]
fn a_decode_after_prefill_counts_only_the_first_accepted_overload_fallback() {
    for (initial, accept) in [(false, true), (true, true), (false, false)] {
        let registry = one_pair();
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let heard = hearing_pairs_on(&policies, true);
        let decode = registry.get_by_url("grpc://d:1").expect("registered");
        registry.set_worker_overloaded(&decode, initial);
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let count = || overload_fallbacks(&recorder.handle().render());
        let pair = pair_from(&registry, &policies).expect("the pair");
        assert!(pair.decode.owed_behind_prefill());
        assert_eq!(count(), u64::from(initial));
        drop(pair.prefill.guard(None));
        let ahead = pair.decode.ahead(None);
        registry.set_worker_overloaded(&decode, true);
        let rule = |_: &dyn Worker| accept;
        let (moved, guard) = asked_again(&registry, &policies, Some(&rule), &pair, ahead);
        assert!(moved.is_none());
        assert!(guard.counts(&decode));
        let words = heard.lock().expect("events").clone();
        let let_go = words.iter().any(|word| word.starts_with("released"));
        assert_eq!(let_go, !accept, "a declined decode is let go: {words:?}");
        assert_eq!(count(), u64::from(initial || accept));
    }
}

/// A realtime session's set-up writes no selection row, but its fallback to
/// an overloaded worker is counted, as classic counts it.
#[test]
fn a_realtime_set_up_counts_its_overload_fallback() {
    let (registry, workers) = fleet(1);
    registry.set_worker_overloaded(&workers[0], true);
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let policies = supplied_with(&document, false);
    engine_on(&policies, AppliedSpec::validate(&document).expect("valid"));
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let own = OwnPlacer(policies.engine());
    let pool = RoutingPool::HttpRegular;
    let inputs = PlacementInputs::default();
    let setup = own.select_single_uncounted(
        &registry,
        &policies,
        MODEL,
        pool,
        inputs,
        Stated::nothing,
        None,
    );
    let setup = setup.expect("an engine").expect("a worker");
    assert_eq!(setup.url(), workers[0].url());
    let rendered = recorder.handle().render();
    assert_eq!(overload_fallbacks(&rendered), 1);
    assert_eq!(selections_by_policy(&rendered).get("round_robin"), None);
}

/// A pair the prefill admission refuses is picked again from the queue: the
/// fallback is counted once, when the admission takes the prefill.
#[test]
fn a_pair_the_prefill_admission_refuses_counts_no_overload_fallback() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    // A profile that does not filter by capacity picks the full prefill.
    let prefill = document
        .profiles
        .get_mut("prefill")
        .expect("the prefill profile");
    prefill
        .filter
        .retain(|stage| stage.name() != "has-capacity");
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    engine_on(&policies, AppliedSpec::validate(&document).expect("valid"));
    let decode = registry.get_by_url("grpc://d:1").expect("registered");
    registry.set_worker_overloaded(&decode, true);
    let prefill = registry.get_by_url("grpc://p:1").expect("registered");
    prefill.increment_load();
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let admission = PrefillAdmission::new(1, 0, Duration::ZERO);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("a runtime");
    let admit = || {
        let pairs = pairs_of(&registry, &policies);
        let asked = admission.admit(None, |limit: &PrefillSelectionContext<'_>| {
            let inputs = PlacementInputs::default();
            let picked = select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                Some(limit),
                inputs,
                Stated::nothing,
                None,
            );
            match picked {
                Ok(pair) => limit.select(Arc::clone(pair.prefill.worker()), ()),
                Err(_) => PrefillAdmissionAttempt::Unavailable,
            }
        });
        runtime.block_on(asked).is_ok()
    };
    assert!(!admit());
    assert_eq!(overload_fallbacks(&recorder.handle().render()), 0);
    prefill.decrement_load();
    assert!(admit());
    assert_eq!(overload_fallbacks(&recorder.handle().render()), 1);
}
