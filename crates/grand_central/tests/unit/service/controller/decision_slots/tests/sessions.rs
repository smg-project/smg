//! A decider may still be working after it answers. Use `settled` when the hand leaves a
//! release for that decider to apply.

use super::*;

/// For pins, `Untold` skips the issue notification but keeps the release. `Told` is the default.
#[tokio::test]
async fn the_service_tells_no_stage_the_issue_of_a_request_its_rule_keeps() {
    use crate::{
        document::{Assignment, RulePlaced},
        service::controller::lifecycle::tests::{a_dispatched, a_released},
    };
    for kept in [RulePlaced::Untold, RulePlaced::Told] {
        let told = Arc::new(Mutex::new(Calls::new()));
        let hears = Arc::clone(&told);
        let mut catalog = StageRegistry::builtin();
        catalog
            .picker("told", move || Box::new(Told(Arc::clone(&hears))))
            .expect("a free name");
        // With this picker, `Delegate` lets the profile place a new key.
        let mut document = PolicySpec::preset("manual").expect("a preset of this build");
        document.generation = 1;
        let profile = document.profiles.get_mut("manual");
        profile.expect("the preset's profile").pick = "told".into();
        let rule = document.rule_mut(0);
        let rule = rule.expect("the preset's rule");
        (rule.assignment, rule.rule_placed) = (Assignment::Delegate, kept);
        let digest = document.digest().expect("the document digests");
        let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[])
            .expect("the catalog holds the stage");
        let mut bed = bed(Some(spec), true, (1, 8), []);
        let at = bed.script.taken;
        let untold = |bed: &Bed, answer: &proto::DecideAnswer| {
            let id = LeaseId(lease_of(answer).id);
            let filed = MemoryStore::get(&bed.store, GATEWAY, id);
            filed.expect("the lease is on file").untold
        };
        let first = bed.ask(keyed(1, 1_001)).await;
        assert!(!untold(&bed, &first), "{kept:?}: a new key");
        let hand = Hand::new(GATEWAY);
        lifecycle::dispatched(&bed.store, &hand, &a_dispatched(lease_of(&first).id), at)
            .expect("the frame reads");
        let pinned = bed.ask(keyed(1, 1_002)).await;
        assert_eq!(picked(&pinned), picked(&first), "{kept:?}: its pin");
        assert_eq!(untold(&bed, &pinned), kept == RulePlaced::Untold);
        let (first, pinned) = (lease_of(&first).id, lease_of(&pinned).id);
        lifecycle::released(&bed.store, &hand, &a_released(pinned)).expect("the frame reads");
        let mut heard = vec![(first, None)];
        if kept == RulePlaced::Told {
            heard.push((pinned, None));
        }
        heard.push((pinned, Some(ReleaseReason::ClientGone)));
        settled(|| told.lock().len() >= heard.len()).await;
        assert_eq!(*told.lock(), heard, "{kept:?}");
    }
}

/// The gateway's sticky map keeps a new key's pin even if the selected request never went out.
#[tokio::test]
async fn a_gateways_release_takes_a_claim_back_for_a_late_decision_and_a_failed_commit_alone() {
    use proto::released::Reason as Stated;

    use crate::engine::sticky_sessions::SessionVerdict;
    let mut bed = bed(Some(preset("manual", 1)), true, (1, 8), []);
    let hand = Hand::new(GATEWAY);
    let rows = [
        (1, Stated::LateDecision, false),
        (2, Stated::CommitFailed, false),
        (3, Stated::Abandoned, true),
        (4, Stated::ClientGone, true),
        (5, Stated::Expired, true),
        (6, Stated::WorkerRemoved, true),
        (7, Stated::Preempted, true),
    ];
    for (key, reason, stays) in rows {
        let answer = bed.ask(keyed(key, 1_000 + key)).await;
        let worker = picked(&answer);
        let id = LeaseId(lease_of(&answer).id);
        let filed = MemoryStore::get(&bed.store, GATEWAY, id);
        let lease = filed.expect("the lease is on file").lease;
        assert_eq!(lease.session_verdict, SessionVerdict::Claimed(worker));
        let word = proto::Released {
            what: Some(proto::released::What::LeaseId(id.0)),
            reason: reason.into(),
            side: proto::Side::Unspecified.into(),
        };
        lifecycle::released(&bed.store, &hand, &word).expect("the frame reads");
        settled(|| MemoryStore::get(&bed.store, GATEWAY, id).is_none()).await;
        let left = if stays { worker } else { WorkerId(0) };
        let pins = pins_of(&bed.store, lease.session);
        assert_eq!(pins, Some([left, WorkerId(0)]), "{reason:?}");
    }
}

/// As in `tests/classic/sticky_override/sends.rs`, a pinned lease costs one mean prompt here.
#[tokio::test]
async fn a_served_pinned_request_is_none_of_the_requests_its_policy_sent() {
    use crate::{
        document::{
            Assignment, LoadMetricSetting, PolicySettings, RoutingKeyOverrideSettings,
            RoutingSettings,
        },
        engine::sticky_sessions::SessionVerdict,
        service::controller::lifecycle::tests::{a_completed, a_dispatched, a_released},
        store::{LeaseRecord, PickRecord},
    };
    let policies = [
        PolicySettings::LeastLoad {
            kv_pressure_weight: 0.15,
            mean_prefill_tokens: 1024,
            default_throughput: 2000.0,
        },
        PolicySettings::PowerOfTwo {
            load_metric: LoadMetricSetting::ExpectedWait,
        },
    ];
    for policy in policies {
        let name = policy.name();
        // The sticky override keeps its own placements from the profile.
        let settings = RoutingSettings {
            policy,
            routing_key_override: RoutingKeyOverrideSettings {
                enabled: true,
                headers: vec!["x-smg-routing-key".into()],
                eviction_interval_secs: 60,
                max_idle_secs: 14_400,
                assignment_mode: Assignment::Delegate,
            },
            ..RoutingSettings::default()
        };
        let mut document = settings.policy_document().expect("the settings' document");
        document.generation = 1;
        let mut bed = bed(Some(applied(&document)), true, (1, 8), []);
        let at = bed.script.taken;
        let (near, far, aside) = (bed.workers[0], bed.workers[1], bed.workers[2]);
        stand(
            &bed.reads.objects,
            &bed.store,
            aside,
            WorkerStatus::NotReady,
        );
        // These leases count as requests on file without a policy send.
        for (id, target) in [(1, near), (2, far)] {
            let held = LeaseRecord {
                lease: Lease {
                    id: LeaseId(1 << 63 | id),
                    ..Lease::default()
                },
                gateway: GATEWAY,
                request: id,
                target,
                picked: PickRecord::default(),
                decode: None,
                untold: false,
                term: 1,
                issued_at: at,
                dispatch_deadline: at + DISPATCH_TTL,
                state: LeaseState::ISSUED,
            };
            assert_eq!(MemoryStore::issue(&bed.store, held), Ok(()));
        }
        // `sampled` controls whether the report reflects sends issued at `at`.
        let reports = |waiting: i32, sampled: Instant| {
            let loads = [("w0", 0), ("w1", waiting)].map(|(worker, waiting)| {
                let mut report = one_rank_load(waiting, 0.1, 1_000.0);
                report.sampled_at = Some(sampled);
                (format!("http://{worker}:8000"), report)
            });
            LoadSnapshot::from_loads_for_test(loads.into_iter().collect())
        };
        let sized = |mut frame: proto::DecideRequest, tokens: u32| {
            let facts = frame.facts.as_mut().expect("the case's frame has facts");
            facts.prompt_tokens = tokens;
            frame
        };
        let filed = |bed: &Bed, answer: &proto::DecideAnswer| {
            let id = LeaseId(lease_of(answer).id);
            let filed = MemoryStore::get(&bed.store, GATEWAY, id);
            let filed = filed.expect("the lease is on file");
            (filed.lease.session_verdict, filed.untold)
        };
        let hand = Hand::new(GATEWAY);
        let sent = |bed: &Bed, answer: &proto::DecideAnswer| {
            let frame = a_dispatched(lease_of(answer).id);
            lifecycle::dispatched(&bed.store, &hand, &frame, at).expect("the frame reads");
        };
        let given_up = |bed: &Bed, answer: &proto::DecideAnswer| {
            let frame = a_released(lease_of(answer).id);
            lifecycle::released(&bed.store, &hand, &frame).expect("the frame reads");
        };
        bed.loads
            .send_replace(reports(5_000, at - Duration::from_millis(1)));
        let first = bed.ask(sized(keyed(1, 1_001), 1_000)).await;
        assert_eq!(picked(&first), near, "{name}: a new key");
        assert_eq!(filed(&bed, &first), (SessionVerdict::Claimed(near), false));
        sent(&bed, &first);
        let pinned = bed.ask(sized(keyed(1, 1_002), 10_000)).await;
        assert_eq!(picked(&pinned), near, "{name}: its pin");
        assert_eq!(filed(&bed, &pinned), (SessionVerdict::Pinned, true));
        sent(&bed, &pinned);
        // With a 1,024-token mean, near costs 1,000 + 2 × 1,024 = 3,048 against far's 6,024.
        // Charging the pin as a policy send would put near at 12,024.
        let plain = bed.ask(sized(frame(3, 1_003), 1_000)).await;
        assert_eq!(
            picked(&plain),
            near,
            "{name}: the pinned request is no send of the policy's"
        );
        given_up(&bed, &plain);
        // Sampling at `at` clears the prior issue credits: far's 2,524 beat near's 3,072
        // until the pinned request ends and near drops to 2,048.
        bed.loads.send_replace(reports(1_500, at));
        let plain = bed.ask(sized(frame(4, 1_004), 1_000)).await;
        assert_eq!(
            picked(&plain),
            far,
            "{name}: the pinned request weighs as one on file"
        );
        given_up(&bed, &plain);
        let ended = a_completed(lease_of(&pinned).id, near);
        lifecycle::tests::completed(&bed.store, &hand, &ended).expect("the frame reads");
        let plain = bed.ask(sized(frame(5, 1_005), 1_000)).await;
        assert_eq!(
            picked(&plain),
            near,
            "{name}: an ended pinned request weighs nothing"
        );
    }
}

/// The presence sweep maintains the session table without a separate task or another request.
#[tokio::test]
async fn the_sweeps_task_takes_a_session_key_out_once_its_idle_time_ended() {
    let mut document = PolicySpec::preset("manual").expect("a preset of this build");
    document.generation = 1;
    let rule = document.rule_mut(0);
    let rule = rule.expect("the preset's rule");
    (rule.ttl_s, rule.sweep_s) = (1, 1);
    let mut bed = bed(Some(applied(&document)), true, (1, 8), []);
    let keys = |bed: &Bed| {
        bed.store
            .deciding(|world| world.spec().engine().sessions().len())
    };
    bed.ask(keyed(1, 1_001)).await;
    assert_eq!(keys(&bed), 1, "the key its decision read");

    let grace = Duration::from_millis(60);
    let fence = bed.elector.fence();
    let gateways = Arc::new(Gateways::new(grace, 1_024, fence, Arc::clone(&bed.store)));
    let (stop, stopped) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(async move { gateways.run(stopped).await });
    // The decision is dated at the bed's take.
    let read = bed.script.taken;
    while keys(&bed) > 0 {
        assert!(read.elapsed() < PATIENCE, "the task took no key out");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    assert!(
        read.elapsed() >= Duration::from_secs(1),
        "the key left inside its idle time"
    );
    stop.send_replace(true);
    timeout(PATIENCE, task.join_next())
        .await
        .expect("the task ends at its stop")
        .expect("one task")
        .expect("it ended by itself");
}

#[tokio::test]
async fn the_session_table_lists_a_worker_the_store_removed_until_it_returns() {
    let mut document = PolicySpec::preset("manual").expect("a preset of this build");
    document.generation = 1;
    let mut bed = bed(Some(applied(&document)), true, (1, 8), []);
    let absent = |bed: &Bed| {
        bed.store
            .deciding(|world| world.spec().engine().sessions().absent())
    };
    let pinned = picked(&bed.ask(keyed(1, 1_001)).await);
    assert_eq!(absent(&bed), 0, "every worker stands");
    let row = bed.reads.objects.read_row(pinned).expect("the row");
    let objects = &bed.reads.objects;
    let removed = objects.remove(&bed.store, pinned, row.revision);
    assert!(removed.is_some(), "the store took the worker out");
    assert_eq!(absent(&bed), 1, "the worker its key is pinned on left");
    assert_eq!(rewritten(&bed, row.facts), pinned, "its id again");
    assert_eq!(absent(&bed), 0, "back under its id");
}

fn keyed_in_the_clear(key: &str, seed: u64) -> proto::DecideRequest {
    let mut frame = frame(u8::try_from(seed % 251).expect("under 251"), seed);
    frame
        .facts
        .as_mut()
        .expect("the case's frame has facts")
        .session_key = Some(proto::Identity {
        form: Some(proto::identity::Form::Plain(key.to_owned())),
    });
    frame
}

/// `AppliedSpec::share_sessions` shares one session table for the life of the store's engine.
#[tokio::test]
async fn a_keyed_session_keeps_its_worker_across_an_apply() {
    use crate::{
        engine::sticky_sessions::SessionVerdict,
        service::controller::lifecycle::{self, tests::a_dispatched},
    };
    const KEYS: u64 = 24;
    let mut bed = bed(Some(preset("manual", 1)), true, (1, 8), []);
    let at = bed.script.taken;
    let verdict = |bed: &Bed, answer: &proto::DecideAnswer| {
        MemoryStore::get(&bed.store, GATEWAY, LeaseId(lease_of(answer).id))
            .expect("the lease is on file")
            .lease
            .session_verdict
    };
    let session = |bed: &Bed, answer: &proto::DecideAnswer| {
        MemoryStore::get(&bed.store, GATEWAY, LeaseId(lease_of(answer).id))
            .expect("the lease is on file")
            .lease
            .session
    };
    let pins = |bed: &Bed, session: view::Session| {
        bed.store
            .deciding(|world| world.spec().engine().sessions().pins(session))
    };
    // The gateway's Dispatched frame commits the initial claim as a pin.
    let mut first = Vec::new();
    for key in 1..=KEYS {
        let answer = bed.ask(keyed(key, 1_000 + key)).await;
        let worker = picked(&answer);
        assert_eq!(verdict(&bed, &answer), SessionVerdict::Claimed(worker));
        let hand = Hand::new(GATEWAY);
        lifecycle::dispatched(&bed.store, &hand, &a_dispatched(lease_of(&answer).id), at)
            .expect("the frame reads");
        first.push((key, worker, session(&bed, &answer)));
    }
    // A single worker for all keys could mask lost pins.
    let stood = bed
        .workers
        .iter()
        .filter(|member| first.iter().any(|&(_, worker, _)| worker == **member))
        .count();
    assert!(stood > 1, "the keys stand on {stood} worker");
    for &(key, worker, _) in &first {
        let answer = bed.ask(keyed(key, 2_000 + key)).await;
        assert_eq!(picked(&answer), worker);
        assert_eq!(verdict(&bed, &answer), SessionVerdict::Pinned);
    }
    let held = pins(&bed, first[0].2);
    assert!(held.is_some());
    bed.store
        .apply(preset("manual", 2))
        .expect("a later generation");
    assert_eq!(pins(&bed, first[0].2), held);
    for &(key, worker, session) in &first {
        let answer = bed.ask(keyed(key, 3_000 + key)).await;
        assert_eq!(
            picked(&answer),
            worker,
            "key {key} left its worker at the apply"
        );
        assert_eq!(verdict(&bed, &answer), SessionVerdict::Pinned);
        assert_eq!(pins(&bed, session), Some([worker, WorkerId(0)]));
    }
}

#[tokio::test]
async fn the_service_hands_a_key_on_at_its_rules_cap() {
    handed_on_at_the_cap(|seed| keyed(1, seed)).await;
}

#[tokio::test]
async fn the_service_hands_a_key_in_the_clear_on_at_its_rules_cap() {
    handed_on_at_the_cap(|seed| keyed_in_the_clear("talk-1", seed)).await;
}

/// Reuse one key in `frame`. `keyed` sends a hash. Gateways send nonempty text keys in the clear.
/// Both forms count by session number on the booked worker. At that key's cap on the worker,
/// `MinLoad` picks a worker with the fewest running requests. On `Respill` the pin moves before
/// `Dispatched`, at decision time, so the next request follows it as in the gateway.
async fn handed_on_at_the_cap(frame: impl Fn(u64) -> proto::DecideRequest) {
    use crate::{
        engine::sticky_sessions::SessionVerdict,
        service::controller::lifecycle::{self, tests::a_dispatched},
    };
    let mut document = PolicySpec::preset("manual").expect("a preset of this build");
    let rule = document.rule_mut(0);
    let rule = rule.expect("the preset's rule");
    rule.inflight_cap = 2;
    rule.assignment = crate::document::Assignment::MinLoad;
    let mut bed = bed(Some(applied(&document)), true, (1, 8), []);
    let at = bed.script.taken;
    let verdict = |bed: &Bed, answer: &proto::DecideAnswer| {
        MemoryStore::get(&bed.store, GATEWAY, LeaseId(lease_of(answer).id))
            .expect("the lease is on file")
            .lease
            .session_verdict
    };
    let first = bed.ask(frame(1_001)).await;
    let owner = picked(&first);
    assert_eq!(verdict(&bed, &first), SessionVerdict::Claimed(owner));
    let hand = Hand::new(GATEWAY);
    lifecycle::dispatched(&bed.store, &hand, &a_dispatched(lease_of(&first).id), at)
        .expect("the frame reads");
    let second = bed.ask(frame(1_002)).await;
    assert_eq!(picked(&second), owner);
    assert_eq!(verdict(&bed, &second), SessionVerdict::Pinned);
    let third = bed.ask(frame(1_003)).await;
    let moved = picked(&third);
    assert_ne!(moved, owner);
    assert_eq!(verdict(&bed, &third), SessionVerdict::Respill);
    let fourth = bed.ask(frame(1_004)).await;
    assert_eq!(picked(&fourth), moved);
    assert_eq!(verdict(&bed, &fourth), SessionVerdict::Pinned);
    let ended = LeaseId(lease_of(&third).id);
    let gone = ReleaseReason::ClientGone;
    assert!(MemoryStore::released(
        &bed.store, GATEWAY, ended, None, gone
    ));
    let fifth = bed.ask(frame(1_005)).await;
    assert_eq!(picked(&fifth), moved);
    assert_eq!(verdict(&bed, &fifth), SessionVerdict::Pinned);
}

/// Each key counts once per worker carrying a request for it.
fn keys_counted(bed: &Bed) -> usize {
    let objects = bed.reads.objects.registry().get_all();
    let keys = objects.iter().map(|object| object.routing_key_load());
    keys.sum()
}

/// As in the gateway, keyed singles count on the worker they book. `manual` defaults to no cap.
#[tokio::test]
async fn the_service_counts_a_keyed_request_under_any_rule_and_under_none() {
    let capped = {
        let mut document = PolicySpec::preset("manual").expect("a preset of this build");
        let rule = document.rule_mut(0);
        rule.expect("the preset's rule").inflight_cap = 2;
        applied(&document)
    };
    let ruleless = PolicySpec::preset("random").expect("a preset of this build");
    assert!(ruleless
        .bindings
        .iter()
        .all(|binding| binding.sessions.is_none()));
    let documents = [
        ("a rule with no cap", preset("manual", 1)),
        ("a rule with a cap", capped),
        ("no rule", applied(&ruleless)),
    ];
    for (under, document) in documents {
        let mut bed = bed(Some(document), true, (1, 8), []);
        bed.ask(frame(1, 1_000)).await;
        assert_eq!(keys_counted(&bed), 0, "{under}: a request with no key");
        bed.ask(keyed(1, 1_001)).await;
        assert_eq!(keys_counted(&bed), 1, "{under}: a keyed request");
    }
}

/// As in the gateway's classic sticky policy, new keys go to workers with the fewest active keys.
#[tokio::test]
async fn the_service_places_a_new_key_by_the_keys_its_leases_count_under_no_cap() {
    let mut document = PolicySpec::preset("manual").expect("a preset of this build");
    let rule = document.rule_mut(0);
    rule.expect("the preset's rule").assignment = crate::document::Assignment::MinGroup;
    let mut bed = bed(Some(applied(&document)), true, (1, 8), []);
    let (busy, others) = (bed.workers[0], [bed.workers[1], bed.workers[2]]);
    for other in others {
        set_status(&bed, other, WorkerStatus::NotReady);
    }
    for key in 1..=3 {
        let answer = bed.ask(keyed(key, 1_000 + key)).await;
        assert_eq!(picked(&answer), busy);
    }
    for other in others {
        set_status(&bed, other, WorkerStatus::Ready);
    }
    // Release each lease before the next pick so both alternatives stay at zero keys.
    for key in 4..=27 {
        let answer = bed.ask(keyed(key, 1_000 + key)).await;
        assert_ne!(picked(&answer), busy, "key {key}");
        let ended = LeaseId(lease_of(&answer).id);
        let gone = ReleaseReason::ClientGone;
        let store: &MemoryStore = bed.store.as_ref();
        assert!(store.released(GATEWAY, ended, None, gone));
    }
    assert_eq!(keys_counted(&bed), 3);
}

#[tokio::test]
async fn a_key_under_a_rule_with_no_cap_is_counted_until_its_lease_is_released() {
    let mut bed = bed(Some(preset("manual", 1)), true, (1, 8), []);
    let answer = bed.ask(keyed(1, 1_001)).await;
    assert_eq!(keys_counted(&bed), 1);
    let ended = LeaseId(lease_of(&answer).id);
    let store: &MemoryStore = bed.store.as_ref();
    assert!(store.released(GATEWAY, ended, None, ReleaseReason::ClientGone));
    assert_eq!(keys_counted(&bed), 0);
}

/// Here the next decision past the dispatch deadline abandons the undispatched lease.
#[tokio::test]
async fn a_key_under_a_rule_with_no_cap_is_counted_until_its_dispatch_deadline() {
    let mut bed = bed(Some(preset("manual", 1)), true, (1, 8), []);
    bed.ask(keyed(1, 1_001)).await;
    assert_eq!(keys_counted(&bed), 1);
    let late = DISPATCH_TTL + Duration::from_secs(1);
    bed.script.steps.lock().push_back(Step::At(late));
    assert_eq!(bed.submit_at(frame(2, 1_002), GATEWAY, late), None);
    bed.answer().await;
    let store: &MemoryStore = bed.store.as_ref();
    assert_eq!(store.live(GATEWAY), 1, "the late request's lease alone");
    assert_eq!(keys_counted(&bed), 0);
}

/// Keep only the owner ready through the third dispatch to pin the key there under the new cap.
#[tokio::test]
async fn a_cap_a_new_document_sets_counts_the_requests_that_stood_before_it() {
    use crate::{
        engine::sticky_sessions::SessionVerdict,
        service::controller::lifecycle::{self, tests::a_dispatched},
    };
    let ruled = |cap: Option<u16>, generation: u64| {
        let mut document = PolicySpec::preset("manual").expect("a preset of this build");
        document.generation = generation;
        let rule = document.rule_mut(0);
        let rule = rule.expect("the preset's rule");
        rule.assignment = crate::document::Assignment::MinLoad;
        if let Some(cap) = cap {
            rule.inflight_cap = cap;
        }
        applied(&document)
    };
    let mut bed = bed(Some(ruled(None, 1)), true, (1, 8), []);
    let at = bed.script.taken;
    let (owner, others) = (bed.workers[0], [bed.workers[1], bed.workers[2]]);
    let dispatched = |bed: &Bed, answer: &proto::DecideAnswer| {
        let (hand, frame) = (Hand::new(GATEWAY), a_dispatched(lease_of(answer).id));
        lifecycle::dispatched(&bed.store, &hand, &frame, at).expect("the frame reads");
    };
    for other in others {
        set_status(&bed, other, WorkerStatus::NotReady);
    }
    for seed in [1_001, 1_002] {
        let answer = bed.ask(keyed(1, seed)).await;
        assert_eq!(picked(&answer), owner);
        dispatched(&bed, &answer);
    }
    bed.store
        .apply(ruled(Some(2), 2))
        .expect("a later generation");
    let third = bed.ask(keyed(1, 1_003)).await;
    assert_eq!(picked(&third), owner);
    dispatched(&bed, &third);
    for other in others {
        set_status(&bed, other, WorkerStatus::Ready);
    }
    let fourth = bed.ask(keyed(1, 1_004)).await;
    assert_ne!(picked(&fourth), owner);
    let filed = MemoryStore::get(&bed.store, GATEWAY, LeaseId(lease_of(&fourth).id));
    let verdict = filed.expect("the lease is on file").lease.session_verdict;
    assert_eq!(verdict, SessionVerdict::Respill);
}
