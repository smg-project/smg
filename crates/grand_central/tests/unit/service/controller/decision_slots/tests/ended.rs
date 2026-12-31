use super::*;
use crate::service::controller::lifecycle;

fn least_load_with_limit() -> AppliedSpec {
    let mut doc = PolicySpec::preset("least_load").expect("least_load preset");
    doc.generation = 1;
    holding_with(
        doc,
        serde_json::json!({
            "single": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }]
        }),
        StageRegistry::builtin(),
    )
}

fn load_at(running: i32, sampled_at: Instant) -> smg_worker::worker::WorkerLoadResponse {
    let mut report = one_rank_load(running, 0.1, 10.0);
    report.sampled_at = Some(sampled_at);
    report.loads[0].sampled_at = Some(sampled_at);
    report
}

fn lease_id(answer: &proto::DecideAnswer) -> u64 {
    match &answer.answer {
        Some(Answer::Decision(decision)) => decision.leases[0].id,
        other => panic!("expected decision, got {other:?}"),
    }
}

#[tokio::test]
async fn controller_routes_next_request_to_freed_worker_under_stale_running_report() {
    let mut bed = bed(Some(least_load_with_limit()), true, (1, 8), []);
    let (w0, w1, w2) = (bed.workers[0], bed.workers[1], bed.workers[2]);
    let hand = Hand::new(GATEWAY);
    let t0 = bed.script.taken;

    // Issue and dispatch one request to each of the 3 workers.
    let mut leases = Vec::new();
    for (req, seed) in [(1u8, 101u64), (2, 102), (3, 103)] {
        let answer = bed.ask(frame(req, seed)).await;
        let id = lease_id(&answer);
        let target = picked(&answer);
        leases.push((id, target));
        lifecycle::dispatched(
            &bed.store,
            &hand,
            &proto::Dispatched {
                lease_id: id,
                target_index: 0,
                side: proto::Side::Single.into(),
                since_decision_micros: 100,
            },
            t0 + Duration::from_millis(2),
        )
        .expect("dispatch");
    }

    // Wait for dispatches to settle, then publish stale reports showing running=1 on all 3 workers.
    let (freed_lease, freed_worker) = leases[0];
    settled(|| {
        bed.store.deciding(|world| {
            let (count, _) = world
                .spec()
                .engine()
                .counting_ended()
                .next()
                .expect("count");
            count.credits().held(freed_worker) >= 1
        })
    })
    .await;

    let sample_at = t0 + Duration::from_millis(5);
    let told_at = t0 + Duration::from_millis(6);
    let reports: Vec<_> = [w0, w1, w2]
        .into_iter()
        .map(|id| {
            let url = bed
                .reads
                .objects
                .object_of(id)
                .expect("worker")
                .url()
                .to_owned();
            (url, load_at(1, sample_at))
        })
        .collect();
    let snap = LoadSnapshot::from_loads_for_test(reports);
    bed.loads.send_replace(Arc::clone(&snap));
    bed.store.deciding(|world| {
        frame_loads::tell(world, &bed.reads.objects, &snap, told_at);
    });

    // Complete only the first worker's request; all 3 reports still say running=1.
    let mut own_failed = lifecycle::OwnFailed::default();
    lifecycle::completed(
        &bed.store,
        &hand,
        &bed.reads.objects,
        &mut own_failed,
        &proto::Completed {
            lease_id: freed_lease,
            side: proto::Side::Single.into(),
            served: freed_worker.0,
            status: 200,
            class: proto::completed::Class::Ok.into(),
            ttft_micros: 5_000,
            tokens_in: 512,
            tokens_out: 32,
            duration_micros: 10_000,
            tokens_cached: 0,
        },
    )
    .expect("complete");

    let freed_pub = snap
        .scored_for(
            bed.reads
                .objects
                .object_of(freed_worker)
                .expect("w")
                .as_ref(),
        )
        .expect("sample")
        .0
        .publication;
    settled(|| {
        bed.store.deciding(|world| {
            let (count, _) = world
                .spec()
                .engine()
                .counting_ended()
                .next()
                .expect("count");
            count
                .credits()
                .tally
                .load()
                .get(&(freed_worker, 0))
                .is_some_and(|row| row.release_counting(world.micros(sample_at), freed_pub, 0) == 1)
        })
    })
    .await;

    // Next decision sees all 3 workers still reporting running=1, yet routes straight to freed_worker.
    let next = bed.ask(frame(4, 104)).await;
    assert_eq!(
        picked(&next),
        freed_worker,
        "controller must route to the newly idle worker despite stale running=1 report"
    );
}

#[tokio::test]
async fn mirror_completion_routes_ended_credit_only_to_copies_under_stale_running_report() {
    let catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    let mut doc: PolicySpec = serde_yaml::from_str(
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  ll:
    filter: [healthy]
    score: [least-load]
    pick: best
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: ll
    shadow: { labels: [lane=trial], percent: 100 }
",
    )
    .expect("least-load shadow spec");
    doc.generation = 1;
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid shadow spec");
    let mut bed = bed(Some(spec), true, (1, 8), []);
    let add_trial = |url: &str| {
        let mut facts = WorkerFacts {
            key: url.to_owned(),
            engine: url.to_owned(),
            incarnation: 1,
            role: Role::Single,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        };
        facts.labels.insert("lane".to_owned(), "trial".to_owned());
        written_ready(&bed.store, &bed.reads.objects, facts)
    };
    let t0_w = add_trial("http://trial-ended-0:8000");
    let t1_w = add_trial("http://trial-ended-1:8000");
    let t2_w = add_trial("http://trial-ended-2:8000");
    let trials = [t0_w, t1_w, t2_w];
    let hand = Hand::new(GATEWAY);
    let t0 = bed.script.taken;

    // Issue and dispatch one mirror request to each of the 3 shadow workers.
    let mut leases = Vec::new();
    for (req, seed) in [(1u8, 201u64), (2, 202), (3, 203)] {
        let mut f = frame(req, seed);
        f.mirror = true;
        let answer = bed.ask(f).await;
        let id = lease_id(&answer);
        let target = picked(&answer);
        assert!(trials.contains(&target));
        leases.push((id, target));
        lifecycle::dispatched(
            &bed.store,
            &hand,
            &proto::Dispatched {
                lease_id: id,
                target_index: 0,
                side: proto::Side::Single.into(),
                since_decision_micros: 100,
            },
            t0 + Duration::from_secs(2),
        )
        .expect("dispatch mirror");
    }

    let (freed_lease, freed_worker) = leases[0];
    settled(|| {
        bed.store.deciding(|world| {
            let (count, _) = world
                .copies_world()
                .expect("copies world")
                .spec()
                .engine()
                .counting_ended()
                .next()
                .expect("copies count");
            count.credits().held(freed_worker) >= 1
        })
    })
    .await;

    // Seed a live credit row for `(freed_worker, 0)` before publishing the report so the live
    // assertion below verifies an existing row receives zero credit rather than masking a missing
    // row with `map_or(0)`.
    bed.store.deciding(|world| {
        use crate::{
            engine::{decision::Target, sticky_sessions::SessionVerdict, view::Session},
            tracking::lease::{Lease, LeaseKind, Side as LeaseSide},
        };

        let (count, _) = world
            .spec()
            .engine()
            .counting_ended()
            .next()
            .expect("live count");
        let seed_lease = Lease {
            id: LeaseId(9_999),
            kind: LeaseKind::Credit,
            side: LeaseSide::Single,
            target_index: 0,
            booked: freed_worker,
            generation: 1,
            session: Session::NONE,
            session_verdict: SessionVerdict::None,
            issued_micros: world.micros(t0),
            tokens: 0,
            bytes: 0,
            chars: 0,
        };
        let target = Target {
            position: 0,
            id: freed_worker,
            dp_rank: 0,
            pair: None,
        };
        count.dispatched(&seed_lease, &target, LeaseSide::Single, 100u32, || true);
    });

    // Publish stale load reports showing running=1 on all 3 shadow workers. Keep scripted times
    // seconds ahead of wall-clock setup so `published_at < ended` holds under heavy parallel load.
    let sample_at = t0 + Duration::from_secs(5);
    let told_at = t0 + Duration::from_secs(6);
    let reports: Vec<_> = trials
        .into_iter()
        .map(|id| {
            let url = bed
                .reads
                .objects
                .object_of(id)
                .expect("trial worker")
                .url()
                .to_owned();
            (url, load_at(1, sample_at))
        })
        .collect();
    let snap = LoadSnapshot::from_loads_for_test(reports);
    bed.loads.send_replace(Arc::clone(&snap));
    bed.store.deciding(|world| {
        frame_loads::tell(world, &bed.reads.objects, &snap, told_at);
    });

    // Complete only the first mirror lease while all 3 shadow reports stay at running=1.
    let mut own_failed = lifecycle::OwnFailed::default();
    lifecycle::completed(
        &bed.store,
        &hand,
        &bed.reads.objects,
        &mut own_failed,
        &proto::Completed {
            lease_id: freed_lease,
            side: proto::Side::Single.into(),
            served: freed_worker.0,
            status: 200,
            class: proto::completed::Class::Ok.into(),
            ttft_micros: 5_000,
            tokens_in: 512,
            tokens_out: 32,
            duration_micros: 10_000_000,
            tokens_cached: 0,
        },
    )
    .expect("complete mirror");

    let freed_pub = snap
        .scored_for(
            bed.reads
                .objects
                .object_of(freed_worker)
                .expect("w")
                .as_ref(),
        )
        .expect("sample")
        .0
        .publication;
    settled(|| {
        bed.store.deciding(|world| {
            let (count, _) = world
                .copies_world()
                .expect("copies world")
                .spec()
                .engine()
                .counting_ended()
                .next()
                .expect("copies count");
            count
                .credits()
                .tally
                .load()
                .get(&(freed_worker, 0))
                .is_some_and(|row| row.release_counting(world.micros(sample_at), freed_pub, 0) == 1)
        })
    })
    .await;

    // Live engine's seeded row for freed_worker must exist and have zero completion credit.
    let live_credit = bed.store.deciding(|world| {
        let (count, _) = world
            .spec()
            .engine()
            .counting_ended()
            .next()
            .expect("live count");
        let row = count
            .credits()
            .tally
            .load()
            .get(&(freed_worker, 0))
            .expect("seeded live credit row must exist")
            .clone();
        row.release_counting(world.micros(sample_at), freed_pub, 0)
    });
    assert_eq!(
        live_credit, 0,
        "mirror completion must not credit live engine"
    );

    // Next mirror ask sees all 3 shadow workers reporting running=1, yet picks freed_worker via
    // copies' ended credit.
    let mut next_req = frame(4, 204);
    next_req.mirror = true;
    let next = bed.ask(next_req).await;
    assert_eq!(
        picked(&next),
        freed_worker,
        "copies least-load must route to freed shadow worker despite stale running=1 report"
    );

    // Publishing a newer LoadSnapshot via frame_loads::tell alone (without another completion)
    // must advance copies_world()'s publication via `each_world`, clearing the prior pub's credit.
    let sample_at2 = t0 + Duration::from_secs(12);
    let told_at2 = t0 + Duration::from_secs(13);
    let reports2: Vec<_> = trials
        .into_iter()
        .map(|id| {
            let url = bed
                .reads
                .objects
                .object_of(id)
                .expect("trial worker")
                .url()
                .to_owned();
            (url, load_at(0, sample_at2))
        })
        .collect();
    let snap2 = LoadSnapshot::from_loads_for_test(reports2);
    bed.loads.send_replace(Arc::clone(&snap2));
    bed.store.deciding(|world| {
        frame_loads::tell(world, &bed.reads.objects, &snap2, told_at2);
    });
    let stale_after = bed.store.deciding(|world| {
        let (count, _) = world
            .copies_world()
            .expect("copies world")
            .spec()
            .engine()
            .counting_ended()
            .next()
            .expect("copies count");
        count
            .credits()
            .tally
            .load()
            .get(&(freed_worker, 0))
            .expect("copies credit row")
            .release_counting(world.micros(sample_at), freed_pub, 0)
    });
    assert_eq!(
        stale_after, 0,
        "frame_loads::tell must advance copies_world() publication and clear prior ended credit"
    );
}
