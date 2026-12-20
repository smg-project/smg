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
                .is_some_and(|row| row.release_counting(world.micros(sample_at), freed_pub) == 1)
        })
    })
    .await;

    // Next decision sees all 3 workers still reporting running=1, yet routes straight to freed_worker.
    let next = bed.ask(frame(4, 104)).await;
    assert_eq!(
        picked(&next),
        freed_worker,
        "#13000: controller must route to the newly idle worker despite stale running=1 report"
    );
}
