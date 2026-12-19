//! A worker whose report still counts a request that ended, through the controller's deciding
//! thread, its lease frames and a load snapshot's telling. The bed's clock holds every decision at
//! the election take. Behind it by milliseconds: a dispatch's frame is read at one, the next report
//! is sampled at two and told at three, and the request's gateway states a span of ten.

use smg_worker::worker::WorkerLoadResponse;

use super::*;
use crate::service::controller::lifecycle::tests::{a_completed, a_dispatched, completed};

/// A report of `running` requests and `waiting` queued uncached tokens.
fn load(running: i32, waiting: i32) -> WorkerLoadResponse {
    let mut load = one_rank_load(waiting, 0.0, 0.0);
    load.loads[0].num_running_reqs = running;
    load
}

fn behind(bed: &Bed, millis: u64) -> Instant {
    bed.script.taken + Duration::from_millis(millis)
}

/// Publishes one report a worker, sampled that many milliseconds behind the take, and tells the
/// store's engine the snapshot a millisecond later, as the serve's load task does.
fn publish(bed: &Bed, sampled: u64, reports: &[(WorkerId, WorkerLoadResponse)]) {
    let objects = &bed.reads.objects;
    let reports = reports.iter().map(|(id, report)| {
        let worker = objects.object_of(*id).expect("the registered worker");
        let mut report = report.clone();
        report.sampled_at = Some(behind(bed, sampled));
        (worker.url().to_owned(), report)
    });
    let newest = LoadSnapshot::from_loads_for_test(reports.collect());
    bed.loads.send_replace(Arc::clone(&newest));
    let told = behind(bed, sampled + 1);
    bed.store
        .deciding(|world| frame_loads::tell(world, objects, &newest, told));
}

fn dispatch(bed: &Bed, lease: u64, side: proto::Side) {
    let frame = proto::Dispatched {
        side: side.into(),
        ..a_dispatched(lease)
    };
    let hand = Hand::new(GATEWAY);
    lifecycle::dispatched(&bed.store, &hand, &frame, behind(bed, 1)).expect("the frame reads");
}

/// The gateway's word that a side ended well, ten milliseconds behind its dispatch.
fn complete(bed: &Bed, lease: u64, side: proto::Side, served: WorkerId) {
    let frame = proto::Completed {
        side: side.into(),
        duration_micros: 10_000,
        ..a_completed(lease, served)
    };
    completed(&bed.store, &Hand::new(GATEWAY), &frame).expect("the frame reads");
}

/// An aggregated worker's one request ends, and its report still counts the request. The next
/// request goes to that worker, which is idle, and not to a worker with a queue.
#[tokio::test]
async fn an_aggregated_worker_whose_request_ended_takes_the_next_request() {
    let mut bed = bed(Some(preset("least_load", 1)), true, (1, 8), []);
    let [freed, queued, other] = [0, 1, 2].map(|at| bed.workers[at]);
    let queue = |waiting| {
        [
            (freed, load(0, 0)),
            (queued, waiting),
            (other, load(0, 900_000)),
        ]
    };
    // Sampled ahead of every send: the first request goes to the one worker with no queue.
    publish(&bed, 0, &queue(load(0, 900_000)));
    let first = bed.ask(frame(1, 101)).await;
    assert_eq!(picked(&first), freed, "{first:?}");
    let lease = lease_of(&first).id;
    dispatch(&bed, lease, proto::Side::Single);
    settled(|| {
        let state = MemoryStore::get(&bed.store, GATEWAY, LeaseId(lease)).map(|on| on.state);
        matches!(state, Some(LeaseState::Dispatched { .. }))
    })
    .await;
    // The next report counts the request. A peer's queue is down to 100 tokens: less than a
    // running request costs, and more than an idle worker does.
    let mut reports = queue(load(0, 100));
    reports[0].1 = load(1, 0);
    publish(&bed, 2, &reports);
    complete(&bed, lease, proto::Side::Single, freed);
    settled(|| MemoryStore::get(&bed.store, GATEWAY, LeaseId(lease)).is_none()).await;
    let next = bed.ask(frame(2, 102)).await;
    assert_eq!(picked(&next), freed, "the worker is idle: {next:?}");
}

/// A document whose pair plan scores both sides by `least-load`, as its singles.
fn pair_by_load() -> AppliedSpec {
    let document: PolicySpec = serde_json::from_str(
        r#"{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "profiles": { "p": { "score": ["least-load"], "pick": "best" } },
              "bindings": [
                { "plan": "pd-pair", "profile": { "prefill": "p", "decode": "p" } },
                { "profile": "p" }
              ]
            }"#,
    )
    .expect("a document of this build");
    applied(&document)
}

fn decode_of(answer: &proto::DecideAnswer) -> WorkerId {
    let (targets, _) = pair_of(answer);
    let decode = targets.first().and_then(|(_, decode)| *decode);
    WorkerId(decode.expect("a pair's target names its decode"))
}

/// A decoder's one request ends, and its report still counts the request. No report here is
/// measured for a KV view, so the decoders are priced by their counts. The next pair's decode
/// goes to that decoder, which is idle, and not to the one with a queue.
#[tokio::test]
async fn a_decoder_whose_request_ended_takes_the_next_decode() {
    let mut bed = bed(Some(pair_by_load()), true, (1, 8), []);
    let objects = &bed.reads.objects;
    let freed = side_of(&bed, Role::Decode);
    let queued = ready(
        &bed.store,
        objects,
        "d1",
        MODEL,
        Role::Decode,
        WireModes::NONE,
    );
    let prefill = side_of(&bed, Role::Prefill);
    let queue = |waiting| {
        [
            (freed, load(0, 0)),
            (queued, waiting),
            (prefill, load(0, 0)),
        ]
    };
    publish(&bed, 0, &queue(load(0, 900_000)));
    let first = bed.ask(pair_frame(1, false)).await;
    assert_eq!(decode_of(&first), freed, "{first:?}");
    let sides = sides_of(&first);
    let lease = sides.first().expect("a lease a side").0;
    for side in [proto::Side::Prefill, proto::Side::Decode] {
        dispatch(&bed, lease, side);
    }
    let sent = |state: LeaseState| matches!(state, LeaseState::Dispatched { .. });
    settled(|| sent(decode_on_file(&bed, lease).0)).await;
    let mut reports = queue(load(0, 100));
    reports[0].1 = load(1, 0);
    publish(&bed, 2, &reports);
    complete(&bed, lease, proto::Side::Prefill, prefill);
    complete(&bed, lease, proto::Side::Decode, freed);
    settled(|| MemoryStore::get(&bed.store, GATEWAY, LeaseId(lease)).is_none()).await;
    let next = bed.ask(pair_frame(2, false)).await;
    assert_eq!(decode_of(&next), freed, "the decoder is idle: {next:?}");
}
