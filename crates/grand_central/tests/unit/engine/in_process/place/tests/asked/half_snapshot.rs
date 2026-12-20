use std::time::Instant;

use smg_worker::worker::WorkerStatus as ObjectStatus;

use super::*;
use crate::store::{Position, StoreCheckpoint, WorkerRow, WorkerStatus};

fn snapshot_row(at: usize, id: u64, labels: &[(&str, &str)]) -> WorkerRow {
    let key = format!("http://worker-{at}:8000");
    let mut facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 2,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        wire_modes: WireModes::HTTP,
        reachable_from: Reachability::Any,
        ..WorkerFacts::default()
    };
    for &(name, value) in labels {
        facts.labels.insert(name.to_owned(), value.to_owned());
    }
    WorkerRow {
        id: WorkerId(id),
        revision: 1,
        status: WorkerStatus::Ready,
        overloaded: false,
        maker: Registrant::Control,
        facts,
        admitted_at: Instant::now(),
    }
}

#[tokio::test(start_paused = true)]
async fn half_replaced_snapshot_does_not_funnel_primary_miss_onto_alternate() {
    let mut peer = Peer::new(8);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let old_w0 = Arc::clone(&host.workers[0]);

    let (new0, new1) = (WorkerId(901), WorkerId(902));
    let cut = StoreCheckpoint {
        at: Position { seq: 10, term: 2 },
        epoch: 10,
        rows: vec![snapshot_row(0, new0.0, &[]), snapshot_row(1, new1.0, &[])],
    };
    assert!(host.objects.watch_from(&host.store, cut));
    let laid0 = host.objects.object_of(new0).expect("new0 laid");
    let laid1 = host.objects.object_of(new1).expect("new1 laid");
    laid0.set_status(ObjectStatus::Ready);
    laid1.set_status(ObjectStatus::Ready);

    let half: Arc<[Arc<dyn Worker>]> = Arc::from([old_w0, Arc::clone(&laid1)]);
    let half_list = PublishedList::new(half);
    let half_req = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(half_list.lent()))
    };
    let (_, asked) = host
        .asked(&mut peer, &half_req, pick_of(&[new0, new1]))
        .await;
    let (placed, gave_up) = asked.place_saying(&half_req);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    let placed = placed.expect("local fallback");
    assert_eq!(placed.profile, "round_robin");
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));

    let whole: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&laid0), Arc::clone(&laid1)]);
    let whole_list = PublishedList::new(whole);
    let whole_req = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(whole_list.lent()))
    };
    let (_, asked) = host
        .asked(&mut peer, &whole_req, pick_of(&[new0, new1]))
        .await;
    let (placed, gave_up) = asked.place_saying(&whole_req);
    assert_eq!(gave_up, None);
    let mut placed = placed.expect("controller placement");
    assert_eq!(placed.profile, "controller");
    assert!(Arc::ptr_eq(&placed.worker, &laid0));
    placed.sent(Side::Single);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("expected Dispatched");
    };
    assert_eq!(sent.target_index, 0);
}

#[tokio::test(start_paused = true)]
async fn non_realtime_primary_in_snapshot_still_falls_through_to_realtime_alternate() {
    let mut peer = Peer::speaking(4, 3);
    peer.read_hello().await;
    let host = Host::new(3, &peer);

    let (new0, new1, new2) = (WorkerId(911), WorkerId(912), WorkerId(913));
    let cut = StoreCheckpoint {
        at: Position { seq: 10, term: 2 },
        epoch: 10,
        rows: vec![
            snapshot_row(0, new0.0, &[]),
            snapshot_row(1, new1.0, &[("realtime", "true")]),
            snapshot_row(2, new2.0, &[("realtime", "true")]),
        ],
    };
    assert!(host.objects.watch_from(&host.store, cut));
    let laid0 = host.objects.object_of(new0).expect("new0 laid");
    let laid1 = host.objects.object_of(new1).expect("new1 laid");
    let laid2 = host.objects.object_of(new2).expect("new2 laid");
    laid0.set_status(ObjectStatus::Ready);
    laid1.set_status(ObjectStatus::Ready);
    laid2.set_status(ObjectStatus::Ready);

    let realtime_only: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&laid1), Arc::clone(&laid2)]);
    let list = PublishedList::new(realtime_only);
    let mut req = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()))
    };
    req.demands.realtime = true;
    let (_, asked) = host.asked(&mut peer, &req, pick_of(&[new0, new1])).await;
    let (placed, gave_up) = asked.place_saying(&req);
    assert_eq!(gave_up, None);
    let mut placed = placed.expect("controller realtime alternate");
    assert_eq!(placed.profile, "controller");
    assert!(Arc::ptr_eq(&placed.worker, &laid1));
    placed.sent(Side::Single);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("expected Dispatched");
    };
    assert_eq!(sent.target_index, 1);
}
