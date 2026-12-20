use std::{sync::mpsc, thread, time::Instant};

use smg_worker::{worker::WorkerStatus as ObjectStatus, UNKNOWN_MODEL_ID};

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

#[tokio::test(start_paused = true)]
async fn unrelated_reconciliation_does_not_suppress_realtime_alternate() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::new(5, &peer);

    let (rt0, rt1, rt2) = (WorkerId(920), WorkerId(921), WorkerId(922));
    let (old3, old4) = (host.rows[3], host.rows[4]);
    let (new3, new4) = (WorkerId(923), WorkerId(924));

    let base_cut = StoreCheckpoint {
        at: Position { seq: 10, term: 2 },
        epoch: 10,
        rows: vec![
            snapshot_row(0, rt0.0, &[]),
            snapshot_row(1, rt1.0, &[("realtime", "true")]),
            snapshot_row(2, rt2.0, &[("realtime", "true")]),
            snapshot_row(3, old3.0, &[]),
            snapshot_row(4, old4.0, &[]),
        ],
    };
    assert!(host.objects.watch_from(&host.store, base_cut));
    for id in [rt0, rt1, rt2, old3, old4] {
        host.objects
            .object_of(id)
            .expect("laid")
            .set_status(ObjectStatus::Ready);
    }
    let laid1 = host.objects.object_of(rt1).expect("rt1");
    let laid2 = host.objects.object_of(rt2).expect("rt2");
    let old4_worker = host.objects.object_of(old4).expect("old4");
    let keep_rows = [rt0, rt1, rt2]
        .iter()
        .map(|&id| {
            host.objects
                .row_of(&host.objects.object(id).expect("obj"))
                .expect("standing")
        })
        .collect::<Vec<_>>();

    let mut next_rows = keep_rows;
    next_rows.push(snapshot_row(3, new3.0, &[]));
    next_rows.push(snapshot_row(4, new4.0, &[]));
    let next_cut = StoreCheckpoint {
        at: Position { seq: 11, term: 3 },
        epoch: 11,
        rows: next_rows,
    };

    let rt_list = PublishedList::new(Arc::from([Arc::clone(&laid1), Arc::clone(&laid2)]));
    let mut rt_req = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(rt_list.lent()))
    };
    rt_req.demands.realtime = true;
    let (_, rt_asked) = host.asked(&mut peer, &rt_req, pick_of(&[rt0, rt1])).await;
    let (_, aff_asked) = host
        .asked(&mut peer, &host.request(), pick_of(&[new4, new3]))
        .await;

    let (paused_tx, paused_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let objects = &host.objects;
    let store = &host.store;
    let (rt_res, rt_gave_up, aff_gave_up, aff_profile) = thread::scope(|scope| {
        let writer = scope.spawn(move || {
            Objects::<Members>::on_reconcile_put(move || {
                paused_tx.send(()).expect("signal paused");
                resume_rx.recv().expect("wait resume");
            });
            assert!(objects.watch_from(store, next_cut));
        });
        paused_rx.recv().expect("reconcile paused after new3");

        let (rt_placed, rt_gave_up) = rt_asked.place_saying(&rt_req);

        let laid3 = objects.object_of(new3).expect("new3 laid before pause");
        laid3.set_status(ObjectStatus::Ready);
        let half_aff = PublishedList::new(Arc::from([old4_worker, Arc::clone(&laid3)]));
        let aff_req = PlaceRequest {
            request_id: Some(ID),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(half_aff.lent()))
        };
        let (aff_placed, aff_gave_up) = aff_asked.place_saying(&aff_req);
        let aff_profile = aff_placed.expect("local fallback").profile;

        resume_tx.send(()).expect("resume reconcile");
        writer.join().expect("reconcile finished");
        (rt_placed, rt_gave_up, aff_gave_up, aff_profile)
    });

    assert_eq!(rt_gave_up, None);
    let mut rt_placed = rt_res.expect("unrelated realtime alternate still dispatches");
    assert_eq!(rt_placed.profile, "controller");
    assert!(Arc::ptr_eq(&rt_placed.worker, &laid1));
    assert_eq!(aff_gave_up, Some(GivenUp::NoTargetHeld));
    assert_eq!(aff_profile, "round_robin");
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
    rt_placed.sent(Side::Single);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("expected Dispatched");
    };
    assert_eq!(sent.target_index, 1);
}

#[tokio::test(start_paused = true)]
async fn settled_narrowed_list_after_watch_snapshot_keeps_alternate() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(3, &peer);

    let (a, b, c) = (WorkerId(931), WorkerId(932), WorkerId(933));
    let cut = StoreCheckpoint {
        at: Position { seq: 10, term: 2 },
        epoch: 10,
        rows: vec![
            snapshot_row(0, a.0, &[]),
            snapshot_row(1, b.0, &[]),
            snapshot_row(2, c.0, &[]),
        ],
    };
    assert!(host.objects.watch_from(&host.store, cut));
    let laid_a = host.objects.object_of(a).expect("a laid");
    let laid_b = host.objects.object_of(b).expect("b laid");
    let laid_c = host.objects.object_of(c).expect("c laid");
    laid_a.set_status(ObjectStatus::Ready);
    laid_b.set_status(ObjectStatus::Ready);
    laid_c.set_status(ObjectStatus::Ready);

    let narrowed = PublishedList::new(Arc::from([Arc::clone(&laid_b), Arc::clone(&laid_c)]));
    let req = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(narrowed.lent()))
    };
    let (_, asked) = host.asked(&mut peer, &req, pick_of(&[a, b, c])).await;
    let (placed, gave_up) = asked.place_saying(&req);
    assert_eq!(gave_up, None);
    let mut placed = placed.expect("alternate dispatched on narrowed settled list");
    assert_eq!(placed.profile, "controller");
    assert!(Arc::ptr_eq(&placed.worker, &laid_b));
    placed.sent(Side::Single);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("expected Dispatched");
    };
    assert_eq!(sent.target_index, 1);
}

#[tokio::test(start_paused = true)]
async fn wildcard_request_rejects_half_replaced_snapshot_of_named_workers() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let old0 = Arc::clone(&host.workers[0]);

    let (new0, new1) = (WorkerId(941), WorkerId(942));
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

    let half = PublishedList::new(Arc::from([old0, Arc::clone(&laid1)]));
    let req = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(UNKNOWN_MODEL_ID, WorkerLists::Single(half.lent()))
    };
    let (_, asked) = host.asked(&mut peer, &req, pick_of(&[new0, new1])).await;
    let (placed, gave_up) = asked.place_saying(&req);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert_eq!(placed.expect("local fallback").profile, "round_robin");
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
}

#[tokio::test(start_paused = true)]
async fn partial_rebuild_does_not_fall_through_past_rebuilt_alternate_to_unchanged_worker() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    let old_a = Arc::clone(&host.workers[0]);
    let unchanged_c = Arc::clone(&host.workers[2]);
    let c_id = host.rows[2];
    let row_c = host
        .objects
        .row_of(&host.objects.object(c_id).expect("obj"))
        .expect("standing c");

    let (new_a, new_b) = (WorkerId(951), WorkerId(952));
    let cut = StoreCheckpoint {
        at: Position { seq: 10, term: 2 },
        epoch: 10,
        rows: vec![
            snapshot_row(0, new_a.0, &[]),
            snapshot_row(1, new_b.0, &[]),
            row_c,
        ],
    };
    assert!(host.objects.watch_from(&host.store, cut));
    let laid_a = host.objects.object_of(new_a).expect("new_a laid");
    let laid_b = host.objects.object_of(new_b).expect("new_b laid");
    laid_a.set_status(ObjectStatus::Ready);
    laid_b.set_status(ObjectStatus::Ready);

    let half = PublishedList::new(Arc::from([old_a, Arc::clone(&laid_b), unchanged_c]));
    let req = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(half.lent()))
    };
    let (_, asked) = host
        .asked(&mut peer, &req, pick_of(&[new_a, new_b, c_id]))
        .await;
    let (placed, gave_up) = asked.place_saying(&req);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert_eq!(placed.expect("local fallback").profile, "round_robin");
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
}

#[tokio::test(start_paused = true)]
async fn pair_half_replaced_decode_snapshot_does_not_funnel_onto_alternate() {
    let mut peer = Peer::new(8);
    peer.read_hello().await;
    let pair = PairHost::of(paired(), 2, 0, &peer);
    let old_d0 = Arc::clone(pair.workers(0).1);

    let (p0, p1, d0, d1) = (WorkerId(961), WorkerId(962), WorkerId(963), WorkerId(964));
    let cut = StoreCheckpoint {
        at: Position { seq: 10, term: 2 },
        epoch: 10,
        rows: vec![
            snapshot_row(0, p0.0, &[]),
            snapshot_row(1, p1.0, &[]),
            snapshot_row(2, d0.0, &[]),
            snapshot_row(3, d1.0, &[]),
        ],
    };
    assert!(pair.host.objects.watch_from(&pair.host.store, cut));
    let laid_p0 = pair.host.objects.object_of(p0).expect("p0 laid");
    let laid_p1 = pair.host.objects.object_of(p1).expect("p1 laid");
    let laid_d0 = pair.host.objects.object_of(d0).expect("d0 laid");
    let laid_d1 = pair.host.objects.object_of(d1).expect("d1 laid");
    for w in [&laid_p0, &laid_p1, &laid_d0, &laid_d1] {
        w.set_status(ObjectStatus::Ready);
    }

    let prefills = PublishedList::new(Arc::from([Arc::clone(&laid_p0), Arc::clone(&laid_p1)]));
    let half_decodes = PublishedList::new(Arc::from([old_d0, Arc::clone(&laid_d1)]));
    let half_lists = PairLists::of(prefills.lent(), half_decodes.lent(), &pair.classes, &Open);
    let half_req = PairHost::request(ID, half_lists);
    let (_, asked) = pair
        .host
        .asked(&mut peer, &half_req, pairs_of(&[(p0, d0), (p1, d1)]))
        .await;
    let (placed, gave_up) = asked.place_saying(&half_req);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert_ne!(placed.expect("local fallback").profile, "controller");
    assert_eq!(
        report(&mut peer).await,
        released_whole(Reason::CommitFailed)
    );

    let full_decodes = PublishedList::new(Arc::from([Arc::clone(&laid_d0), Arc::clone(&laid_d1)]));
    let full_lists = PairLists::of(prefills.lent(), full_decodes.lent(), &pair.classes, &Open);
    let full_req = PairHost::request(ID, full_lists);
    let (_, asked) = pair
        .host
        .asked(&mut peer, &full_req, pairs_of(&[(p0, d0), (p1, d1)]))
        .await;
    let (placed, gave_up) = asked.place_saying(&full_req);
    assert_eq!(gave_up, None);
    let mut placed = placed.expect("controller pair placement");
    assert_eq!(placed.profile, "controller");
    assert!(Arc::ptr_eq(&placed.worker, &laid_p0));
    assert!(Arc::ptr_eq(
        placed.decode.as_ref().expect("decode"),
        &laid_d0
    ));
    placed.sent(Side::Prefill);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("expected Dispatched");
    };
    assert_eq!(sent.target_index, 0);
}
