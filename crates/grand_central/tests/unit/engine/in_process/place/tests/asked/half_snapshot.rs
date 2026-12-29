use std::{sync::mpsc, thread, time::Instant};

use smg_worker::{worker::WorkerStatus as ObjectStatus, UNKNOWN_MODEL_ID};

use super::*;
use crate::{
    engine::Role,
    store::{Position, StoreCheckpoint, WorkerRow, WorkerStatus},
};

fn snapshot_row(at: usize, id: u64, labels: &[(&str, &str)]) -> WorkerRow {
    snapshot_row_with(at, id, MODEL, Role::Single, WireModes::HTTP, labels)
}

fn snapshot_row_with(
    at: usize,
    id: u64,
    model: &str,
    role: Role,
    wire_modes: WireModes,
    labels: &[(&str, &str)],
) -> WorkerRow {
    let scheme = match wire_modes {
        WireModes::GRPC => "grpc",
        WireModes::ZMQ => "zmq",
        _ => "http",
    };
    let key = format!("{scheme}://worker-{at}:8000");
    let mut facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 2,
        role,
        models: vec![model.to_owned()],
        dp_size: 1,
        wire_modes,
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

fn pool_of(objects: &Objects<Members>, gen: &Members, role: Role) -> PublishedList {
    PublishedList::new(Arc::clone(objects.lent(gen, role).workers))
}

#[tokio::test(start_paused = true)]
async fn paused_multi_row_takeover_never_exposes_half_replaced_model_generation() {
    let mut peer = Peer::new(8);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let old0 = Arc::clone(&host.workers[0]);
    let old1 = Arc::clone(&host.workers[1]);

    let (new0, new1) = (WorkerId(901), WorkerId(902));
    let cut = StoreCheckpoint {
        at: Position { seq: 10, term: 2 },
        epoch: 10,
        rows: vec![snapshot_row(0, new0.0, &[]), snapshot_row(1, new1.0, &[])],
    };
    let (_, asked_mid) = host
        .asked(&mut peer, &host.request(), pick_of(&[new1, new0]))
        .await;
    let (_, asked_stale) = host
        .asked(&mut peer, &host.request(), pick_of(&[new1, new0]))
        .await;

    let objects = &host.objects;
    let store = &host.store;
    let (mid_gen, mid_gave_up, mid_profile) = thread::scope(|scope| {
        let (paused_tx, paused_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let writer = scope.spawn(move || {
            let _hook = Objects::<Members>::on_reconcile_put_for_test(move |done| {
                if done == 1 {
                    let _ = paused_tx.send(());
                    let _ = resume_rx.recv();
                }
            });
            assert!(objects.watch_from(store, cut));
        });
        paused_rx.recv().expect("reconcile paused after new0");

        let mid_gen = objects
            .registry()
            .model_generation(MODEL)
            .expect("model generation stands");
        assert_eq!(mid_gen.members().len(), 2);
        assert!(mid_gen.members().iter().any(|w| Arc::ptr_eq(w, &old0)));
        assert!(mid_gen.members().iter().any(|w| Arc::ptr_eq(w, &old1)));

        let mid_list = pool_of(objects, &mid_gen, Role::Single);
        let mid_req = PlaceRequest {
            request_id: Some(ID),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(mid_list.lent()))
        };
        let (placed, gave_up) = asked_mid.place_saying(&mid_req);
        let profile = placed.expect("local fallback").profile;

        resume_tx.send(()).expect("resume reconcile");
        writer.join().expect("reconcile finished");
        (mid_gen, gave_up, profile)
    });

    assert_eq!(mid_gave_up, Some(GivenUp::NoTargetHeld));
    assert_eq!(mid_profile, "round_robin");
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));

    let stale_list = pool_of(objects, &mid_gen, Role::Single);
    let stale_req = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(stale_list.lent()))
    };
    let (placed, gave_up) = asked_stale.place_saying(&stale_req);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert_eq!(placed.expect("local fallback").profile, "round_robin");
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));

    let laid0 = host.objects.object_of(new0).expect("new0 laid");
    let laid1 = host.objects.object_of(new1).expect("new1 laid");
    laid0.set_status(ObjectStatus::Ready);
    laid1.set_status(ObjectStatus::Ready);

    let final_gen = host
        .objects
        .registry()
        .model_generation(MODEL)
        .expect("final generation");
    assert!(final_gen.members().iter().any(|w| Arc::ptr_eq(w, &laid0)));
    assert!(final_gen.members().iter().any(|w| Arc::ptr_eq(w, &laid1)));
    let whole_list = pool_of(&host.objects, &final_gen, Role::Single);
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
async fn paused_multi_row_takeover_never_exposes_half_replaced_global_generation_for_wildcard() {
    let mut peer = Peer::new(8);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let old0 = Arc::clone(&host.workers[0]);
    let old1 = Arc::clone(&host.workers[1]);

    let (new0, new1) = (WorkerId(941), WorkerId(942));
    let cut = StoreCheckpoint {
        at: Position { seq: 10, term: 2 },
        epoch: 10,
        rows: vec![snapshot_row(0, new0.0, &[]), snapshot_row(1, new1.0, &[])],
    };
    let (_, asked_mid) = host
        .asked(&mut peer, &host.request(), pick_of(&[new1, new0]))
        .await;

    let objects = &host.objects;
    let store = &host.store;
    let (mid_gave_up, mid_profile) = thread::scope(|scope| {
        let (paused_tx, paused_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let writer = scope.spawn(move || {
            let _hook = Objects::<Members>::on_reconcile_put_for_test(move |done| {
                if done == 1 {
                    let _ = paused_tx.send(());
                    let _ = resume_rx.recv();
                }
            });
            assert!(objects.watch_from(store, cut));
        });
        paused_rx.recv().expect("reconcile paused after new0");

        let mid_fleet = objects.registry().global_generation();
        assert_eq!(mid_fleet.members().len(), 2);
        assert!(mid_fleet.members().iter().any(|w| Arc::ptr_eq(w, &old0)));
        assert!(mid_fleet.members().iter().any(|w| Arc::ptr_eq(w, &old1)));

        let mid_list = pool_of(objects, &mid_fleet, Role::Single);
        let mid_req = PlaceRequest {
            request_id: Some(ID),
            ..PlaceRequest::of(UNKNOWN_MODEL_ID, WorkerLists::Single(mid_list.lent()))
        };
        let (placed, gave_up) = asked_mid.place_saying(&mid_req);
        let profile = placed.expect("local fallback").profile;

        resume_tx.send(()).expect("resume reconcile");
        writer.join().expect("reconcile finished");
        (gave_up, profile)
    });

    assert_eq!(mid_gave_up, Some(GivenUp::NoTargetHeld));
    assert_eq!(mid_profile, "round_robin");
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
}

#[tokio::test(start_paused = true)]
async fn paused_pd_decode_rebuild_and_add_never_exposes_partial_decode_pool() {
    let mut peer = Peer::new(8);
    peer.read_hello().await;
    let host = Host::stating(paired(), 3, &peer, |at, stated| {
        stated.role = if at < 2 { Role::Prefill } else { Role::Decode };
    });
    let old_d1 = Arc::clone(&host.workers[2]);
    let keep_p0 = host
        .objects
        .row_of(&host.objects.object(host.rows[0]).expect("p0 obj"))
        .expect("p0 row");
    let keep_p1 = host
        .objects
        .row_of(&host.objects.object(host.rows[1]).expect("p1 obj"))
        .expect("p1 row");
    let (p0, p1) = (keep_p0.id, keep_p1.id);

    let (new_d1, new_d0) = (WorkerId(961), WorkerId(962));
    let cut = StoreCheckpoint {
        at: Position { seq: 10, term: 2 },
        epoch: 10,
        rows: vec![
            keep_p0,
            keep_p1,
            snapshot_row_with(2, new_d1.0, MODEL, Role::Decode, WireModes::HTTP, &[]),
            snapshot_row_with(3, new_d0.0, MODEL, Role::Decode, WireModes::HTTP, &[]),
        ],
    };
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0_u32, 1][..]]);
    let init_gen = host
        .objects
        .registry()
        .model_generation(MODEL)
        .expect("init gen");
    let init_prefills = pool_of(&host.objects, &init_gen, Role::Prefill);
    let init_decodes = pool_of(&host.objects, &init_gen, Role::Decode);
    let init_lists = PairLists::of(init_prefills.lent(), init_decodes.lent(), &classes, &Open);
    let init_req = PairHost::request(ID, init_lists);
    let (_, asked_mid) = host
        .asked(
            &mut peer,
            &init_req,
            pairs_of(&[(p0, new_d0), (p1, new_d1)]),
        )
        .await;

    let objects = &host.objects;
    let store = &host.store;
    let (mid_gave_up, mid_profile) = thread::scope(|scope| {
        let (paused_tx, paused_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let writer = scope.spawn(move || {
            let _hook = Objects::<Members>::on_reconcile_put_for_test(move |done| {
                if done == 1 {
                    let _ = paused_tx.send(());
                    let _ = resume_rx.recv();
                }
            });
            assert!(objects.watch_from(store, cut));
        });
        paused_rx.recv().expect("reconcile paused after new_d1");

        let mid_gen = objects.registry().model_generation(MODEL).expect("mid gen");
        let mid_prefills = pool_of(objects, &mid_gen, Role::Prefill);
        let mid_decodes = pool_of(objects, &mid_gen, Role::Decode);
        assert_eq!(mid_decodes.lent().workers.len(), 1);
        assert!(Arc::ptr_eq(&mid_decodes.lent().workers[0], &old_d1));

        let mid_lists = PairLists::of(mid_prefills.lent(), mid_decodes.lent(), &classes, &Open);
        let mid_req = PairHost::request(ID, mid_lists);
        let (placed, gave_up) = asked_mid.place_saying(&mid_req);
        let profile = placed.expect("local fallback").profile;

        resume_tx.send(()).expect("resume reconcile");
        writer.join().expect("reconcile finished");
        (gave_up, profile)
    });

    assert_eq!(mid_gave_up, Some(GivenUp::NoTargetHeld));
    assert_ne!(mid_profile, "controller");
    assert_eq!(
        report(&mut peer).await,
        released_whole(Reason::CommitFailed)
    );

    let laid_d0 = host.objects.object_of(new_d0).expect("new_d0 laid");
    let laid_d1 = host.objects.object_of(new_d1).expect("new_d1 laid");
    laid_d0.set_status(ObjectStatus::Ready);
    laid_d1.set_status(ObjectStatus::Ready);

    let final_gen = host
        .objects
        .registry()
        .model_generation(MODEL)
        .expect("final gen");
    let final_prefills = pool_of(&host.objects, &final_gen, Role::Prefill);
    let final_decodes = pool_of(&host.objects, &final_gen, Role::Decode);
    let final_lists = PairLists::of(final_prefills.lent(), final_decodes.lent(), &classes, &Open);
    let final_req = PairHost::request(ID, final_lists);
    let (_, asked_final) = host
        .asked(
            &mut peer,
            &final_req,
            pairs_of(&[(p0, new_d0), (p1, new_d1)]),
        )
        .await;
    let (placed, gave_up) = asked_final.place_saying(&final_req);
    assert_eq!(gave_up, None);
    let mut placed = placed.expect("controller pair placement");
    assert_eq!(placed.profile, "controller");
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

#[tokio::test(start_paused = true)]
async fn paused_model_move_never_exposes_intermediate_single_worker_generation() {
    let mut peer = Peer::new(8);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let old_b = Arc::clone(&host.workers[0]);
    let old_c = Arc::clone(&host.workers[1]);

    let (new_b, moved_c, added_a) = (WorkerId(971), WorkerId(972), WorkerId(973));
    let cut = StoreCheckpoint {
        at: Position { seq: 10, term: 2 },
        epoch: 10,
        rows: vec![
            snapshot_row(0, new_b.0, &[]),
            snapshot_row_with(
                1,
                moved_c.0,
                "other-model",
                Role::Single,
                WireModes::HTTP,
                &[],
            ),
            snapshot_row(2, added_a.0, &[]),
        ],
    };
    let (_, asked_mid) = host
        .asked(&mut peer, &host.request(), pick_of(&[added_a, new_b]))
        .await;

    let objects = &host.objects;
    let store = &host.store;
    let (mid_gave_up, mid_profile) = thread::scope(|scope| {
        let (paused_tx, paused_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let writer = scope.spawn(move || {
            let _hook = Objects::<Members>::on_reconcile_put_for_test(move |done| {
                if done == 2 {
                    let _ = paused_tx.send(());
                    let _ = resume_rx.recv();
                }
            });
            assert!(objects.watch_from(store, cut));
        });
        paused_rx
            .recv()
            .expect("reconcile paused after new_b and moved_c");

        let mid_gen = objects
            .registry()
            .model_generation(MODEL)
            .expect("mid model generation");
        assert_eq!(mid_gen.members().len(), 2);
        assert!(mid_gen.members().iter().any(|w| Arc::ptr_eq(w, &old_b)));
        assert!(mid_gen.members().iter().any(|w| Arc::ptr_eq(w, &old_c)));
        assert!(objects.registry().model_generation("other-model").is_none());

        let mid_list = pool_of(objects, &mid_gen, Role::Single);
        let mid_req = PlaceRequest {
            request_id: Some(ID),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(mid_list.lent()))
        };
        let (placed, gave_up) = asked_mid.place_saying(&mid_req);
        let profile = placed.expect("local fallback").profile;

        resume_tx.send(()).expect("resume reconcile");
        writer.join().expect("reconcile finished");
        (gave_up, profile)
    });

    assert_eq!(mid_gave_up, Some(GivenUp::NoTargetHeld));
    assert_eq!(mid_profile, "round_robin");
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));

    let final_gen = host
        .objects
        .registry()
        .model_generation(MODEL)
        .expect("final generation");
    let laid_a = host.objects.object_of(added_a).expect("added_a");
    let laid_b = host.objects.object_of(new_b).expect("new_b");
    assert_eq!(final_gen.members().len(), 2);
    assert!(final_gen.members().iter().any(|w| Arc::ptr_eq(w, &laid_a)));
    assert!(final_gen.members().iter().any(|w| Arc::ptr_eq(w, &laid_b)));
    assert_eq!(
        host.objects
            .registry()
            .model_generation("other-model")
            .expect("other-model")
            .members()
            .len(),
        1
    );
}

#[tokio::test(start_paused = true)]
async fn paused_mixed_grpc_and_zmq_pool_rebuild_never_exposes_partial_pool() {
    let mut peer = Peer::new(8);
    peer.read_hello().await;
    let host = Host::stating(preset("round_robin"), 2, &peer, |at, stated| {
        let (scheme, mode) = if at == 0 {
            ("zmq", WireModes::ZMQ)
        } else {
            ("grpc", WireModes::GRPC)
        };
        let key = format!("{scheme}://worker-{at}:8000");
        stated.key = key.clone();
        stated.engine = key;
        stated.wire_modes = mode;
    });
    let old_z = Arc::clone(&host.workers[0]);
    let old_b = Arc::clone(&host.workers[1]);
    let keep_z = host
        .objects
        .row_of(&host.objects.object(host.rows[0]).expect("z obj"))
        .expect("z row");

    let (new_b, new_a) = (WorkerId(981), WorkerId(982));
    let cut = StoreCheckpoint {
        at: Position { seq: 10, term: 2 },
        epoch: 10,
        rows: vec![
            keep_z,
            snapshot_row_with(1, new_b.0, MODEL, Role::Single, WireModes::GRPC, &[]),
            snapshot_row_with(2, new_a.0, MODEL, Role::Single, WireModes::GRPC, &[]),
        ],
    };
    let (_, asked_mid) = host
        .asked(&mut peer, &host.request(), pick_of(&[new_a, new_b]))
        .await;

    let objects = &host.objects;
    let store = &host.store;
    let (mid_gave_up, mid_profile) = thread::scope(|scope| {
        let (paused_tx, paused_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let writer = scope.spawn(move || {
            let _hook = Objects::<Members>::on_reconcile_put_for_test(move |done| {
                if done == 1 {
                    let _ = paused_tx.send(());
                    let _ = resume_rx.recv();
                }
            });
            assert!(objects.watch_from(store, cut));
        });
        paused_rx.recv().expect("reconcile paused after new_b");

        let mid_gen = objects
            .registry()
            .model_generation(MODEL)
            .expect("mid generation");
        assert_eq!(mid_gen.members().len(), 2);
        assert!(mid_gen.members().iter().any(|w| Arc::ptr_eq(w, &old_z)));
        assert!(mid_gen.members().iter().any(|w| Arc::ptr_eq(w, &old_b)));

        let mid_list = pool_of(objects, &mid_gen, Role::Single);
        let mid_req = PlaceRequest {
            request_id: Some(ID),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(mid_list.lent()))
        };
        let (placed, gave_up) = asked_mid.place_saying(&mid_req);
        let profile = placed.expect("local fallback").profile;

        resume_tx.send(()).expect("resume reconcile");
        writer.join().expect("reconcile finished");
        (gave_up, profile)
    });

    assert_eq!(mid_gave_up, Some(GivenUp::NoTargetHeld));
    assert_eq!(mid_profile, "round_robin");
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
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

    let objects = &host.objects;
    let store = &host.store;
    let (rt_res, rt_gave_up, aff_gave_up, aff_profile) = thread::scope(|scope| {
        let (paused_tx, paused_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let writer = scope.spawn(move || {
            let _hook = Objects::<Members>::on_reconcile_put_for_test(move |done| {
                if done == 1 {
                    let _ = paused_tx.send(());
                    let _ = resume_rx.recv();
                }
            });
            assert!(objects.watch_from(store, next_cut));
        });
        paused_rx.recv().expect("reconcile paused after new3");

        let (rt_placed, rt_gave_up) = rt_asked.place_saying(&rt_req);

        let mid_gen = objects
            .registry()
            .model_generation(MODEL)
            .expect("mid generation");
        let aff_list = pool_of(objects, &mid_gen, Role::Single);
        let aff_req = PlaceRequest {
            request_id: Some(ID),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(aff_list.lent()))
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
async fn paused_in_place_relabel_of_two_workers_does_not_funnel_onto_unchanged_third() {
    let mut peer = Peer::new(8);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    let (id_a, id_b, id_c) = (host.rows[0], host.rows[1], host.rows[2]);
    let old_a = Arc::clone(&host.workers[0]);
    let old_b = Arc::clone(&host.workers[1]);
    let old_c = Arc::clone(&host.workers[2]);

    let mut row_a = host
        .objects
        .row_of(&host.objects.object(id_a).expect("a obj"))
        .expect("a row");
    row_a.revision += 1;
    row_a
        .facts
        .labels
        .insert("tier".to_owned(), "canary".to_owned());
    let mut row_b = host
        .objects
        .row_of(&host.objects.object(id_b).expect("b obj"))
        .expect("b row");
    row_b.revision += 1;
    row_b
        .facts
        .labels
        .insert("tier".to_owned(), "canary".to_owned());
    let row_c = host
        .objects
        .row_of(&host.objects.object(id_c).expect("c obj"))
        .expect("c row");

    let cut = StoreCheckpoint {
        at: Position { seq: 10, term: 2 },
        epoch: 10,
        rows: vec![row_a, row_b, row_c],
    };

    let (_, asked_mid) = host
        .asked(&mut peer, &host.request(), pick_of(&[id_a, id_b, id_c]))
        .await;
    let (_, asked_stale) = host
        .asked(&mut peer, &host.request(), pick_of(&[id_a, id_b, id_c]))
        .await;

    let objects = &host.objects;
    let store = &host.store;
    let (mid_gen, mid_profile, mid_worker, mid_gave_up) = thread::scope(|scope| {
        let (paused_tx, paused_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let writer = scope.spawn(move || {
            let _hook = Objects::<Members>::on_reconcile_put_for_test(move |done| {
                if done == 2 {
                    let _ = paused_tx.send(());
                    let _ = resume_rx.recv();
                }
            });
            assert!(objects.watch_from(store, cut));
        });
        paused_rx
            .recv()
            .expect("reconcile paused after in-place relabels of A and B");

        let mid_gen = objects
            .registry()
            .model_generation(MODEL)
            .expect("model generation stands");
        assert_eq!(mid_gen.members().len(), 3);
        assert!(mid_gen.members().iter().any(|w| Arc::ptr_eq(w, &old_a)));
        assert!(mid_gen.members().iter().any(|w| Arc::ptr_eq(w, &old_b)));
        assert!(mid_gen.members().iter().any(|w| Arc::ptr_eq(w, &old_c)));

        let mid_list = pool_of(objects, &mid_gen, Role::Single);
        let mid_req = PlaceRequest {
            request_id: Some(ID),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(mid_list.lent()))
        };
        let (placed, gave_up) = asked_mid.place_saying(&mid_req);
        let mut placed = placed.expect("primary A resolved on mid-reconcile list");
        let profile = placed.profile;
        let worker = Arc::clone(&placed.worker);
        placed.sent(Side::Single);

        resume_tx.send(()).expect("resume reconcile");
        writer.join().expect("reconcile finished");
        (mid_gen, profile, worker, gave_up)
    });

    assert_eq!(mid_gave_up, None);
    assert_eq!(mid_profile, "controller");
    assert!(
        Arc::ptr_eq(&mid_worker, &old_a),
        "must dispatch primary A, not funnel onto unchanged C"
    );
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("expected Dispatched");
    };
    assert_eq!(sent.target_index, 0);
    let Frame::Completed(_) = report(&mut peer).await else {
        panic!("expected Completed after mid placement drop");
    };

    let stale_list = pool_of(objects, &mid_gen, Role::Single);
    let stale_req = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(stale_list.lent()))
    };
    let (stale_placed, stale_gave_up) = asked_stale.place_saying(&stale_req);
    assert_eq!(stale_gave_up, None);
    let mut stale_placed = stale_placed.expect("primary A resolved on stale pre-reconcile list");
    assert!(Arc::ptr_eq(&stale_placed.worker, &old_a));
    stale_placed.sent(Side::Single);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("expected Dispatched");
    };
    assert_eq!(sent.target_index, 0);
    drop(stale_placed);
    let Frame::Completed(_) = report(&mut peer).await else {
        panic!("expected Completed after stale placement drop");
    };

    let new_a = host.objects.object_of(id_a).expect("new A");
    let new_b = host.objects.object_of(id_b).expect("new B");
    new_a.set_status(ObjectStatus::Ready);
    new_b.set_status(ObjectStatus::Ready);
    let final_gen = host
        .objects
        .registry()
        .model_generation(MODEL)
        .expect("final gen");
    let final_list = pool_of(&host.objects, &final_gen, Role::Single);
    let final_req = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(final_list.lent()))
    };
    let (_, asked_final) = host
        .asked(&mut peer, &final_req, pick_of(&[id_a, id_b, id_c]))
        .await;
    let (final_placed, final_gave_up) = asked_final.place_saying(&final_req);
    assert_eq!(final_gave_up, None);
    let mut final_placed = final_placed.expect("final primary A dispatched");
    assert!(Arc::ptr_eq(&final_placed.worker, &new_a));
    final_placed.sent(Side::Single);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("expected Dispatched");
    };
    assert_eq!(sent.target_index, 0);
}

#[tokio::test(start_paused = true)]
async fn incompatible_in_place_engine_move_does_not_retain_stale_predecessor() {
    let mut peer = Peer::new(8);
    peer.read_hello().await;
    let host = Host::stating(preset("round_robin"), 2, &peer, |at, facts| {
        facts.key = format!("http://engine-a:8000#{at}");
        facts.engine = "http://engine-a:8000".to_owned();
        facts.engine_kind = "sglang".to_owned();
        facts.dp_rank = u16::try_from(at).expect("rank fits u16");
        facts.dp_size = 3;
    });
    let (id_a, id_b) = (host.rows[0], host.rows[1]);
    let old_a = Arc::clone(&host.workers[0]);
    let pre_gen = host
        .objects
        .registry()
        .model_generation(MODEL)
        .expect("initial generation");

    let row_of = |id| {
        host.objects
            .row_of(&host.objects.object(id).expect("standing object"))
            .expect("standing row")
    };

    let mut moved_a = row_of(id_a);
    moved_a.revision += 1;
    moved_a.facts.engine = "http://engine-b:8000".to_owned();
    let mut relabel_b = row_of(id_b);
    relabel_b.revision += 1;
    relabel_b
        .facts
        .labels
        .insert("tier".to_owned(), "canary".to_owned());

    let cut = StoreCheckpoint {
        at: Position { seq: 10, term: 2 },
        epoch: 10,
        rows: vec![moved_a, relabel_b],
    };

    let (_, asked_stale) = host
        .asked(&mut peer, &host.request(), pick_of(&[id_a]))
        .await;
    assert!(host.objects.watch_from(&host.store, cut));

    assert!(
        host.objects.previous_object_of(id_a).is_none(),
        "engine move preserving row ID and URL key must not retain old engine handle as predecessor"
    );
    assert!(
        host.objects.previous_object_of(id_b).is_some(),
        "dispatch-compatible label-only relabel still retains predecessor"
    );

    let stale_list = pool_of(&host.objects, &pre_gen, Role::Single);
    let stale_req = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(stale_list.lent()))
    };
    let (placed, gave_up) = asked_stale.place_saying(&stale_req);
    assert_eq!(
        gave_up,
        Some(GivenUp::NoTargetHeld),
        "controller pick for moved engine must not dispatch stale predecessor handle"
    );
    let placed = placed.expect("falls back locally");
    assert_ne!(placed.profile, "controller");
    drop(placed);
    let Frame::Released(rel) = report(&mut peer).await else {
        panic!("expected Released for unheld stale predecessor");
    };
    assert_eq!(rel.reason, i32::from(Reason::CommitFailed));
    let _ = old_a;

    let prev_b = host.objects.object_of(id_b).expect("standing b");
    let mut runtime_b = row_of(id_b);
    runtime_b.revision += 1;
    runtime_b.facts.engine_kind = "vllm".to_owned();
    assert!(host.objects.watch_from(
        &host.store,
        StoreCheckpoint {
            at: Position { seq: 11, term: 2 },
            epoch: 11,
            rows: vec![row_of(id_a), runtime_b],
        },
    ));
    assert!(
        host.objects.previous_object_of(id_b).is_none(),
        "runtime change must not retain predecessor"
    );
    drop(prev_b);

    let prev_b = host.objects.object_of(id_b).expect("standing b");
    let mut transport_b = row_of(id_b);
    transport_b.revision += 1;
    transport_b.facts.wire_modes = WireModes::GRPC;
    assert!(host.objects.watch_from(
        &host.store,
        StoreCheckpoint {
            at: Position { seq: 12, term: 2 },
            epoch: 12,
            rows: vec![row_of(id_a), transport_b],
        },
    ));
    assert!(
        host.objects.previous_object_of(id_b).is_none(),
        "transport change must not retain predecessor"
    );
    drop(prev_b);

    let prev_b = host.objects.object_of(id_b).expect("standing b");
    let mut rank_b = row_of(id_b);
    rank_b.revision += 1;
    rank_b.facts.dp_rank = 2;
    assert!(host.objects.watch_from(
        &host.store,
        StoreCheckpoint {
            at: Position { seq: 13, term: 2 },
            epoch: 13,
            rows: vec![row_of(id_a), rank_b],
        },
    ));
    assert!(
        host.objects.previous_object_of(id_b).is_none(),
        "rank change must not retain predecessor"
    );
    drop(prev_b);
}

#[tokio::test(start_paused = true)]
async fn paused_decode_in_place_relabel_selects_current_alternate_for_pair_and_decode_reselect() {
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0_u32, 1][..]]);
    let row_of = |objects: &Objects<Members>, id| {
        objects
            .row_of(&objects.object(id).expect("standing obj"))
            .expect("standing row")
    };

    let mut peer = Peer::speaking(8, 2);
    peer.read_hello().await;
    let host = Host::stating(paired(), 4, &peer, |at, stated| {
        stated.role = if at < 2 { Role::Prefill } else { Role::Decode };
    });
    let (p0, p1, d0, d1) = (host.rows[0], host.rows[1], host.rows[2], host.rows[3]);
    let old_p0 = Arc::clone(&host.workers[0]);
    let old_p1 = Arc::clone(&host.workers[1]);
    let old_d0 = Arc::clone(&host.workers[2]);
    let old_d1 = Arc::clone(&host.workers[3]);

    let mut relabel_p1 = row_of(&host.objects, p1);
    relabel_p1.revision += 1;
    relabel_p1
        .facts
        .labels
        .insert("tier".to_owned(), "canary".to_owned());
    let mut relabel_d0 = row_of(&host.objects, d0);
    relabel_d0.revision += 1;
    relabel_d0
        .facts
        .labels
        .insert("tier".to_owned(), "canary".to_owned());
    let cut = StoreCheckpoint {
        at: Position { seq: 10, term: 2 },
        epoch: 10,
        rows: vec![
            row_of(&host.objects, p0),
            relabel_p1,
            relabel_d0,
            row_of(&host.objects, d1),
        ],
    };

    let init_gen = host
        .objects
        .registry()
        .model_generation(MODEL)
        .expect("init gen");
    let init_prefills = pool_of(&host.objects, &init_gen, Role::Prefill);
    let init_decodes = pool_of(&host.objects, &init_gen, Role::Decode);
    let init_lists = PairLists::of(init_prefills.lent(), init_decodes.lent(), &classes, &Open);
    let init_req = PairHost::request(ID, init_lists);
    let (_, asked_pair) = host
        .asked(&mut peer, &init_req, pairs_of(&[(p0, d0), (p0, d1)]))
        .await;

    let objects = &host.objects;
    let store = &host.store;
    let (pair_profile, pair_prefill, pair_decode, pair_gave_up, pair_decode_current) =
        thread::scope(|scope| {
            let (paused_tx, paused_rx) = mpsc::channel();
            let (resume_tx, resume_rx) = mpsc::channel();
            let writer = scope.spawn(move || {
                let _hook = Objects::<Members>::on_reconcile_put_for_test(move |done| {
                    if done == 2 {
                        let _ = paused_tx.send(());
                        let _ = resume_rx.recv();
                    }
                });
                assert!(objects.watch_from(store, cut));
            });
            paused_rx
                .recv()
                .expect("paused after in-place relabels of p1 and d0");

            assert!(!objects.registry().is_current_handle(&old_d0));
            assert!(objects.registry().is_current_handle(&old_d1));
            let mid_gen = objects
                .registry()
                .model_generation(MODEL)
                .expect("model generation stands");
            let mid_prefills = pool_of(objects, &mid_gen, Role::Prefill);
            let mid_decodes = pool_of(objects, &mid_gen, Role::Decode);
            assert!(mid_decodes
                .lent()
                .workers
                .iter()
                .any(|w| Arc::ptr_eq(w, &old_d0)));
            assert!(mid_decodes
                .lent()
                .workers
                .iter()
                .any(|w| Arc::ptr_eq(w, &old_d1)));
            assert!(mid_prefills
                .lent()
                .workers
                .iter()
                .any(|w| Arc::ptr_eq(w, &old_p1)));
            let mid_lists = PairLists::of(mid_prefills.lent(), mid_decodes.lent(), &classes, &Open);
            let mid_req = PairHost::request(ID, mid_lists);
            let (placed, gave_up) = asked_pair.place_saying(&mid_req);
            let mut placed = placed.expect("pair placement resolves current alternate decode");
            let profile = placed.profile;
            let prefill = Arc::clone(&placed.worker);
            let decode = Arc::clone(placed.decode.as_ref().expect("decode worker"));
            let decode_current = objects.registry().is_current_handle(&decode);
            placed.sent(Side::Prefill);
            placed.sent(Side::Decode);

            resume_tx.send(()).expect("resume pair reconcile");
            writer.join().expect("pair reconcile finished");
            (profile, prefill, decode, gave_up, decode_current)
        });

    assert_eq!(pair_gave_up, None);
    assert_eq!(pair_profile, "controller");
    assert!(Arc::ptr_eq(&pair_prefill, &old_p0));
    assert!(
        Arc::ptr_eq(&pair_decode, &old_d1),
        "pair_holds must skip stale predecessor decode d0 and select current alternate d1"
    );
    assert!(
        pair_decode_current,
        "chosen decode must be current in registry"
    );
    let Frame::Dispatched(sent_p) = report(&mut peer).await else {
        panic!("expected Prefill Dispatched");
    };
    assert_eq!(sent_p.target_index, 1);
    let Frame::Dispatched(sent_d) = report(&mut peer).await else {
        panic!("expected Decode Dispatched");
    };
    assert_eq!(sent_d.target_index, 1);

    let mut peer2 = Peer::speaking(8, 2);
    peer2.read_hello().await;
    let host2 = Host::stating(later(), 4, &peer2, |at, stated| {
        stated.role = if at < 2 { Role::Prefill } else { Role::Decode };
    });
    let (p0, p1, d0, d1) = (host2.rows[0], host2.rows[1], host2.rows[2], host2.rows[3]);
    let old_d0 = Arc::clone(&host2.workers[2]);
    let old_d1 = Arc::clone(&host2.workers[3]);

    let init_gen2 = host2
        .objects
        .registry()
        .model_generation(MODEL)
        .expect("init gen2");
    let init_prefills2 = pool_of(&host2.objects, &init_gen2, Role::Prefill);
    let init_decodes2 = pool_of(&host2.objects, &init_gen2, Role::Decode);
    let init_lists2 = PairLists::of(init_prefills2.lent(), init_decodes2.lent(), &classes, &Open);
    let init_req2 = PlaceRequest {
        decode_again: true,
        ..PairHost::request(ID, init_lists2)
    };
    let (_, asked_init) = host2
        .asked_beside(
            &mut peer2,
            &init_req2,
            pairs_under(&[(p0, d0)], &[proto::Side::Prefill]),
            None,
        )
        .await;
    let mut placement = asked_init.place(&init_req2).expect("prefill placement");
    assert!(placement.decode_chosen());
    placement.sent(Side::Prefill);
    let Frame::Dispatched(_) = report(&mut peer2).await else {
        panic!("expected initial prefill Dispatched");
    };

    let ask = placement.decode_asked(&host2.objects, &init_req2, WAIT);
    let told = pairs_under(&[(p0, d0), (p0, d1)], &[proto::Side::Decode]);
    let (_, decode_asked) = host2.answered(&mut peer2, ask, told, None).await;

    let mut relabel_p1 = row_of(&host2.objects, p1);
    relabel_p1.revision += 1;
    relabel_p1
        .facts
        .labels
        .insert("tier".to_owned(), "canary".to_owned());
    let mut relabel_d0 = row_of(&host2.objects, d0);
    relabel_d0.revision += 1;
    relabel_d0
        .facts
        .labels
        .insert("tier".to_owned(), "canary".to_owned());
    let cut2 = StoreCheckpoint {
        at: Position { seq: 10, term: 2 },
        epoch: 10,
        rows: vec![
            row_of(&host2.objects, p0),
            relabel_p1,
            relabel_d0,
            row_of(&host2.objects, d1),
        ],
    };

    let objects2 = &host2.objects;
    let store2 = &host2.store;
    let (reselected_decode, reselected_current) = thread::scope(|scope| {
        let (paused_tx, paused_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let writer = scope.spawn(move || {
            let _hook = Objects::<Members>::on_reconcile_put_for_test(move |done| {
                if done == 2 {
                    let _ = paused_tx.send(());
                    let _ = resume_rx.recv();
                }
            });
            assert!(objects2.watch_from(store2, cut2));
        });
        paused_rx
            .recv()
            .expect("paused after in-place relabels for decode reselect");

        assert!(!objects2.registry().is_current_handle(&old_d0));
        let mid_gen = objects2
            .registry()
            .model_generation(MODEL)
            .expect("model generation stands");
        let mid_prefills = pool_of(objects2, &mid_gen, Role::Prefill);
        let mid_decodes = pool_of(objects2, &mid_gen, Role::Decode);
        let mid_lists = PairLists::of(mid_prefills.lent(), mid_decodes.lent(), &classes, &Open);
        let mid_req = PlaceRequest {
            decode_again: true,
            ..PairHost::request(ID, mid_lists)
        };
        placement
            .decode_placed(decode_asked, &mid_req)
            .expect("decode re-selection takes current alternate d1");
        let taken = Arc::clone(placement.decode.as_ref().expect("reselected decode worker"));
        let current = objects2.registry().is_current_handle(&taken);
        placement.sent(Side::Decode);

        resume_tx
            .send(())
            .expect("resume decode reselect reconcile");
        writer.join().expect("decode reselect reconcile finished");
        (taken, current)
    });

    assert!(
        Arc::ptr_eq(&reselected_decode, &old_d1),
        "decode_holds must skip stale predecessor decode d0 and select current alternate d1"
    );
    assert!(
        reselected_current,
        "reselected decode must be current in registry"
    );
    let Frame::Dispatched(sent) = report(&mut peer2).await else {
        panic!("expected reselected Decode Dispatched");
    };
    assert_eq!(sent.target_index, 1);
}

#[tokio::test(start_paused = true)]
async fn decode_reselection_accepts_registry_replacement_from_another_writer() {
    use smg_worker::{
        identity::builder::BasicWorkerBuilder, model_card::ModelCard,
        test_support::no_health_check, worker::WorkerType,
    };

    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0_u32, 1][..]]);
    let mut peer = Peer::speaking(8, 2);
    peer.read_hello().await;
    let host = Host::stating(later(), 4, &peer, |at, stated| {
        stated.role = if at < 2 { Role::Prefill } else { Role::Decode };
    });
    let (p0, d0) = (host.rows[0], host.rows[2]);
    let old_d0 = Arc::clone(&host.workers[2]);

    let init_gen = host
        .objects
        .registry()
        .model_generation(MODEL)
        .expect("init gen");
    let init_prefills = pool_of(&host.objects, &init_gen, Role::Prefill);
    let init_decodes = pool_of(&host.objects, &init_gen, Role::Decode);
    let init_lists = PairLists::of(init_prefills.lent(), init_decodes.lent(), &classes, &Open);
    let init_req = PlaceRequest {
        decode_again: true,
        ..PairHost::request(ID, init_lists)
    };
    let (_, asked_init) = host
        .asked_beside(
            &mut peer,
            &init_req,
            pairs_under(&[(p0, d0)], &[proto::Side::Prefill]),
            None,
        )
        .await;
    let mut placement = asked_init.place(&init_req).expect("prefill placement");
    placement.sent(Side::Prefill);
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("expected initial prefill Dispatched");
    };

    let ask = placement.decode_asked(&host.objects, &init_req, WAIT);
    let told = pairs_under(&[(p0, d0)], &[proto::Side::Decode]);
    let (_, decode_asked) = host.answered(&mut peer, ask, told, None).await;

    let other_d0: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new(old_d0.url())
            .worker_type(WorkerType::Decode)
            .model(ModelCard::new(MODEL))
            .health_config(no_health_check())
            .status(ObjectStatus::Ready)
            .build(),
    );
    let registry = host.objects.registry();
    registry.register_or_replace(Arc::clone(&other_d0));
    let obj_id = host.objects.object(d0).expect("row object id");
    assert!(Arc::ptr_eq(
        &registry.get(&obj_id).expect("listed"),
        &other_d0
    ));
    assert!(Arc::ptr_eq(
        &host.objects.object_of(d0).expect("held"),
        &old_d0
    ));

    let fresh_gen = registry.model_generation(MODEL).expect("fresh gen");
    let fresh_prefills = pool_of(&host.objects, &fresh_gen, Role::Prefill);
    let fresh_decodes = PublishedList::new(
        registry
            .get_by_model(MODEL)
            .iter()
            .filter(|w| *w.worker_type() == WorkerType::Decode)
            .cloned()
            .collect(),
    );
    assert!(fresh_decodes
        .lent()
        .workers
        .iter()
        .any(|w| Arc::ptr_eq(w, &other_d0)));
    let fresh_lists = PairLists::of(fresh_prefills.lent(), fresh_decodes.lent(), &classes, &Open);
    let fresh_req = PlaceRequest {
        decode_again: true,
        ..PairHost::request(ID, fresh_lists)
    };
    placement
        .decode_placed(decode_asked, &fresh_req)
        .expect("decode reselection must accept registry-current replacement from another writer");
    let chosen = placement.decode.as_ref().expect("chosen decode");
    assert!(
        Arc::ptr_eq(chosen, &other_d0),
        "decode reselection must pick registry-current other_d0"
    );
    assert!(registry.is_current_handle(chosen));
    placement.sent(Side::Decode);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("expected reselected Decode Dispatched");
    };
    assert_eq!(sent.target_index, 0);

    let mut peer_stale = Peer::speaking(8, 2);
    peer_stale.read_hello().await;
    let host_stale = Host::stating(paired(), 4, &peer_stale, |at, stated| {
        stated.role = if at < 2 { Role::Prefill } else { Role::Decode };
    });
    let (sp0, sd0, sd1) = (host_stale.rows[0], host_stale.rows[2], host_stale.rows[3]);
    let stale_d0 = Arc::clone(&host_stale.workers[2]);
    let stale_d1 = Arc::clone(&host_stale.workers[3]);
    let stale_gen = host_stale
        .objects
        .registry()
        .model_generation(MODEL)
        .expect("stale gen");
    let stale_prefills = pool_of(&host_stale.objects, &stale_gen, Role::Prefill);
    let stale_decodes = pool_of(&host_stale.objects, &stale_gen, Role::Decode);
    let replacement_d0: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new(stale_d0.url())
            .worker_type(WorkerType::Decode)
            .model(ModelCard::new(MODEL))
            .health_config(no_health_check())
            .status(ObjectStatus::Ready)
            .build(),
    );
    host_stale
        .objects
        .registry()
        .register_or_replace(replacement_d0);
    let stale_lists = PairLists::of(stale_prefills.lent(), stale_decodes.lent(), &classes, &Open);
    let stale_req = PairHost::request(ID, stale_lists);
    let (_, asked_stale) = host_stale
        .asked(
            &mut peer_stale,
            &stale_req,
            pairs_of(&[(sp0, sd0), (sp0, sd1)]),
        )
        .await;
    let (placed, gave_up) = asked_stale.place_saying(&stale_req);
    assert_eq!(gave_up, None);
    let mut placed = placed.expect("falls back to current alternate d1");
    let chosen_decode = placed.decode.as_ref().expect("decode");
    assert!(
        Arc::ptr_eq(chosen_decode, &stale_d1),
        "stale own decode superseded in registry must not be selected"
    );
    assert!(host_stale
        .objects
        .registry()
        .is_current_handle(chosen_decode));
    placed.sent(Side::Prefill);
    placed.sent(Side::Decode);
}

#[tokio::test(start_paused = true)]
async fn paused_mooncake_prefill_kv_handoff_relabel_does_not_retain_stale_predecessor() {
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0_u32, 1][..]]);
    let row_of = |objects: &Objects<Members>, id| {
        objects
            .row_of(&objects.object(id).expect("standing obj"))
            .expect("standing row")
    };

    let mut peer = Peer::speaking(8, 2);
    peer.read_hello().await;
    let host = Host::stating(paired(), 4, &peer, |at, stated| {
        stated.role = if at < 2 { Role::Prefill } else { Role::Decode };
        if at == 0 {
            stated
                .labels
                .insert("kv_connector".to_owned(), "MooncakeConnector".to_owned());
            stated
                .labels
                .insert("kv_engine_id".to_owned(), "engine-1".to_owned());
        }
    });
    let (p0, p1, d0, d1) = (host.rows[0], host.rows[1], host.rows[2], host.rows[3]);
    let old_p0 = Arc::clone(&host.workers[0]);
    let old_p1 = Arc::clone(&host.workers[1]);

    let init_gen = host
        .objects
        .registry()
        .model_generation(MODEL)
        .expect("init gen");
    let init_prefills = pool_of(&host.objects, &init_gen, Role::Prefill);
    let init_decodes = pool_of(&host.objects, &init_gen, Role::Decode);
    let init_lists = PairLists::of(init_prefills.lent(), init_decodes.lent(), &classes, &Open);
    let init_req = PairHost::request(ID, init_lists);
    let (_, asked_pair) = host
        .asked(&mut peer, &init_req, pairs_of(&[(p0, d1), (p1, d1)]))
        .await;

    let mut relabel_p0 = row_of(&host.objects, p0);
    relabel_p0.revision += 1;
    relabel_p0
        .facts
        .labels
        .insert("kv_engine_id".to_owned(), "engine-2".to_owned());
    let mut relabel_d0 = row_of(&host.objects, d0);
    relabel_d0.revision += 1;
    relabel_d0
        .facts
        .labels
        .insert("tier".to_owned(), "canary".to_owned());
    let cut = StoreCheckpoint {
        at: Position { seq: 10, term: 2 },
        epoch: 10,
        rows: vec![
            relabel_p0,
            row_of(&host.objects, p1),
            relabel_d0,
            row_of(&host.objects, d1),
        ],
    };

    let objects = &host.objects;
    let store = &host.store;
    let (had_prev, chosen_prefill, gave_up) = thread::scope(|scope| {
        let (paused_tx, paused_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let writer = scope.spawn(move || {
            let _hook = Objects::<Members>::on_reconcile_put_for_test(move |done| {
                if done == 2 {
                    let _ = paused_tx.send(());
                    let _ = resume_rx.recv();
                }
            });
            assert!(objects.watch_from(store, cut));
        });
        paused_rx
            .recv()
            .expect("paused after Mooncake prefill engine-id relabel");

        let had_prev = objects.previous_object_of(p0).is_some();
        let mid_gen = objects.registry().model_generation(MODEL).expect("mid gen");
        let mid_prefills = pool_of(objects, &mid_gen, Role::Prefill);
        let mid_decodes = pool_of(objects, &mid_gen, Role::Decode);
        let mid_lists = PairLists::of(mid_prefills.lent(), mid_decodes.lent(), &classes, &Open);
        let mid_req = PairHost::request(ID, mid_lists);
        let (placed, gave_up) = asked_pair.place_saying(&mid_req);
        let mut placed = placed.expect("falls back to current pair (p1, d1)");
        let chosen = Arc::clone(&placed.worker);
        placed.sent(Side::Prefill);
        placed.sent(Side::Decode);

        resume_tx.send(()).expect("resume reconcile");
        writer.join().expect("reconcile finished");
        (had_prev, chosen, gave_up)
    });

    assert!(
        !had_prev,
        "Mooncake kv_engine_id change must not retain stale prefill predecessor"
    );
    assert_eq!(gave_up, None);
    assert!(
        !Arc::ptr_eq(&chosen_prefill, &old_p0),
        "paused Mooncake kv_engine_id change must never pair obsolete prefill handle"
    );
    assert!(Arc::ptr_eq(&chosen_prefill, &old_p1));

    let cur_p0 = host.objects.object_of(p0).expect("standing p0");
    let mut connector_p0 = row_of(&host.objects, p0);
    connector_p0.revision += 1;
    connector_p0
        .facts
        .labels
        .insert("kv_connector".to_owned(), "NixlConnector".to_owned());
    assert!(host.objects.watch_from(
        &host.store,
        StoreCheckpoint {
            at: Position { seq: 11, term: 2 },
            epoch: 11,
            rows: vec![
                connector_p0,
                row_of(&host.objects, p1),
                row_of(&host.objects, d0),
                row_of(&host.objects, d1),
            ],
        },
    ));
    assert!(
        host.objects.previous_object_of(p0).is_none(),
        "kv_connector change must not retain predecessor"
    );
    drop(cur_p0);

    let refreshed_p0 = host.objects.object_of(p0).expect("standing p0");
    let mut tier_p0 = row_of(&host.objects, p0);
    assert!(refreshed_p0.refresh_kv_engine_id(Some("engine-refreshed".to_owned())));
    tier_p0.revision += 1;
    tier_p0
        .facts
        .labels
        .insert("tier".to_owned(), "beta".to_owned());
    assert!(host.objects.watch_from(
        &host.store,
        StoreCheckpoint {
            at: Position { seq: 12, term: 2 },
            epoch: 12,
            rows: vec![
                tier_p0,
                row_of(&host.objects, p1),
                row_of(&host.objects, d0),
                row_of(&host.objects, d1),
            ],
        },
    ));
    assert!(
        host.objects.previous_object_of(p0).is_none(),
        "effective kv_engine_id mismatch after refresh must not retain predecessor"
    );
    drop(refreshed_p0);
}

#[tokio::test(start_paused = true)]
async fn stalled_single_row_kv_engine_id_relabel_excludes_outgoing_decode() {
    use crate::store::MembershipChange;

    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0_u32, 1][..]]);
    let mut peer = Peer::speaking(8, 2);
    peer.read_hello().await;
    let host = Host::stating(paired(), 4, &peer, |at, stated| {
        stated.role = if at < 2 { Role::Prefill } else { Role::Decode };
        if at == 2 {
            stated
                .labels
                .insert("kv_connector".to_owned(), "MooncakeConnector".to_owned());
            stated
                .labels
                .insert("kv_engine_id".to_owned(), "engine-1".to_owned());
        }
    });
    let (p0, d0, d1) = (host.rows[0], host.rows[2], host.rows[3]);
    let old_d0 = Arc::clone(&host.workers[2]);
    let old_d1 = Arc::clone(&host.workers[3]);
    let d0_obj = host.objects.object(d0).expect("d0 obj");
    let mut relabel_d0 = host.objects.row_of(&d0_obj).expect("d0 row");
    relabel_d0.revision += 1;
    relabel_d0
        .facts
        .labels
        .insert("kv_engine_id".to_owned(), "engine-2".to_owned());

    let init_gen = host
        .objects
        .registry()
        .model_generation(MODEL)
        .expect("init gen");
    let init_prefills = pool_of(&host.objects, &init_gen, Role::Prefill);
    let init_decodes = pool_of(&host.objects, &init_gen, Role::Decode);
    let init_lists = PairLists::of(init_prefills.lent(), init_decodes.lent(), &classes, &Open);
    let init_req = PairHost::request(ID, init_lists);
    let (_, asked_pair) = host
        .asked(&mut peer, &init_req, pairs_of(&[(p0, d0), (p0, d1)]))
        .await;

    let objects = &host.objects;
    let store = &host.store;
    let next_epoch = store.epoch() + 1;
    let (chosen_decode, gave_up) = thread::scope(|scope| {
        let (locked_tx, locked_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let old_d0_lock = Arc::clone(&old_d0);
        let blocker = scope.spawn(move || {
            let ran = objects.registry().with_current_worker(&old_d0_lock, || {
                locked_tx.send(()).expect("locked old_d0");
                release_rx.recv().expect("release old_d0");
            });
            assert_eq!(ran, Some(()));
        });
        locked_rx
            .recv()
            .expect("blocker holds old_d0 mutation lock");

        let writer = scope.spawn(move || {
            assert!(objects.follow_at(
                store,
                Position { seq: 10, term: 2 },
                next_epoch,
                MembershipChange::Relabelled { id: d0 },
                Some(relabel_d0),
            ));
        });

        let deadline = Instant::now() + Duration::from_secs(5);
        while objects
            .object_of(d0)
            .is_none_or(|cur| Arc::ptr_eq(&cur, &old_d0))
        {
            assert!(
                Instant::now() < deadline,
                "follow_at did not install new_d0 in holder before stalling on registry write"
            );
            thread::yield_now();
        }
        assert!(
            !objects.leaving(),
            "single-row Relabelled leaves leaving=false"
        );
        assert!(
            objects.previous_object_of(d0).is_none(),
            "incompatible kv_engine_id relabel clears dispatch-compatible previous"
        );
        assert!(
            Arc::ptr_eq(
                &objects.registry().get(&d0_obj).expect("registry d0"),
                &old_d0
            ),
            "registry write must still be stalled on old_d0"
        );

        let (placed, gave_up) = asked_pair.place_saying(&init_req);
        let mut placed = placed.expect("falls back to current alternate d1");
        let chosen = Arc::clone(placed.decode.as_ref().expect("chosen decode"));
        placed.sent(Side::Prefill);
        placed.sent(Side::Decode);

        release_tx.send(()).expect("unblock registry write");
        blocker.join().expect("blocker finished");
        writer.join().expect("writer finished");
        (chosen, gave_up)
    });

    assert_eq!(gave_up, None);
    assert!(
        !Arc::ptr_eq(&chosen_decode, &old_d0),
        "stalled single-row KV engine-ID relabel must never select outgoing old_d0"
    );
    assert!(Arc::ptr_eq(&chosen_decode, &old_d1));
}

#[tokio::test(start_paused = true)]
async fn paused_in_place_relabel_adding_dp_size_one_keeps_predecessors_without_funneling() {
    let mut peer = Peer::new(8);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    let (id_a, id_b, id_c) = (host.rows[0], host.rows[1], host.rows[2]);
    let old_a = Arc::clone(&host.workers[0]);
    let old_c = Arc::clone(&host.workers[2]);

    let row_of = |id| {
        host.objects
            .row_of(&host.objects.object(id).expect("obj"))
            .expect("row")
    };
    let mut row_a = row_of(id_a);
    row_a.revision += 1;
    row_a
        .facts
        .labels
        .insert("dp_size".to_owned(), "1".to_owned());
    let mut row_b = row_of(id_b);
    row_b.revision += 1;
    row_b
        .facts
        .labels
        .insert("dp_size".to_owned(), "1".to_owned());
    let row_c = row_of(id_c);

    let cut = StoreCheckpoint {
        at: Position { seq: 10, term: 2 },
        epoch: 10,
        rows: vec![row_a, row_b, row_c],
    };

    let (_, asked_mid) = host
        .asked(&mut peer, &host.request(), pick_of(&[id_a, id_b, id_c]))
        .await;

    let objects = &host.objects;
    let store = &host.store;
    let (prev_a, prev_b, chosen, gave_up) = thread::scope(|scope| {
        let (paused_tx, paused_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let writer = scope.spawn(move || {
            let _hook = Objects::<Members>::on_reconcile_put_for_test(move |done| {
                if done == 2 {
                    let _ = paused_tx.send(());
                    let _ = resume_rx.recv();
                }
            });
            assert!(objects.watch_from(store, cut));
        });
        paused_rx
            .recv()
            .expect("reconcile paused after adding dp_size=1 to A and B");

        let prev_a = objects.previous_object_of(id_a).is_some();
        let prev_b = objects.previous_object_of(id_b).is_some();
        let mid_gen = objects.registry().model_generation(MODEL).expect("mid gen");
        let mid_list = pool_of(objects, &mid_gen, Role::Single);
        let mid_req = PlaceRequest {
            request_id: Some(ID),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(mid_list.lent()))
        };
        let (placed, gave_up) = asked_mid.place_saying(&mid_req);
        let mut placed = placed.expect("primary A resolved on mid-reconcile list");
        let worker = Arc::clone(&placed.worker);
        placed.sent(Side::Single);

        resume_tx.send(()).expect("resume reconcile");
        writer.join().expect("reconcile finished");
        (prev_a, prev_b, worker, gave_up)
    });

    assert!(
        prev_a,
        "adding dp_size=1 to width-1 worker A keeps predecessor"
    );
    assert!(
        prev_b,
        "adding dp_size=1 to width-1 worker B keeps predecessor"
    );
    assert_eq!(gave_up, None);
    assert!(
        Arc::ptr_eq(&chosen, &old_a) && !Arc::ptr_eq(&chosen, &old_c),
        "adding dp_size=1 must dispatch primary A rather than funneling onto C"
    );

    // Changing effective dp_size label from 1 to 2 or invalid 0 must discard predecessor.
    let mut row_a2 = row_of(id_a);
    row_a2.revision += 1;
    row_a2
        .facts
        .labels
        .insert("dp_size".to_owned(), "2".to_owned());
    let keep_a = host.objects.object_of(id_a).expect("standing a");
    assert!(host.objects.watch_from(
        &host.store,
        StoreCheckpoint {
            at: Position { seq: 11, term: 2 },
            epoch: 11,
            rows: vec![row_a2, row_of(id_b), row_of(id_c)],
        },
    ));
    assert!(
        host.objects.previous_object_of(id_a).is_none(),
        "effective dp_size change 1 -> 2 must not retain predecessor"
    );
    drop(keep_a);

    let mut row_b0 = row_of(id_b);
    row_b0.revision += 1;
    row_b0
        .facts
        .labels
        .insert("dp_size".to_owned(), "0".to_owned());
    let keep_b = host.objects.object_of(id_b).expect("standing b");
    assert!(host.objects.watch_from(
        &host.store,
        StoreCheckpoint {
            at: Position { seq: 12, term: 2 },
            epoch: 12,
            rows: vec![row_of(id_a), row_b0, row_of(id_c)],
        },
    ));
    assert!(
        host.objects.previous_object_of(id_b).is_none(),
        "invalid dp_size=0 label must not retain predecessor"
    );
    drop(keep_b);
}

/// What another writer does between the pass that finds the pair full and the pass that keeps it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Meanwhile {
    Nothing,
    Relabels,
    ReplacesInRegistry,
    BeginsToReplaceTheList,
    StallsMovingTheEngine,
}

#[tokio::test(start_paused = true)]
async fn a_kept_full_pair_is_held_to_the_rules_of_the_first_pass_at_its_saved_places() {
    use smg_worker::{
        identity::builder::BasicWorkerBuilder, model_card::ModelCard,
        test_support::no_health_check, worker::WorkerType,
    };

    use crate::store::MembershipChange;

    #[derive(Debug)]
    struct Full;

    impl PairAdmission for Full {
        fn has_capacity(&self, _: usize) -> bool {
            true
        }

        fn has_room(&self, _: usize) -> bool {
            false
        }

        fn waits_for_room(&self, _: usize, _: usize) -> bool {
            true
        }
    }

    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0_u32, 1][..]]);
    let (prefill, decode) = (Side::Prefill, Side::Decode);
    for (side, replaced_before, meanwhile, kept) in [
        (prefill, false, Meanwhile::Nothing, true),
        (prefill, false, Meanwhile::Relabels, true),
        (decode, false, Meanwhile::Relabels, false),
        (decode, false, Meanwhile::ReplacesInRegistry, false),
        (prefill, true, Meanwhile::Nothing, true),
        (decode, true, Meanwhile::Nothing, true),
        (prefill, true, Meanwhile::BeginsToReplaceTheList, false),
        (decode, true, Meanwhile::BeginsToReplaceTheList, false),
        (decode, false, Meanwhile::StallsMovingTheEngine, false),
    ] {
        let case = format!("{side:?}, replaced before: {replaced_before}, {meanwhile:?}");
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        let host = Host::stating(paired(), 4, &peer, |at, stated| {
            stated.role = if at < 2 { Role::Prefill } else { Role::Decode };
            if at == 2 {
                for (name, value) in [
                    ("kv_connector", "MooncakeConnector"),
                    ("kv_engine_id", "engine-1"),
                ] {
                    stated.labels.insert(name.to_owned(), value.to_owned());
                }
            }
        });
        let (objects, store) = (&host.objects, &host.store);
        let registry = objects.registry();
        let (at, worker_type) = match side {
            Side::Prefill => (0, WorkerType::Prefill),
            _ => (2, WorkerType::Decode),
        };
        let (row, own) = (host.rows[at], Arc::clone(&host.workers[at]));
        let relabelled = |id: WorkerId, label: &str, value: &str| {
            let object = objects.object(id).expect("the row's object");
            let mut stood = objects.row_of(&object).expect("the row stands");
            stood.revision += 1;
            let label = label.to_owned();
            stood.facts.labels.insert(label, value.to_owned());
            stood
        };
        let follow = |row: WorkerRow| {
            let change = MembershipChange::Relabelled { id: row.id };
            let to = Position { seq: 10, term: 2 };
            assert!(objects.follow_at(store, to, store.epoch() + 1, change, Some(row)));
        };
        let replace = || {
            let other: Arc<dyn Worker> = Arc::new(
                <BasicWorkerBuilder>::new(own.url())
                    .worker_type(worker_type)
                    .model(ModelCard::new(MODEL))
                    .health_config(no_health_check())
                    .status(ObjectStatus::Ready)
                    .build(),
            );
            registry.register_or_replace(Arc::clone(&other));
            other
        };
        let stands = if replaced_before {
            replace()
        } else {
            Arc::clone(&own)
        };
        let of_type = |wanted: WorkerType| {
            let listed = registry.get_by_model(MODEL);
            let of = listed.iter().filter(|held| *held.worker_type() == wanted);
            PublishedList::new(of.cloned().collect())
        };
        let (prefills, decodes) = (of_type(WorkerType::Prefill), of_type(WorkerType::Decode));

        let lists = PairLists::of(prefills.lent(), decodes.lent(), &classes, &Full);
        let told = pairs_of(&[(host.rows[0], host.rows[2])]);
        let request = PairHost::request(ID, lists);
        let (_, asked) = host.asked(&mut peer, &request, told).await;

        let (written, gave_up, chosen) = thread::scope(|scope| {
            let (release, held) = mpsc::channel::<()>();
            let held = Cell::new(Some(held));
            let written = Cell::new(false);
            let write = || match meanwhile {
                Meanwhile::Nothing => {}
                Meanwhile::Relabels => follow(relabelled(row, "tier", "canary")),
                Meanwhile::ReplacesInRegistry => drop(replace()),
                Meanwhile::BeginsToReplaceTheList => {
                    let rows = [1, 0, 2, 3].map(|at| relabelled(host.rows[at], "tier", "canary"));
                    let cut = StoreCheckpoint {
                        at: Position { seq: 10, term: 2 },
                        epoch: 10,
                        rows: rows.into(),
                    };
                    let (began, begun) = mpsc::channel();
                    let held = held.take().expect("one write a case");
                    scope.spawn(move || {
                        let _hook = Objects::<Members>::on_reconcile_put_for_test(move |done| {
                            if done == 1 {
                                let _ = began.send(());
                                let _ = held.recv();
                            }
                        });
                        assert!(objects.watch_from(store, cut));
                    });
                    begun.recv().expect("the write paused after another row");
                    assert!(objects.leaving());
                }
                Meanwhile::StallsMovingTheEngine => {
                    let moved = relabelled(row, "kv_engine_id", "engine-2");
                    let (locked, is_locked) = mpsc::channel();
                    let held = held.take().expect("one write a case");
                    let stalled = Arc::clone(&own);
                    scope.spawn(move || {
                        let ran = registry.with_current_worker(&stalled, || {
                            let _ = locked.send(());
                            let _ = held.recv();
                        });
                        assert_eq!(ran, Some(()));
                    });
                    is_locked.recv().expect("the registry entry is locked");
                    scope.spawn(move || follow(moved));
                    let until = Instant::now() + Duration::from_secs(5);
                    while objects
                        .object_of(row)
                        .is_some_and(|now| Arc::ptr_eq(&now, &own))
                    {
                        assert!(Instant::now() < until, "the row did not get its new object");
                        thread::yield_now();
                    }
                }
            };
            // The decode's own state is read before its filter is asked: only the lookup is left.
            let admits = |worker: &dyn Worker| {
                if worker.url() == host.workers[2].url() && !written.replace(true) {
                    write();
                }
                true
            };
            let stated = PlaceRequest {
                admits: Some(&admits),
                ..PairHost::request(ID, lists)
            };
            let (placed, gave_up) = asked.place_saying(&stated);
            let chosen = placed.ok().map(|placed| match side {
                Side::Prefill => Arc::clone(&placed.worker),
                _ => Arc::clone(placed.decode.as_ref().expect("a decode")),
            });
            drop(release);
            (written.get(), gave_up, chosen)
        });
        assert!(written, "{case}");
        if kept {
            assert_eq!(gave_up, None, "{case}");
            let chosen = chosen.expect("the controller's pair");
            assert!(Arc::ptr_eq(&chosen, &stands), "{case}");
        } else {
            assert_eq!(gave_up, Some(GivenUp::NoTargetHeld), "{case}");
        }
    }
}
