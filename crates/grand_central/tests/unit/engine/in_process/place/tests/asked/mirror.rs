use super::*;

fn shadow_spec(generation: u64, shadowed: bool) -> AppliedSpec {
    let mut doc: serde_json::Value = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": generation,
        "view": { "labels": ["lane=live", "lane=trial"] },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "bindings": [{
            "labels": ["lane=live"],
            "profile": "p"
        }]
    });
    if shadowed {
        doc["bindings"][0]["shadow"] = serde_json::json!({ "labels": ["lane=trial"] });
    }
    let spec: PolicySpec = serde_json::from_value(doc).expect("shadow spec");
    let catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .asking_controller();
    AppliedSpec::validate_in(&spec, &catalog, &[]).expect("valid shadow spec")
}

fn shadow_host(peer: &Peer) -> Host {
    let engine = InProcess::new(shadow_spec(1, true));
    Host::stating(engine, 3, peer, |at, stated| {
        let lane = if at == 0 { "live" } else { "trial" };
        stated.labels.insert("lane".to_owned(), lane.to_owned());
    })
}

#[tokio::test(start_paused = true)]
async fn a_mirror_ask_sends_mirror_with_own_id_and_reports_dispatch_and_completion() {
    let mut peer = Peer::speaking(8, 4);
    peer.read_hello().await;
    let host = shadow_host(&peer);
    assert!(host.engine.has_copies());

    // Live and two concurrent mirror asks for the same live request ID run without `InFlight` clash.
    let live_req = host.request();
    let mut live_ask = pin!(host.ask(&live_req));
    assert!(poll(live_ask.as_mut()).is_pending());
    let live_sent = timeout(PATIENCE, peer.requests.next())
        .await
        .expect("live frame")
        .expect("live request");
    assert!(!live_sent.mirror);
    assert_eq!(live_sent.request_id, ID.as_bytes());

    let mirror_req = PlaceRequest {
        ticket: Some(Ticket {
            id: 99,
            max_wait_micros: 0,
        }),
        ..host.request()
    };
    let mut mirror_ask = pin!(host.engine.place_mirror_asked(
        &host.link,
        &host.objects,
        &mirror_req,
        WireModes::HTTP,
        WAIT,
    ));
    assert!(poll(mirror_ask.as_mut()).is_pending());
    let mirror_sent = timeout(PATIENCE, peer.requests.next())
        .await
        .expect("mirror frame")
        .expect("mirror request");
    assert!(mirror_sent.mirror);
    assert!(!mirror_sent.holds_requests);
    assert!(!mirror_sent.decode_later);
    assert_eq!(mirror_sent.ticket, None);
    assert_eq!(mirror_sent.decode_of, None);
    assert!(mirror_sent.named_profile.is_empty());
    assert_eq!(
        mirror_sent
            .constraints
            .as_ref()
            .expect("constraints")
            .wire_modes,
        u32::from(WireModes::HTTP.bits())
    );
    assert_ne!(mirror_sent.request_id, live_sent.request_id);

    // Second concurrent mirror ask gets a distinct ID from the first in-flight mirror ask.
    let mut second_mirror_ask = pin!(host.engine.place_mirror_asked(
        &host.link,
        &host.objects,
        &host.request(),
        WireModes::HTTP,
        WAIT,
    ));
    assert!(poll(second_mirror_ask.as_mut()).is_pending());
    let second_sent = timeout(PATIENCE, peer.requests.next())
        .await
        .expect("second mirror frame")
        .expect("second mirror request");
    assert!(second_sent.mirror);
    assert_ne!(second_sent.request_id, mirror_sent.request_id);
    assert_ne!(second_sent.request_id, live_sent.request_id);

    peer.answer_id(
        mirror_sent.request_id,
        host.link.term_floor(),
        pick_of(&[host.rows[1]]),
    );
    let asked = timeout(PATIENCE, mirror_ask).await.expect("mirror answer");
    assert!(asked.by_host().is_none());
    let (placed, gave_up) = asked.place_saying_without_fallback(&host.request());
    assert_eq!(gave_up, None);
    let mut placement = placed.expect("mirror placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
    assert!(silent(&mut peer));

    placement.sent(Side::Single);
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("expected Dispatched");
    };
    assert_eq!((sent.lease_id, sent.target_index), (LEASE, 0));
    let Frame::Completed(end) = report(&mut peer).await else {
        panic!("expected Completed");
    };
    assert_eq!(
        (end.lease_id, end.served, end.status, end.class),
        (LEASE, host.rows[1].0, 200, Class::Ok.into())
    );
    drop(placement);
    assert!(silent(&mut peer));

    // Complete remaining asks so nothing leaks.
    peer.answer_id(
        second_sent.request_id,
        host.link.term_floor(),
        pick_of(&[host.rows[2]]),
    );
    let second_asked = timeout(PATIENCE, second_mirror_ask)
        .await
        .expect("second mirror answer");
    drop(second_asked);
    assert_eq!(report(&mut peer).await, released(Reason::Abandoned));

    peer.answer_id(
        live_sent.request_id,
        host.link.term_floor(),
        pick_of(&[host.rows[0]]),
    );
    let live_asked = timeout(PATIENCE, live_ask).await.expect("live answer");
    drop(live_asked);
}

#[tokio::test(start_paused = true)]
async fn a_mirror_placement_dropped_unsent_or_unheld_releases_without_local_fallback() {
    let mut peer = Peer::speaking(4, 4);
    peer.read_hello().await;
    let host = shadow_host(&peer);

    // Placed mirror dropped unsent releases with Abandoned.
    let mut ask = pin!(host.engine.place_mirror_asked(
        &host.link,
        &host.objects,
        &host.request(),
        WireModes::HTTP,
        WAIT,
    ));
    assert!(poll(ask.as_mut()).is_pending());
    let sent = timeout(PATIENCE, peer.requests.next())
        .await
        .expect("mirror frame")
        .expect("frame");
    peer.answer_id(
        sent.request_id,
        host.link.term_floor(),
        pick_of(&[host.rows[1]]),
    );
    let asked = timeout(PATIENCE, ask).await.expect("answer");
    let placement = asked.place(&host.request()).expect("placed");
    assert!(silent(&mut peer));
    drop(placement);
    assert_eq!(report(&mut peer).await, released(Reason::Abandoned));
    assert!(silent(&mut peer));

    // Unheld target releases CommitFailed and never falls back to the local engine, even via `place`.
    let mut ask = pin!(host.engine.place_mirror_asked(
        &host.link,
        &host.objects,
        &host.request(),
        WireModes::HTTP,
        WAIT,
    ));
    assert!(poll(ask.as_mut()).is_pending());
    let sent = timeout(PATIENCE, peer.requests.next())
        .await
        .expect("mirror frame")
        .expect("frame");
    peer.answer_id(
        sent.request_id,
        host.link.term_floor(),
        pick_of(&[WorkerId(u64::MAX)]),
    );
    let asked = timeout(PATIENCE, ask).await.expect("answer");
    assert!(asked.by_host().is_none());
    let (placed, gave_up) = asked.place_saying(&host.request());
    assert!(placed.is_err(), "no local fallback on unheld mirror target");
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn a_mirror_ask_is_refused_unsent_below_protocol_four_and_releases_late_answers() {
    // Protocol < 4: refused unsent, zero frames on the wire, no local fallback.
    let mut old = Peer::speaking(4, 3);
    old.read_hello().await;
    let old_host = shadow_host(&old);
    let asked = old_host
        .engine
        .place_mirror_asked(
            &old_host.link,
            &old_host.objects,
            &old_host.request(),
            WireModes::HTTP,
            WAIT,
        )
        .await;
    assert!(matches!(
        asked.unavailable(),
        Some(Unavailable::Unsent(Error::OutOfRange("mirror")))
    ));
    assert!(asked.by_host().is_some());
    assert!(poll(pin!(old.requests.next())).is_pending());
    assert!(old.link.stands());
    assert!(asked.place(&old_host.request()).is_err());

    // Protocol 4 timeout: returns Late, never places locally, and releases the late answer's lease.
    let mut peer = Peer::speaking(4, 4);
    peer.read_hello().await;
    let host = shadow_host(&peer);
    let mut ask = pin!(host.engine.place_mirror_asked(
        &host.link,
        &host.objects,
        &host.request(),
        WireModes::HTTP,
        WAIT,
    ));
    assert!(poll(ask.as_mut()).is_pending());
    let sent = timeout(PATIENCE, peer.requests.next())
        .await
        .expect("mirror frame")
        .expect("frame");
    tokio::time::advance(WAIT + Duration::from_millis(1)).await;
    let asked = timeout(PATIENCE, ask).await.expect("timed out");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    assert!(asked.by_host().is_some());
    assert!(asked.place(&host.request()).is_err());

    peer.answer_id(
        sent.request_id,
        host.link.term_floor(),
        pick_of(&[host.rows[1]]),
    );
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));

    // Unexpected Queue with a controller ticket is never held locally and releases the ticket.
    let mut ask = pin!(host.engine.place_mirror_asked(
        &host.link,
        &host.objects,
        &host.request(),
        WireModes::HTTP,
        WAIT,
    ));
    assert!(poll(ask.as_mut()).is_pending());
    let sent = timeout(PATIENCE, peer.requests.next())
        .await
        .expect("mirror frame")
        .expect("frame");
    let queued = Answer::Decision(proto::Decision {
        outcome: Some(Told::Queue(proto::Queue {
            ticket: 77,
            ..proto::Queue::default()
        })),
        ..proto::Decision::default()
    });
    peer.answer_id(sent.request_id, host.link.term_floor(), queued);
    let asked = timeout(PATIENCE, ask).await.expect("queue answer");
    assert_eq!(asked.place(&host.request()).err(), Some(Unplaced::Queued));
    let Frame::Released(ticket) = report(&mut peer).await else {
        panic!("expected ticket release");
    };
    assert_eq!(ticket.what, Some(proto::released::What::Ticket(77)));
}

#[tokio::test(start_paused = true)]
async fn a_delayed_mirror_answer_rejects_a_worker_relabeled_to_live_and_releases_its_lease() {
    use std::collections::BTreeMap;

    use crate::store::WorkerPatch;

    let mut peer = Peer::speaking(8, 4);
    peer.read_hello().await;
    let host = shadow_host(&peer);

    // Sub-case 1: controller picks trial row 1, which is relabeled to `lane=live` (preserving
    // `WorkerId`) before the answer is placed; mirror must reject it and release `CommitFailed`.
    let mut ask = pin!(host.engine.place_mirror_asked(
        &host.link,
        &host.objects,
        &host.request(),
        WireModes::HTTP,
        WAIT,
    ));
    assert!(poll(ask.as_mut()).is_pending());
    let sent = timeout(PATIENCE, peer.requests.next())
        .await
        .expect("mirror frame")
        .expect("frame");
    peer.answer_id(
        sent.request_id,
        host.link.term_floor(),
        pick_of(&[host.rows[1]]),
    );
    let asked = timeout(PATIENCE, ask).await.expect("answer");

    let rev = host.objects.read_row(host.rows[1]).expect("row").revision;
    host.objects
        .patch(
            &host.store,
            host.rows[1],
            WorkerPatch {
                labels: Some(BTreeMap::from([("lane".to_owned(), "live".to_owned())])),
                ..WorkerPatch::default()
            },
            rev,
        )
        .expect("relabel applies");
    let refreshed: Arc<[Arc<dyn Worker>]> = host
        .rows
        .iter()
        .map(|row| {
            let id = host.objects.object(*row).expect("object id");
            let w = host.objects.registry().get(&id).expect("worker");
            w.set_status(WorkerStatus::Ready);
            w
        })
        .collect();
    let fresh_list = PublishedList::new(refreshed);
    let fresh_req = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(fresh_list.lent()))
    };

    let (placed, gave_up) = asked.place_saying_without_fallback(&fresh_req);
    assert!(
        placed.is_err(),
        "relabeled live worker must never receive a mirror copy"
    );
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));

    // Sub-case 2: controller picks [relabeled row 1, still-trial row 2] -> skips row 1, picks row 2.
    let mut ask = pin!(host.engine.place_mirror_asked(
        &host.link,
        &host.objects,
        &fresh_req,
        WireModes::HTTP,
        WAIT,
    ));
    assert!(poll(ask.as_mut()).is_pending());
    let sent = timeout(PATIENCE, peer.requests.next())
        .await
        .expect("mirror frame")
        .expect("frame");
    peer.answer_id(
        sent.request_id,
        host.link.term_floor(),
        pick_of(&[host.rows[1], host.rows[2]]),
    );
    let asked = timeout(PATIENCE, ask).await.expect("answer");
    let (placed, gave_up) = asked.place_saying_without_fallback(&fresh_req);
    assert_eq!(gave_up, None);
    let placement = placed.expect("falls through to remaining trial target");
    assert_eq!(placement.worker.url(), host.workers[2].url());
    drop(placement);
    assert_eq!(report(&mut peer).await, released(Reason::Abandoned));

    // Sub-case 3: spec reload removes `shadow` while mirror ask is in flight -> rejects stale pick
    // and flips `InProcess::has_copies()` to false.
    let mut ask = pin!(host.engine.place_mirror_asked(
        &host.link,
        &host.objects,
        &fresh_req,
        WireModes::HTTP,
        WAIT,
    ));
    assert!(poll(ask.as_mut()).is_pending());
    let sent = timeout(PATIENCE, peer.requests.next())
        .await
        .expect("mirror frame")
        .expect("frame");
    peer.answer_id(
        sent.request_id,
        host.link.term_floor(),
        pick_of(&[host.rows[2]]),
    );
    let asked = timeout(PATIENCE, ask).await.expect("answer");
    host.engine
        .apply(shadow_spec(2, false))
        .expect("apply spec without shadow");
    assert!(!host.engine.has_copies());
    let (placed, gave_up) = asked.place_saying_without_fallback(&fresh_req);
    assert!(placed.is_err(), "stale mirror pick after shadow removal");
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
}

#[tokio::test(start_paused = true)]
async fn a_mirror_ask_with_an_open_breaker_target_sends_no_veto_and_counts_label_reads() {
    let mut peer = Peer::speaking(8, 4);
    peer.read_hello().await;
    let host = shadow_host(&peer);
    host.link.say_breaker_vetoes();
    trip(&host.workers[1]);

    let mut ask = pin!(host.engine.place_mirror_asked(
        &host.link,
        &host.objects,
        &host.request(),
        WireModes::HTTP,
        WAIT,
    ));
    assert!(poll(ask.as_mut()).is_pending());
    let sent = timeout(PATIENCE, peer.requests.next())
        .await
        .expect("mirror frame")
        .expect("frame");
    peer.answer_id(
        sent.request_id,
        host.link.term_floor(),
        pick_of(&[host.rows[1]]),
    );
    let asked = timeout(PATIENCE, ask).await.expect("answer");

    let reads_before = crate::tests::label_reads();
    let (placed, gave_up) = asked.place_saying_without_fallback(&host.request());
    let reads_after = crate::tests::label_reads();
    assert!(
        placed.is_err(),
        "open-breaker trial worker must not be sent"
    );
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert!(
        !host.link.vetoed(host.rows[1]),
        "mirror holds must not run breaker veto discovery"
    );
    assert_eq!(
        report(&mut peer).await,
        released(Reason::CommitFailed),
        "expected CommitFailed with no preceding GatewayVeto"
    );
    assert!(silent(&mut peer));
    assert!(
        reads_after > reads_before,
        "shadow_admits must count label reads through shared matcher"
    );
}
