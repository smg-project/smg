use super::*;

#[tokio::test(start_paused = true)]
async fn a_request_its_host_placed_tells_its_controller_its_end() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    let busy = || Answer::Busy(proto::Busy::default());
    let ok = || Outcome::reported(200, TransportClass::Ok);
    let ends = [
        (TransportClass::Ok, Class::Ok, 200),
        (TransportClass::ServerError, Class::ServerError, 503),
    ];
    for (class, said, status) in ends {
        let (_, asked) = host.asked(&mut peer, &host.request(), busy()).await;
        let mut placement = asked.place(&host.request()).expect("a placement");
        assert!(host.decided_itself(&placement));
        let next = host.engine.own_id().0;
        let listed = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        let at = host.workers.iter().position(listed);
        placement.sent(Side::Single);
        placement.ended(Side::Encode, ok());
        assert!(silent(&mut peer), "no dispatch, and no encode side's end");
        placement.ended(Side::Single, Outcome::reported(status, class));
        let told = told_of(report(&mut peer).await);
        assert_eq!(told.served, host.rows[at.expect("a listed worker")].0);
        let stated = (told.side, told.class, told.status);
        let single = i32::from(proto::Side::Single);
        assert_eq!(stated, (single, i32::from(said), u32::from(status)));
        assert_eq!(told.lease_id, next - 1, "one of the engine's count");
        assert_eq!(told.lease_id >> 63, 1, "an id of the host's own");
        assert!(!placement.owes_events(), "its end is told");
        placement.ended(Side::Single, ok());
        assert!(silent(&mut peer), "a side is told once");
    }

    let pair = PairHost::of(encoding(), 2, 2, &peer);
    let keys = [Identity::NONE];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let three = EncodeLists::of(
        pair.lists(&Open),
        pair.encoders.lent(),
        &[HANDS; 2],
        &[1, 1],
    );
    let stated = PlaceRequest {
        request_id: Some(ID),
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let before = pair.host.engine.own_id().0;
    let (_, asked) = pair
        .host
        .asked_beside(&mut peer, &stated, busy(), None)
        .await;
    let mut placement = asked.place(&stated).expect("the host's own placement");
    let after = pair.host.engine.own_id().0;
    let named = placement.encoders.workers().len();
    assert_eq!(named, 1, "the item's encoder stays named beside the tell");
    let decode = placement.decode.clone().expect("a pair's decode");
    let prefill = (0..2).find(|&at| Arc::ptr_eq(pair.workers(at).0, &placement.worker));
    let decode = (0..2).find(|&at| Arc::ptr_eq(pair.workers(at).1, &decode));
    let rows = (
        pair.rows(prefill.expect("a listed prefill")).0,
        pair.rows(decode.expect("a listed decode")).1,
    );
    placement.ended(Side::Prefill, ok());
    placement.ended(Side::Decode, ok());
    let first = told_of(report(&mut peer).await);
    let second = told_of(report(&mut peer).await);
    assert_eq!((first.served, second.served), (rows.0 .0, rows.1 .0));
    let sides = (
        i32::from(proto::Side::Prefill),
        i32::from(proto::Side::Decode),
    );
    assert_eq!((first.side, second.side), sides);
    let ids = (first.lease_id, second.lease_id, after);
    assert_eq!(ids, (before + 1, before + 1, before + 2), "the lease's id");
    assert!(silent(&mut peer));

    let (_, asked) = host.asked(&mut peer, &host.request(), busy()).await;
    peer.end_session().await;
    let placement = asked.place(&host.request()).expect("a placement");
    assert!(host.decided_itself(&placement), "nothing is owed");

    let asked = host.ask(&host.request()).await;
    drop(peer.redial(1));
    peer.read_hello().await;
    let mut placement = asked.place(&host.request()).expect("a placement");
    let owed = placement.owes_events();
    assert!(host.link.stands() && !owed, "asked while no session stood");
    placement.ended(Side::Single, ok());
    assert!(silent(&mut peer), "nothing is told");
}

#[tokio::test(start_paused = true)]
async fn the_end_of_a_worker_with_no_row_is_told_nobody() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(1, &peer);
    let stranger = ready_worker("http://stranger:8000", MODEL);
    let strangers = PublishedList::new([stranger].into());
    let request = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(strangers.lent()))
    };
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked(&mut peer, &request, busy).await;
    let before = host.engine.own_id().0;
    let mut placement = asked.place(&request).expect("a placement");
    assert_eq!(host.engine.own_id().0, before + 1, "no id is drawn");
    assert!(!placement.owes_events(), "no row names the worker");
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert!(silent(&mut peer), "no row names the worker");
}

#[tokio::test(start_paused = true)]
async fn the_end_of_an_object_its_holder_replaced_is_told_nobody() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(1, &peer);
    let object = |row: WorkerId| {
        let id = host.objects.object(row).expect("the row's object");
        (host.objects.registry().get(&id).expect("it stands"), id)
    };
    let (first, id) = object(host.rows[0]);
    let stood = host.objects.row_of(&id).expect("the first life's row");
    let next = WorkerFacts {
        incarnation: 2,
        ..stood.facts
    };
    let written = host.objects.upsert(&host.store, next, Registrant::Control);
    let row = written.expect("the store takes the write").id();
    let (second, _) = object(row);
    assert!(row != host.rows[0] && !Arc::ptr_eq(&first, &second));
    assert_eq!(first.url(), second.url(), "one address");
    // Keep the old object ready to model a pick just before replacement.
    first.set_status(WorkerStatus::Ready);
    second.set_status(WorkerStatus::Ready);
    let busy = || Answer::Busy(proto::Busy::default());
    let failed = || Outcome::reported(503, TransportClass::ServerError);
    let (_, asked) = host.asked(&mut peer, &host.request(), busy()).await;
    let mut placement = asked.place(&host.request()).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &first), "the list's object");
    assert!(!placement.owes_events(), "no row is the old object's");
    placement.ended(Side::Single, failed());
    assert!(silent(&mut peer), "the next life's row is told nothing");

    let standing = PublishedList::new([second].into());
    let request = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(standing.lent()))
    };
    let (_, asked) = host.asked(&mut peer, &request, busy()).await;
    let mut placement = asked.place(&request).expect("a placement");
    placement.ended(Side::Single, failed());
    assert_eq!(told_of(report(&mut peer).await).served, row.0);
}

#[tokio::test(start_paused = true)]
async fn the_sides_of_a_request_its_host_placed_tell_its_end() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    let busy = || Answer::Busy(proto::Busy::default());
    let failed = || Outcome::reported(503, TransportClass::ServerError);
    for reported in [true, false] {
        let (_, asked) = host.asked(&mut peer, &host.request(), busy()).await;
        let placement = asked.place(&host.request()).expect("a placement");
        assert!(host.decided_itself(&placement), "its host keeps the side");
        let listed = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        let at = host.workers.iter().position(listed);
        let (mut side, _) = placement.kept().sides();
        side.sent();
        let end = side.side_end();
        assert!(!end.is_empty(), "a handle that reports");
        if reported {
            end.reported(failed());
        }
        drop(side);
        assert!(silent(&mut peer), "a handle on the end stands");
        drop(end);
        if reported {
            let told = told_of(report(&mut peer).await);
            let stated = (told.served, told.side, told.status);
            let row = host.rows[at.expect("a listed worker")].0;
            assert_eq!(stated, (row, i32::from(proto::Side::Single), 503));
        }
        assert!(silent(&mut peer), "one tell, and none with no outcome");
    }

    let pair = PairHost::of(paired(), 2, 0, &peer);
    let request = PairHost::request(ID, pair.lists(&Open));
    let (_, asked) = pair.host.asked(&mut peer, &request, busy()).await;
    let placement = asked.place(&request).expect("the host's own placement");
    assert!(pair.host.link.stands() && placement.owes_events());
    let decode = placement.decode.clone().expect("a pair's decode");
    let prefill = (0..2).find(|&at| Arc::ptr_eq(pair.workers(at).0, &placement.worker));
    let decode = (0..2).find(|&at| Arc::ptr_eq(pair.workers(at).1, &decode));
    let rows = (
        pair.rows(prefill.expect("a listed prefill")).0,
        pair.rows(decode.expect("a listed decode")).1,
    );
    let (mut prefill, decode) = placement.kept().sides();
    let mut decode = decode.expect("a pair's decode side");
    assert_eq!((prefill.profile(), decode.profile()), ("prefill", "decode"));
    prefill.sent();
    decode.sent();
    let unchosen = Some(out_of_turn(DecodeRefused::NotChosen));
    assert!(!decode.decode_chosen() && !prefill.decode_chosen());
    assert_eq!(decode.decode_again(&request).err(), unchosen);
    let ask = decode.decode_asked(&pair.host.objects, &request, WAIT);
    let unasked = timeout(PATIENCE, ask).await.expect("nothing is asked");
    assert_eq!(decode.decode_placed(unasked, &request).err(), unchosen);
    assert!(silent(&mut peer), "no dispatch, and no ask");
    let ends = (prefill.side_end(), decode.side_end());
    assert!(
        !ends.0.is_empty() && !ends.1.is_empty(),
        "handles that report"
    );
    ends.0.reported(failed());
    ends.1.reported(Outcome::reported(200, TransportClass::Ok));
    drop((prefill, ends.0));
    let first = told_of(report(&mut peer).await);
    drop((decode, ends.1));
    let second = told_of(report(&mut peer).await);
    assert_eq!((first.served, first.status), (rows.0 .0, 503));
    assert_eq!((second.served, second.status), (rows.1 .0, 200));
    let sides = (
        i32::from(proto::Side::Prefill),
        i32::from(proto::Side::Decode),
    );
    assert_eq!((first.side, second.side), sides);
    assert_eq!(first.lease_id, second.lease_id, "one id a placement");
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn a_decode_its_hosts_engine_took_by_the_two_halves_is_told_under_its_row() {
    let ok = || Outcome::reported(200, TransportClass::Ok);
    for road in ["its own call", "two halves", "the first decode"] {
        let mut peer = Peer::speaking(4, 2);
        peer.read_hello().await;
        let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
        let (host, request) = (&pair.host, again(&pair));
        let busy = Answer::Busy(proto::Busy::default());
        let (_, asked) = host.asked(&mut peer, &request, busy).await;
        let mut placement = asked.place(&request).expect("the host's own placement");
        assert!(placement.decode_chosen(), "a decode that stands chosen");
        let first = placement
            .decode
            .clone()
            .expect("the first decision's decode");
        placement.sent(Side::Prefill);
        match road {
            "its own call" => placement.decode_again(&request).expect("a decode"),
            "two halves" => {
                trip(&first);
                let ask = placement.decode_asked(&host.objects, &request, WAIT);
                let unasked = timeout(PATIENCE, ask).await.expect("nothing is asked");
                let taken = placement.decode_placed(unasked, &request);
                taken.expect("the engine's own decode");
            }
            _ => {}
        }
        let sent = placement.decode.clone().expect("the decode it goes to");
        placement.sent(Side::Decode);
        placement.ended(Side::Prefill, ok());
        placement.ended(Side::Decode, ok());
        let prefill = told_of(report(&mut peer).await);
        assert_eq!(prefill.side, i32::from(proto::Side::Prefill), "{road}");
        if road != "its own call" {
            let stood = Arc::ptr_eq(&sent, &first);
            assert_eq!(stood, road == "the first decode", "{road}");
            let at = (0..2).find(|&at| Arc::ptr_eq(pair.workers(at).1, &sent));
            let row = pair.rows(at.expect("a listed decode")).1;
            let told = told_of(report(&mut peer).await);
            let stated = (told.served, told.side, told.lease_id);
            let decode = i32::from(proto::Side::Decode);
            assert_eq!(stated, (row.0, decode, prefill.lease_id), "{road}");
        }
        assert!(silent(&mut peer), "{road}");
        assert!(!placement.owes_events(), "{road}");
    }

    let mut peer = Peer::speaking(4, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked(&mut peer, &request, busy).await;
    let placement = asked.place(&request).expect("the host's own placement");
    let first = placement
        .decode
        .clone()
        .expect("the first decision's decode");
    let (mut prefill, decode) = placement.kept().sides();
    let mut decode = decode.expect("a pair's decode side");
    prefill.sent();
    trip(&first);
    let ask = decode.decode_asked(&host.objects, &request, WAIT);
    let unasked = timeout(PATIENCE, ask).await.expect("nothing is asked");
    let taken = decode.decode_placed(unasked, &request);
    let taken = taken.expect("the engine's own decode");
    assert!(!Arc::ptr_eq(&taken, &first), "another decode is taken");
    decode.sent();
    let ends = (prefill.side_end(), decode.side_end());
    ends.0.reported(ok());
    ends.1.reported(ok());
    drop((prefill, ends.0));
    let told_first = told_of(report(&mut peer).await);
    drop((decode, ends.1));
    let told = told_of(report(&mut peer).await);
    let at = (0..2).find(|&at| Arc::ptr_eq(pair.workers(at).1, &taken));
    let row = pair.rows(at.expect("a listed decode")).1;
    let sides = (
        i32::from(proto::Side::Prefill),
        i32::from(proto::Side::Decode),
    );
    assert_eq!((told_first.side, told.side), sides, "its sides");
    let stated = (told.served, told.lease_id);
    assert_eq!(stated, (row.0, told_first.lease_id), "its sides");
    assert!(silent(&mut peer), "its sides");
}

#[tokio::test(start_paused = true)]
async fn an_answers_guard_follows_the_key_its_hosts_engine_read_by_the_two_halves() {
    const KEY: &str = "talk-9";
    let talks = [("x-talk", KEY)];
    let mut peer = Peer::speaking(4, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let host = &pair.host;
    let request = PlaceRequest {
        headers: &talks,
        ..again(&pair)
    };
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked(&mut peer, &request, busy).await;
    let placement = asked.place(&request).expect("the host's own placement");
    let answers = PlacedPair::by_engine(placement, Stated::nothing()).expect("two answers");
    let _prefill = answers.prefill.guard(None);
    let ahead = answers.decode.ahead(None);
    let keyed = || -> usize {
        let count = |at| pair.workers(at).1.routing_key_inflight(KEY);
        (0..2).map(count).sum()
    };
    assert_eq!(keyed(), 0, "the first decision read no key");

    let mut ruled = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    ruled.generation = 2;
    ruled.plans.pd_pair.decode = DecodePick::AfterPrefill;
    ruled.view.headers = vec!["x-talk".to_owned()];
    ruled.view.routing_key =
        Some(serde_json::from_str(r#"{"sources":[{"header":"x-talk"}]}"#).expect("a routing key"));
    let rule = serde_json::from_str("{}").expect("a sessions rule");
    ruled.sessions.insert("sticky".to_owned(), rule);
    for binding in &mut ruled.bindings {
        binding.sessions = Some("sticky".to_owned());
    }
    let ruled = AppliedSpec::validate(&ruled).expect("the document validates");
    let applied = host.engine.apply(ruled);
    applied.expect("a number above the standing one");

    let ask = answers
        .decode
        .decode_asked(|side, _| side.decode_asked(&host.objects, &request, WAIT));
    let ask = ask.expect("a call is owed");
    let unasked = timeout(PATIENCE, ask).await.expect("nothing is asked");
    let (moved, guard) = answers.decode.decode_placed(ahead, |side, _, _| {
        side.decode_placed(unasked, &request).ok()
    });
    let taken = moved.as_ref().unwrap_or(&answers.decode).worker();
    assert!(guard.counts(taken), "the guard is on the decode taken");
    let counted = (taken.routing_key_inflight(KEY), keyed());
    assert_eq!(counted, (1, 1), "under the key the engine read");
}

#[tokio::test(start_paused = true)]
async fn a_decode_taken_by_the_two_halves_is_read_without_the_request_under_its_guards_key() {
    const KEY: &str = "talk-9";
    let talks = [("x-talk", KEY)];
    let mut peer = Peer::speaking(4, 2);
    peer.read_hello().await;
    // Load on the other decode steers both initial picks to the same worker.
    let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let pair = PairHost::of(engine_of(&document), 2, 0, &peer).paired_with_all();
    let host = &pair.host;
    let (held, other) = (pair.workers(0).1, pair.workers(1).1);
    let request = PlaceRequest {
        headers: &talks,
        ..again(&pair)
    };
    let busy = Answer::Busy(proto::Busy::default());
    (0..2).for_each(|_| other.increment_load());
    let (_, asked) = host.asked(&mut peer, &request, busy).await;
    let placement = asked.place(&request).expect("the host's own placement");
    let answers = PlacedPair::by_engine(placement, Stated::nothing()).expect("two answers");
    assert!(
        Arc::ptr_eq(answers.decode.worker(), held),
        "the first decode"
    );
    let _prefill = answers.prefill.guard(None);
    let ahead = answers.decode.ahead(Some(KEY));
    assert_eq!(held.routing_key_inflight(KEY), 1, "under the route's key");

    document.generation = 2;
    document.view.headers = vec!["x-talk".to_owned()];
    document.view.routing_key =
        Some(serde_json::from_str(r#"{"sources":[{"header":"x-talk"}]}"#).expect("a routing key"));
    // Counting this request against its own pin would reach the cap of two and move the decode.
    let rule = serde_json::from_str(r#"{"inflight_cap":2}"#).expect("a sessions rule");
    document.sessions.insert("sticky".to_owned(), rule);
    for binding in &mut document.bindings {
        binding.sessions = Some("sticky".to_owned());
    }
    let ruled = AppliedSpec::validate(&document).expect("the document validates");
    let applied = host.engine.apply(ruled);
    applied.expect("a number above the standing one");
    let first = PlaceRequest {
        headers: &talks,
        ..PairHost::request("\u{2}", pair.lists(&Open))
    };
    let session = host.engine.place(&first).expect("the session's first");
    (0..2).for_each(|_| other.decrement_load());
    let session = PlacedPair::by_engine(session, Stated::nothing()).expect("two answers");
    assert!(
        Arc::ptr_eq(session.decode.worker(), held),
        "the pin's decode"
    );
    let _guards = (session.prefill.guard(None), session.decode.guard(None));
    assert_eq!(held.routing_key_inflight(KEY), 2, "the session's two");

    let mut called = PlaceRequest {
        headers: &talks,
        ..again(&pair)
    };
    called.counted_on_decode = true;
    let ask = answers
        .decode
        .decode_asked(|side, _| side.decode_asked(&host.objects, &called, WAIT));
    let ask = ask.expect("a call is owed");
    let unasked = timeout(PATIENCE, ask).await.expect("nothing is asked");
    let (moved, guard) = answers.decode.decode_placed(ahead, |side, _, _| {
        side.decode_placed(unasked, &called).ok()
    });
    assert!(moved.is_none() && guard.counts(held), "the pin had room");
    let counted = [held, other].map(|decode| decode.routing_key_inflight(KEY));
    assert_eq!(counted, [2, 0], "the key's count stands");
}

#[tokio::test(start_paused = true)]
async fn a_shared_pair_rejects_stale_session_dispatch_without_consuming_either_side() {
    use crate::tracking::SessionGone;

    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let session = peer.link.session().expect("open session");
    let pair = PairHost::new(3, &peer);
    let request = PairHost::request(ID, pair.lists(&Open));
    let told = pairs_of(&[pair.rows(1), pair.rows(0)]);
    let (_, asked) = pair.host.asked(&mut peer, &request, told).await;
    let placement = asked.place(&request).expect("a placement");
    let answers = PlacedPair::by_engine(placement, Stated::nothing()).expect("two answers");
    let pre_ahead = answers.prefill.ahead(None);
    let dec_ahead = answers.decode.ahead(None);
    let stale = session.wrapping_add(1);

    let pre_ahead = match answers.prefill.try_sent_on_session(pre_ahead, stale) {
        Err((guard, gone)) => {
            assert_eq!(gone, SessionGone::Changed);
            guard
        }
        Ok(_) => panic!("stale prefill session must be rejected"),
    };
    let dec_ahead = match answers.decode.try_sent_on_session(dec_ahead, stale) {
        Err((guard, gone)) => {
            assert_eq!(gone, SessionGone::Changed);
            guard
        }
        Ok(_) => panic!("stale decode session must be rejected"),
    };
    assert!(answers.prefill.keeps_side() && answers.decode.keeps_side());
    assert!(silent(&mut peer), "no dispatch queued on stale session");

    let Ok(_pre_guard) = answers.prefill.try_sent_on_session(pre_ahead, session) else {
        panic!("matching prefill session must succeed");
    };
    let Ok(_dec_guard) = answers.decode.try_sent_on_session(dec_ahead, session) else {
        panic!("matching decode session must succeed");
    };
    let sides = [report(&mut peer).await, report(&mut peer).await].map(|frame| match frame {
        Frame::Dispatched(sent) => sent.side,
        other => panic!("expected Dispatched frame, got {other:?}"),
    });
    assert_eq!(
        sides,
        [
            i32::from(proto::Side::Prefill),
            i32::from(proto::Side::Decode),
        ]
    );
}

#[tokio::test(start_paused = true)]
async fn full_report_queue_teardown_wakes_reentrant_placed_reader_without_deadlock() {
    use std::{
        future::Future as _,
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        },
        task::{Context, Wake, Waker},
    };

    use crate::{
        service::client::FRAME_QUEUE,
        tracking::{Placed, SessionGone},
    };

    struct InspectOnWake {
        placed: Arc<Placed>,
        woke: AtomicBool,
        saw_deadline: AtomicBool,
    }

    impl Wake for InspectOnWake {
        fn wake(self: Arc<Self>) {
            self.woke.store(true, Ordering::SeqCst);
            self.saw_deadline
                .store(self.placed.dispatch_deadline().is_some(), Ordering::SeqCst);
        }
    }

    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let session = peer.link.session().expect("open session");
    let host = Host::new(1, &peer);
    let request = host.request();
    let (_, asked) = host
        .asked(&mut peer, &request, pick_of(&[host.rows[0]]))
        .await;
    let placement = asked.place(&request).expect("controller pick");
    let placed = Arc::new(Placed::try_from(placement).expect("single placed"));
    let ahead = placed.ahead(None);

    let inspector = Arc::new(InspectOnWake {
        placed: Arc::clone(&placed),
        woke: AtomicBool::new(false),
        saw_deadline: AtomicBool::new(false),
    });
    let waker = Waker::from(Arc::clone(&inspector));
    let mut cx = Context::from_waker(&waker);
    let mut closed = Box::pin(peer.link.closed());
    assert!(closed.as_mut().poll(&mut cx).is_pending());

    let filler = Frame::Released(proto::Released::default());
    for _ in 0..FRAME_QUEUE {
        peer.link.queue_frame(filler.clone());
    }
    assert_eq!(
        peer.link.session(),
        Some(session),
        "the filler leaves the session open"
    );
    assert!(
        !inspector.woke.load(Ordering::SeqCst),
        "only the pinned send closes the session"
    );

    let Err((_ahead, gone)) = placed.try_sent_on_session(ahead, session) else {
        panic!("full report queue must reject pinned send");
    };
    assert_eq!(gone, SessionGone::Closed);
    assert!(inspector.woke.load(Ordering::SeqCst), "closed waker ran");
    assert!(
        inspector.saw_deadline.load(Ordering::SeqCst),
        "reentrant dispatch_deadline must succeed and still see Unsent"
    );
    assert!(placed.keeps_side(), "failed send must not expose Sent");
}

#[tokio::test(start_paused = true)]
async fn paired_decode_send_flushing_held_prefill_on_full_queue_does_not_deadlock() {
    use std::{
        future::Future as _,
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        },
        task::{Context, Wake, Waker},
    };

    use crate::{service::client::FRAME_QUEUE, tracking::Placed};

    struct ReenterDecodeOnWake {
        decode: Arc<Placed>,
        woke: AtomicBool,
    }

    impl Wake for ReenterDecodeOnWake {
        fn wake(self: Arc<Self>) {
            self.woke.store(true, Ordering::SeqCst);
            let _ = self.decode.dispatch_deadline();
        }
    }

    for with_outcome in [false, true] {
        let mut peer = Peer::speaking(4, 2);
        peer.read_hello().await;
        let session = peer.link.session().expect("open session");
        let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
        document.generation = 1;
        document.plans.pd_pair.decode = DecodePick::AfterPrefill;
        let pair = PairHost::of(engine_of(&document), 2, 0, &peer).paired_with_all();
        let request = again(&pair);
        let told = pairs_under(&[pair.rows(1), pair.rows(0)], &[proto::Side::Prefill]);
        let (_, asked) = pair.host.asked(&mut peer, &request, told).await;
        let placement = asked.place(&request).expect("controller pair placement");
        let answers = PlacedPair::by_engine(placement, Stated::nothing()).expect("two answers");

        // Finish prefill while decode is still `Later` so the pair holds the prefill end for decode.
        if with_outcome {
            let pre_guard = answers.prefill.guard_keeping_end(None);
            let _ = report(&mut peer).await;
            answers.prefill.ended(200, || true);
            drop(pre_guard);
        } else {
            let pre_guard = answers.prefill.guard(None);
            let _ = report(&mut peer).await;
            drop(pre_guard);
        }
        drop(answers.prefill);
        assert!(silent(&mut peer), "prefill end is held until decode sends");

        let decode = Arc::new(answers.decode);
        let dec_ahead = decode.ahead(None);
        let inspector = Arc::new(ReenterDecodeOnWake {
            decode: Arc::clone(&decode),
            woke: AtomicBool::new(false),
        });
        let waker = Waker::from(Arc::clone(&inspector));
        let mut cx = Context::from_waker(&waker);
        let mut closed = Box::pin(peer.link.closed());
        assert!(closed.as_mut().poll(&mut cx).is_pending());

        let filler = Frame::Released(proto::Released::default());
        for _ in 0..(FRAME_QUEUE - 1) {
            peer.link.queue_frame(filler.clone());
        }
        assert_eq!(
            peer.link.session(),
            Some(session),
            "leaving one slot open keeps the session standing"
        );
        assert!(
            !inspector.woke.load(Ordering::SeqCst),
            "only the flushed held prefill completion overflows the queue"
        );

        // Decode's Dispatched fills slot `FRAME_QUEUE`; flushing the held prefill overflows the
        // queue after `self.side` is unlocked.
        let Ok(_dec_guard) = decode.try_sent_on_session(dec_ahead, session) else {
            panic!("decode dispatch taking the last queue slot must succeed");
        };
        assert!(
            inspector.woke.load(Ordering::SeqCst),
            "closed waker ran (with_outcome={with_outcome})"
        );
        assert!(peer.link.session().is_none(), "overflow closed the session");
    }
}

#[tokio::test(start_paused = true)]
async fn paired_decode_send_retiring_preemption_mark_on_nonfull_queue_does_not_deadlock() {
    use std::{
        future::Future as _,
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        },
        task::{Context, Wake, Waker},
    };

    use serde_json::json;

    use crate::{document::spec::Admission, tracking::Placed};

    struct DropReenterDecode {
        decode: Arc<Placed>,
        dropped: Arc<AtomicBool>,
    }

    impl Wake for DropReenterDecode {
        fn wake(self: Arc<Self>) {
            let _ = self.decode.dispatch_deadline();
        }
    }

    impl Drop for DropReenterDecode {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
            let _ = self.decode.dispatch_deadline();
        }
    }

    let mut peer = Peer::speaking(4, 2);
    peer.read_hello().await;
    let session = peer.link.session().expect("open session");
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": {
            "prefill": [{ "limit": 64, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 64, "metrics": [{ "name": "sent.requests" }] }],
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "size": 8,
            "queues": [
                { "priority": 100, "size": 8, "timeout_ms": 1000, "can_preempt": true },
                { "priority": 0, "size": 8, "timeout_ms": 1000, "preemptible": "before_first_byte" },
            ],
        },
    }))
    .expect("admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    document.generation = 1;
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid spec");
    let pair = PairHost::of(InProcess::new(applied), 2, 0, &peer).paired_with_all();
    let request = again(&pair);
    let told = pairs_under(&[pair.rows(1), pair.rows(0)], &[proto::Side::Prefill]);
    let (_, asked) = pair.host.asked(&mut peer, &request, told).await;
    let (placed, wait) = pair.host.engine.preemptible(|| asked.place(&request));
    let placement = placed.expect("controller pair placement");
    let wait = wait.expect("preemptible pair wait");
    let answers = PlacedPair::by_engine(placement, Stated::nothing()).expect("two answers");

    let pre_guard = answers.prefill.guard_keeping_end(None);
    let _ = report(&mut peer).await;
    answers.prefill.ended(200, || true);
    drop(pre_guard);
    drop(answers.prefill);
    assert!(silent(&mut peer), "prefill end is held until decode sends");

    let decode = Arc::new(answers.decode);
    // Timeout a decode_asked attempt so `DecisionGuard::out()` skips decode dispatch on send.
    let ask = decode
        .decode_asked(|side, _| side.decode_asked(&pair.host.objects, &request, Duration::ZERO))
        .expect("decode ask starts");
    drop(ask);

    let dropped = Arc::new(AtomicBool::new(false));
    {
        let waker = Waker::from(Arc::new(DropReenterDecode {
            decode: Arc::clone(&decode),
            dropped: Arc::clone(&dropped),
        }));
        let mut cx = Context::from_waker(&waker);
        let mut preempted = Box::pin(wait.preempted());
        assert!(preempted.as_mut().poll(&mut cx).is_pending());
        drop(preempted);
        drop(wait);
    }
    assert!(
        !dropped.load(Ordering::SeqCst),
        "mark still holds the waker until held prefill retires the lease"
    );

    let dec_ahead = decode.ahead(None);
    let Ok(_dec_guard) = decode.try_sent_on_session(dec_ahead, session) else {
        panic!("decode send on open non-full queue must succeed");
    };
    assert!(
        dropped.load(Ordering::SeqCst),
        "retiring preemption mark must drop its waker after unlocking decode side"
    );
}

#[tokio::test(start_paused = true)]
async fn local_paired_decode_send_flushing_held_prefill_wakes_queued_ticket_without_deadlock() {
    use std::{
        future::Future as _,
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        },
        task::{Context, Wake, Waker},
    };

    use serde_json::json;

    use crate::{document::spec::Admission, tracking::Placed};

    struct ReenterDecodeOnWake {
        decode: Arc<Placed>,
        woke: AtomicBool,
    }

    impl Wake for ReenterDecodeOnWake {
        fn wake(self: Arc<Self>) {
            self.woke.store(true, Ordering::SeqCst);
            let _ = self.decode.dispatch_deadline();
        }
    }

    let mut peer = Peer::speaking(4, 2);
    peer.read_hello().await;
    let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": {
            "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": 0, "size": 1, "timeout_ms": 1000 }],
        },
    }))
    .expect("admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    document.generation = 1;
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid spec");
    let pair = PairHost::of(InProcess::new(applied), 1, 0, &peer).paired_with_all();
    let request = again(&pair);

    let placement = pair.host.engine.place(&request).expect("local pair 1");
    let answers = PlacedPair::by_engine(placement, Stated::nothing()).expect("two answers");
    // Drop unsent prefill so its release is held until decode sends, keeping the admission slot.
    drop(answers.prefill);

    let Err(Unplaced::Held(ticket)) = pair.host.engine.place(&request) else {
        panic!("second request must wait on the single prefill admission slot");
    };

    let decode = Arc::new(answers.decode);
    let dec_ahead = decode.ahead(None);
    let inspector = Arc::new(ReenterDecodeOnWake {
        decode: Arc::clone(&decode),
        woke: AtomicBool::new(false),
    });
    let waker = Waker::from(Arc::clone(&inspector));
    let mut cx = Context::from_waker(&waker);
    let mut turn = Box::pin(pair.host.engine.turn(ticket));
    assert!(turn.as_mut().poll(&mut cx).is_pending());
    assert!(!inspector.woke.load(Ordering::SeqCst));

    let Ok(_dec_guard) = decode.try_sent_on_session(dec_ahead, 1) else {
        panic!("local decode send must succeed");
    };
    assert!(
        inspector.woke.load(Ordering::SeqCst),
        "flushed local prefill release must wake queued ticket after unlocking decode side"
    );
}
