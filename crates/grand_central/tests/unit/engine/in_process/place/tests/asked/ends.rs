//! Cases of the end a host tells its controller: of a request it placed,
//! of a pair's sides, of a worker with no row or a replaced object, and
//! of a decode its engine took by the two halves.

use super::*;

/// A request its host placed itself under a controller tells that
/// controller its end: one completion a side, with no dispatch ahead of
/// it, that names the controller's row of the worker that served and
/// states the outcome its host said. The frame goes under an id of the
/// host's own, bit 63 and never 0, one a placement: one of the engine's
/// count where the placement holds no lease, and its lease's where the
/// host's engine issued one, so a pair tells both its sides under it. The
/// placement owes each end until it is told. Each side is told once, and
/// an encode side never. A request placed while no session stands tells
/// and owes nothing. Neither does one asked while none stood, though a
/// session stands where it is placed and at its end.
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
        // The engine's count stands one past the id the placement took.
        let next = host.engine.own_id().0;
        let listed = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        let at = host.workers.iter().position(listed);
        placement.sent(Side::Single);
        placement.ended(Side::Encode, ok());
        assert!(silent(&mut peer), "no dispatch, and no encode side's end");
        placement.ended(Side::Single, Outcome::reported(status, class));
        // The first word the controller hears of it.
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

    // A pair under a lease: an encode request's placement always holds one.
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
    // The engine's count moved by the lease's one id: the tell took none.
    let ids = (first.lease_id, second.lease_id, after);
    assert_eq!(ids, (before + 1, before + 1, before + 2), "the lease's id");
    assert!(silent(&mut peer));

    // Asked while a session stood and placed while none does: nothing is
    // told or owed.
    let (_, asked) = host.asked(&mut peer, &host.request(), busy()).await;
    peer.end_session().await;
    let placement = asked.place(&host.request()).expect("a placement");
    assert!(host.decided_itself(&placement), "nothing is owed");

    // Asked while no session stood: nothing is told or owed, though a
    // session stands where it is placed and at its end.
    let asked = host.ask(&host.request()).await;
    drop(peer.redial(1));
    peer.read_hello().await;
    let mut placement = asked.place(&host.request()).expect("a placement");
    let owed = placement.owes_events();
    assert!(host.link.stands() && !owed, "asked while no session stood");
    placement.ended(Side::Single, ok());
    assert!(silent(&mut peer), "nothing is told");
}

/// The end of a worker the host's holder has no row for is told nobody:
/// its placement owes its controller nothing, and its host keeps no side
/// for it. Nothing is made for such a placement: no id of the engine's
/// count is drawn.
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

/// The end of an object the holder has laid another in the place of is
/// told nobody. A key's next life stands under the same address with a row
/// of its own, and a list lent before it still holds the old life's
/// object. Where the host's engine places that object, the row under its
/// address is the next life's: an end told under it would count on a
/// worker that never served the request. Such a placement owes its
/// controller nothing. The next life's own object tells under its row.
#[tokio::test(start_paused = true)]
async fn the_end_of_an_object_its_holder_replaced_is_told_nobody() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(1, &peer);
    let object = |row: WorkerId| {
        let id = host.objects.object(row).expect("the row's object");
        (host.objects.registry().get(&id).expect("it stands"), id)
    };
    // The key's next life: another row, and another object under the
    // address. The host's list still lends the first life's object.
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
    // As an engine holds the first life's object that picked it just
    // ahead of that write: ready, in the list it was lent.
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

    // A list that lends the next life's object: its end is told under its
    // own row.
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

/// A host that keeps a value with each send takes the placement apart, and
/// its sides tell. The placement owes its controller each end, so its host
/// keeps its sides. Under no lease and under a document that takes no end,
/// a side shares the placement with the handles on its end, and the outcome
/// a handle reported is told once the side and its handles are gone. A side
/// that ends with nothing reported tells nothing. A pair with no lease
/// tells both its sides, under one id. Every call a host makes on a side
/// answers as it answers a side that owes nothing: a send says no dispatch,
/// and a decode asked again is refused by name with nothing asked.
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

/// A decode the host's own engine takes again behind its prefill's answer
/// is told under its own row where the decode call's two halves took it:
/// the second half reads the row of the decode taken, which is not the
/// first decision's here. The placement's own call reads no row, and
/// nothing is told of the decode it took. The prefill's end is told as
/// before, and a first decision's decode that is sent as it stood is told
/// under its row. A host that keeps the placement's sides asks the two
/// halves of the pair's decode side: the decode it takes is told under its
/// own row too, by the outcome its side's handle reported.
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
                // The first decode takes no request now: the engine takes
                // the other one.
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

    // The road of a host that keeps the sides: the two halves of the
    // pair's decode side reach the same read of the row.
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

/// A decode the host's own engine takes by the two halves under another
/// routing key than the pair's first decision read is counted under that
/// key, as behind the engine's own call: the answer a host keeps hands its
/// guard back under it, where the decode stands and where it moves. Here
/// the first decision is made under a document that states no sessions
/// rule, and one that states a rule by a header comes in force behind the
/// prefill's send.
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
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk"}"#).expect("a sessions rule");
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

/// A decode the host's own engine takes by the two halves reads its first
/// decode without the request under the key its host's guard counts under,
/// as behind the engine's own call. Here the first decision is made under a
/// document that states no sessions rule, and the host's guard counts the
/// request under its route's own key. A document that states a rule by that
/// key's header under a cap of two comes in force behind the prefill's
/// send, and the session's first request runs on the same decode. The pin
/// holds one other request: the decode stands, and the guard keeps its key.
/// Read with the request itself, the pin would stand at its cap and the
/// decode would move.
#[tokio::test(start_paused = true)]
async fn a_decode_taken_by_the_two_halves_is_read_without_the_request_under_its_guards_key() {
    const KEY: &str = "talk-9";
    let talks = [("x-talk", KEY)];
    let mut peer = Peer::speaking(4, 2);
    peer.read_hello().await;
    // The decode is picked by the fewest requests: a load on the other
    // decode names the first.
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
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","inflight_cap":2}"#)
        .expect("a sessions rule");
    document.sessions.insert("sticky".to_owned(), rule);
    for binding in &mut document.bindings {
        binding.sessions = Some("sticky".to_owned());
    }
    let ruled = AppliedSpec::validate(&document).expect("the document validates");
    let applied = host.engine.apply(ruled);
    applied.expect("a number above the standing one");
    // The session's first request under the rule runs on the same decode.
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
