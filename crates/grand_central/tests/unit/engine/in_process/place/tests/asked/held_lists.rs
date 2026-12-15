//! One runtime field covers both sides of a pair and, only for keyed items, the encoders. A later
//! decode checks only its own list.
//! If all checked lists lack facts, send the original demand. Otherwise every list must supply the
//! same controller number for the held workers. A mismatch or missing number skips the ask without
//! an unavailable cause.

use super::*;

/// Supply [`held_host`] triples for `sides` prefills, then `sides` decodes, then encoders. The
/// lists use the host's runtime numbers.
pub(super) fn held_pair(
    engine: InProcess,
    peer: &Peer,
    sides: usize,
    rows: &[(u32, u32, u32)],
) -> PairHost {
    let host = Host::stating(engine, rows.len(), peer, |at, facts| {
        (facts.wire_number, facts.demand_facts.runtime) = (rows[at].0, rows[at].1);
    });
    let own: Vec<u32> = rows.iter().map(|&(_, _, own)| own).collect();
    let list = |from: usize, to: usize| {
        let workers: Arc<[Arc<dyn Worker>]> = host.workers[from..to].iter().cloned().collect();
        numbered(&workers, &own[from..to])
    };
    let pairs: Vec<[u32; 1]> = (0..).take(sides).map(|place| [place]).collect();
    PairHost {
        sides,
        prefills: list(0, sides),
        decodes: list(sides, 2 * sides),
        encoders: list(2 * sides, rows.len()),
        classes: PartnerClasses::number(sides, pairs.iter().map(|own| &own[..])),
        host,
    }
}

fn unstated(list: &PublishedList) -> PublishedList {
    PublishedList::new(list.lent().workers.iter().cloned().collect())
}

fn held(to: u32) -> Demands {
    Demands {
        runtime: to,
        ..Demands::default()
    }
}

/// Use a one-byte `id` and the host's runtime number for `to`.
pub(super) fn pair_held<'a>(id: &'a str, lists: PairLists<'a>, to: u32) -> PlaceRequest<'a> {
    PlaceRequest {
        demands: held(to),
        ..PairHost::request(id, lists)
    }
}

/// As for [`pair_held`], use a one-byte `id` and the host's runtime number.
fn encode_held<'a>(
    id: &'a str,
    lists: EncodeLists<'a>,
    items: Option<EncodeItems<'a>>,
    to: u32,
) -> PlaceRequest<'a> {
    PlaceRequest {
        request_id: Some(id),
        encode: items,
        demands: held(to),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
    }
}

#[tokio::test(start_paused = true)]
async fn a_held_pair_is_asked_by_the_one_number_its_controller_reads_every_list_by() {
    let mut peer = Peer::speaking(9, 3);
    peer.read_hello().await;
    let (on, off) = ((TOLD, 0, 5), (TOLD_OTHER, 0, 9));
    let pair = held_pair(
        preset("round_robin"),
        &peer,
        2,
        &[on, off, on, off, on, off],
    );
    let host = &pair.host;
    let lists = pair.lists(&Open);
    let framed = |peer: &mut Peer, request: &PlaceRequest<'_>| demanded(host.frame(peer, request));
    assert_eq!(framed(&mut peer, &pair_held("a", lists, 5)), TOLD);
    assert_eq!(framed(&mut peer, &pair_held("b", lists, 9)), TOLD_OTHER);
    assert_eq!(framed(&mut peer, &pair_held("c", lists, 0)), 0);
    let (prefills, decodes) = (unstated(&pair.prefills), unstated(&pair.decodes));
    let bare = PairLists::of(prefills.lent(), decodes.lent(), &pair.classes, &Open);
    assert_eq!(framed(&mut peer, &pair_held("d", bare, 5)), 5);

    let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
    let keys = [Identity::NONE];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let with_items = encode_held("e", three, Some(items), 5);
    let sent = host.frame(&mut peer, &with_items);
    assert!(sent.encode.is_some(), "an encode request's frame");
    assert_eq!(demanded(sent), TOLD);
    assert_eq!(
        framed(&mut peer, &encode_held("f", three, None, 9)),
        TOLD_OTHER
    );

    // A runtime stated at registration takes precedence over the wire number here.
    let (on, off) = ((TOLD, 7, 5), (TOLD_OTHER, 8, 9));
    let pair = held_pair(preset("round_robin"), &peer, 2, &[on, off, on, off]);
    let request = pair_held("g", pair.lists(&Open), 5);
    assert_eq!(demanded(pair.host.frame(&mut peer, &request)), 7);
}

#[tokio::test(start_paused = true)]
async fn a_held_pair_its_controller_reads_by_no_one_number_is_not_asked() {
    let mut peer = Peer::speaking(4, 3);
    peer.read_hello().await;
    let off = (TOLD_OTHER, 0, 9);
    let cases = [
        (
            "a number a side",
            [(TOLD, 0, 5), off, (TOLD_OTHER, 0, 5), off],
        ),
        ("a side told none", [(TOLD, 0, 5), off, (0, 0, 5), off]),
    ];
    for (case, rows) in cases {
        let pair = held_pair(paired(), &peer, 2, &rows);
        let request = pair_held(ID, pair.lists(&Open), 5);
        let asked = pair.host.ask(&request).await;
        assert!(asked.unavailable().is_none(), "{case}: no cause");
        assert!(poll(pin!(peer.requests.next())).is_pending(), "{case}");
        let placement = asked.place(&request).expect("the host's own placement");
        let (prefill, decode) = pair.workers(0);
        assert!(Arc::ptr_eq(&placement.worker, prefill), "{case}");
        let placed = placement.decode.as_ref().expect("a pair's decode");
        assert!(Arc::ptr_eq(placed, decode), "{case}");
        assert_ne!(placement.profile, "controller", "{case}: the host's own");
    }

    let on = (TOLD, 0, 5);
    let pair = held_pair(preset("round_robin"), &peer, 2, &[on, off, on, off]);
    let decodes = unstated(&pair.decodes);
    let mixed = PairLists::of(pair.prefills.lent(), decodes.lent(), &pair.classes, &Open);
    let asked = pair.host.ask(&pair_held(ID, mixed, 5)).await;
    assert!(asked.unavailable().is_none(), "one side states nothing");
    assert!(poll(pin!(peer.requests.next())).is_pending());
    drop(asked);

    let pair = held_pair(
        preset("round_robin"),
        &peer,
        1,
        &[on, on, (TOLD_OTHER, 0, 5), off],
    );
    let three = EncodeLists::of(pair.lists(&Open), pair.encoders.lent(), &[HANDS; 2], &[1]);
    let keys = [Identity::NONE];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let asked = pair.host.ask(&encode_held(ID, three, Some(items), 5)).await;
    assert!(
        asked.unavailable().is_none(),
        "an encoder under another number"
    );
    assert!(poll(pin!(peer.requests.next())).is_pending());
    drop(asked);
    let no_item = encode_held(ID, three, None, 5);
    assert_eq!(demanded(pair.host.frame(&mut peer, &no_item)), TOLD);
    let no_key = encode_held("n", three, Some(EncodeItems::default()), 5);
    let sent = pair.host.frame(&mut peer, &no_key);
    assert!(sent.encode.is_some(), "items that state no key");
    assert_eq!(demanded(sent), TOLD);
}

/// Both workers must match the host's runtime demand. Dispatch keeps the chosen target's original
/// index. If none match, release the whole answer and place locally under the same demand.
#[tokio::test(start_paused = true)]
async fn a_pairs_target_off_the_requests_hold_on_either_side_is_passed_over() {
    let mut peer = Peer::speaking(3, 3);
    peer.read_hello().await;
    let (on, off) = ((TOLD, 0, 5), (TOLD_OTHER, 0, 9));
    let pair = held_pair(paired(), &peer, 3, &[off, on, on, on, off, on]);
    let host = &pair.host;
    let request = pair_held(ID, pair.lists(&Open), 5);

    let told = pairs_of(&[pair.rows(0), pair.rows(1)]);
    let (_, asked) = host.asked(&mut peer, &request, told).await;
    let (placed, gave_up) = asked.place_saying(&request);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    let own = placed.expect("the host's own placement");
    let (worker, decode) = pair.workers(2);
    assert!(Arc::ptr_eq(&own.worker, worker), "on the held prefill");
    assert!(own
        .decode
        .as_ref()
        .is_some_and(|placed| Arc::ptr_eq(placed, decode)));
    assert_eq!(
        report(&mut peer).await,
        released_whole(Reason::CommitFailed)
    );

    let told = pairs_of(&[pair.rows(0), pair.rows(1), pair.rows(2)]);
    let (_, asked) = host.asked(&mut peer, &request, told).await;
    let mut placement = asked.place(&request).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, worker));
    assert!(placement
        .decode
        .as_ref()
        .is_some_and(|placed| Arc::ptr_eq(placed, decode)));
    placement.sent(Side::Prefill);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("a dispatch");
    };
    assert_eq!((sent.lease_id, sent.target_index), (LEASE, 2));
}

/// A mismatched encoder invalidates even a pair that satisfies the hold.
#[tokio::test(start_paused = true)]
async fn an_encode_requests_encoder_off_its_hold_holds_for_nothing() {
    let mut peer = Peer::speaking(3, 3);
    peer.read_hello().await;
    let (on, off) = ((TOLD, 0, 5), (TOLD_OTHER, 0, 9));
    let pair = held_pair(preset("round_robin"), &peer, 1, &[on, on, on, off]);
    let host = &pair.host;
    let three = EncodeLists::of(pair.lists(&Open), pair.encoders.lent(), &[HANDS; 2], &[1]);
    let keys = [Identity::NONE];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let request = encode_held(ID, three, Some(items), 5);

    let told = pairs_of(&[pair.rows(0)]);
    let beside = Some(placed_on(&[pair.encoder(1).0], false));
    let (sent, asked) = host.asked_beside(&mut peer, &request, told, beside).await;
    assert_eq!(demanded(sent), TOLD);
    let (_, gave_up) = asked.place_saying(&request);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert_eq!(
        report(&mut peer).await,
        released_whole(Reason::CommitFailed)
    );

    let told = pairs_of(&[pair.rows(0)]);
    let beside = Some(placed_on(&[pair.encoder(0).0], false));
    let (_, asked) = host.asked_beside(&mut peer, &request, told, beside).await;
    let placement = asked.place(&request).expect("a placement");
    let encoders = placement.encoders.workers();
    assert_eq!(encoders.len(), 1);
    assert!(Arc::ptr_eq(&encoders[0], pair.encoder(0).1));
}

/// Use the first matching decode in the answer, even when the prefill list omits facts.
#[tokio::test(start_paused = true)]
async fn a_held_pairs_decode_call_states_its_number_and_holds_its_answer_to_it() {
    let mut peer = Peer::speaking(2, 3);
    peer.read_hello().await;
    let (on, off) = ((TOLD, 0, 5), (TOLD_OTHER, 0, 9));
    let pair = held_pair(later(), &peer, 3, &[on, off, off, on, off, on]).paired_with_all();
    let host = &pair.host;
    let request = PlaceRequest {
        decode_again: true,
        ..pair_held(ID, pair.lists(&Open), 5)
    };
    let prefills = unstated(&pair.prefills);
    let lists = PairLists::of(prefills.lent(), pair.decodes.lent(), &pair.classes, &Open);
    let again = PlaceRequest {
        decode_again: true,
        ..pair_held(ID, lists, 5)
    };
    let mut placement = chosen(&pair, &mut peer, &request).await;

    let ask = placement.decode_asked(&host.objects, &again, WAIT);
    let prefill = pair.rows(0).0;
    let picked = [(prefill, pair.rows(1).1), (prefill, pair.rows(2).1)];
    let told = pairs_under(&picked, &[proto::Side::Decode]);
    let (sent, asked) = host.answered(&mut peer, ask, told, None).await;
    assert_eq!(sent.decode_of, Some(LEASE));
    assert_eq!(demanded(sent), TOLD);
    placement.decode_placed(asked, &again).expect("a decode");
    let placed = placement.decode.as_ref().expect("a pair's decode");
    assert!(Arc::ptr_eq(placed, pair.workers(2).1), "the held decode");
    placement.sent(Side::Decode);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the decode's dispatch");
    };
    let side = i32::from(proto::Side::Decode);
    assert_eq!(
        (sent.lease_id, sent.side, sent.target_index),
        (LEASE, side, 1)
    );
}
