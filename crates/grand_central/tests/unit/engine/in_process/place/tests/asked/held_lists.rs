//! The cases of a pair and of an encode request held to one runtime, asked
//! of a controller ([`InProcess::place_asked`], then [`Asked::place`]): the
//! one number their frame demands over every list the controller reads,
//! who is asked nothing, and which of an answer's targets hold.

use super::*;

/// A pair's host for a request held to one runtime: `sides` prefills, as
/// many decodes, and the rest of `rows` its encoders, in that order. `rows`
/// states of each worker the three numbers [`held_host`] reads, and each
/// of the host's three lists states the host's own number of its workers.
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

/// `list`'s workers as a host lists them that states nothing of them.
fn unstated(list: &PublishedList) -> PublishedList {
    PublishedList::new(list.lent().workers.iter().cloned().collect())
}

/// What a request held to the runtime `to` demands.
fn held(to: u32) -> Demands {
    Demands {
        runtime: to,
        ..Demands::default()
    }
}

/// A pair's request over `lists` held to the runtime `to`, a number of its
/// host's own, under the id of one byte `id`.
pub(super) fn pair_held<'a>(id: &'a str, lists: PairLists<'a>, to: u32) -> PlaceRequest<'a> {
    PlaceRequest {
        demands: held(to),
        ..PairHost::request(id, lists)
    }
}

/// An encode request over `lists` held to the runtime `to`, under the id
/// of one byte `id`: it states `items` where it states any.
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

/// A pair held to one runtime is asked by the one number its controller
/// reads the held workers of both its lists by, as a single request is by
/// its list's. An encode request that states an item is asked by the one
/// number of its three lists: a controller holds its encoders to the
/// demand too. Three lists with no item are their pair, and no encoder is
/// read for them. The host's own number of a runtime crosses in no such
/// frame. A pair over lists that state no facts is asked as stated.
#[tokio::test(start_paused = true)]
async fn a_held_pair_is_asked_by_the_one_number_its_controller_reads_every_list_by() {
    let mut peer = Peer::speaking(9, 3);
    peer.read_hello().await;
    // A prefill, a decode and an encoder of the wire the host numbers 5,
    // and one of each of the wire it numbers 9. Its controller told a
    // number of its own of each wire.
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

    // A party that numbers every worker: each row's registration stated a
    // number, and the frame states the one the held rows of both lists bear.
    let (on, off) = ((TOLD, 7, 5), (TOLD_OTHER, 8, 9));
    let pair = held_pair(preset("round_robin"), &peer, 2, &[on, off, on, off]);
    let request = pair_held("g", pair.lists(&Open), 5);
    assert_eq!(demanded(pair.host.frame(&mut peer, &request)), 7);
}

/// Nothing is asked for a pair held to one runtime where its controller
/// reads the held workers of its two lists by no one number: a number a
/// side, a side whose held row was told none, and a side that states facts
/// beside one that states none. One field of a frame carries the demand
/// for every list. No frame leaves, the call states no cause, and the
/// host's own engine places the pair on its held workers.
///
/// An encode request whose items state a key is not asked where its
/// encoders are read by another number than its pair. The same lists with
/// no item, or with items that state no key, are their pair: a controller
/// reads no encoder for them, and they are asked.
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

    // The prefills' list states its workers' numbers and the decodes' list
    // states nothing: no one number names the held workers of both.
    let on = (TOLD, 0, 5);
    let pair = held_pair(preset("round_robin"), &peer, 2, &[on, off, on, off]);
    let decodes = unstated(&pair.decodes);
    let mixed = PairLists::of(pair.prefills.lent(), decodes.lent(), &pair.classes, &Open);
    let asked = pair.host.ask(&pair_held(ID, mixed, 5)).await;
    assert!(asked.unavailable().is_none(), "one side states nothing");
    assert!(poll(pin!(peer.requests.next())).is_pending());
    drop(asked);

    // One prefill and one decode of the hold, told one number, and an
    // encoder of the hold that was told another.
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

/// A target of an answer to a pair held to one runtime holds only where
/// the host states that runtime of both its workers: a pair whose prefill
/// is off the hold, and one whose decode is, are passed over for the next,
/// and the dispatch names the target taken. An answer whose every target
/// is off the hold on a side is given up whole, and the host's own engine
/// places the pair on its held workers.
#[tokio::test(start_paused = true)]
async fn a_pairs_target_off_the_requests_hold_on_either_side_is_passed_over() {
    let mut peer = Peer::speaking(3, 3);
    peer.read_hello().await;
    // Three pairs: the first's prefill and the second's decode are of
    // another wire, and the third is of the hold on both sides.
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

/// An encode request held to one runtime takes an answer's encoder only
/// where the host states that runtime of it: a target beside an encoder
/// off the hold holds for nothing, and the answer is given up. Beside an
/// encoder of the hold the target is taken.
#[tokio::test(start_paused = true)]
async fn an_encode_requests_encoder_off_its_hold_holds_for_nothing() {
    let mut peer = Peer::speaking(3, 3);
    peer.read_hello().await;
    // One pair and one encoder of the hold, and an encoder of another wire.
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

/// A held pair's decode call states the number its controller reads the
/// held workers of the decode list by, and takes the first decode of its
/// answer the host states the request's runtime of: one off the hold is
/// passed over, and the decode's send names the target taken. The call
/// reads the decode list alone: its prefill list may state nothing.
#[tokio::test(start_paused = true)]
async fn a_held_pairs_decode_call_states_its_number_and_holds_its_answer_to_it() {
    let mut peer = Peer::speaking(2, 3);
    peer.read_hello().await;
    // The pair's prefill is of the hold, and so are the first decode and
    // the third: the second is of another wire. Every prefill pairs with
    // every decode.
    let (on, off) = ((TOLD, 0, 5), (TOLD_OTHER, 0, 9));
    let pair = held_pair(later(), &peer, 3, &[on, off, off, on, off, on]).paired_with_all();
    let host = &pair.host;
    let request = PlaceRequest {
        decode_again: true,
        ..pair_held(ID, pair.lists(&Open), 5)
    };
    // The request as its decode call states it again: over a prefill list
    // that states nothing of its workers, and the decode list as before.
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
