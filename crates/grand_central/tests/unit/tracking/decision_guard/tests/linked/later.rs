//! A later decode stated by a handle its host asks over a link
//! ([`DecisionGuard::asked`]). The frame states the request's own word over
//! a session of protocol 2 or later, and the answer is held in whichever
//! shape it comes. Such a handle asks its decode again over that link by
//! its own call ([`DecisionGuard::asked_decode`]).

use std::{pin::pin, task::Poll};

use tokio::time::timeout;
use tokio_stream::StreamExt as _;

use super::{
    super::host, dispatch, outcome, pair_completion, pair_dispatch, paired, picked, poll, released,
    reports, stated, Answer, DecisionGuard, DecisionRefused, DecisionUnavailable, DecodeRefused,
    Duration, EncodeItems, EncodePlaced, Identity, InProcess, Instant, Peer, Phase, Reason,
    Request, Side, Target, TransportClass, WorkerId, PATIENCE,
};
use crate::{
    engine::decision::{Decision, ShedReason},
    service::proto,
    tracking::Outcome,
};

/// What a case holds of an ask: the frame that went out, and the handle.
type Asked = (
    proto::DecideRequest,
    Result<DecisionGuard<&'static InProcess>, DecisionUnavailable>,
);

/// A request under id 1 that states its later decode, with a budget of
/// 200 ms: a pair's by the answer its case gives it.
fn later() -> Request<'static> {
    let mut ask = stated(&[1]);
    ask.facts.budget_micros = 200_000;
    ask.constraints.decode_later = true;
    ask
}

/// A pair's pick under its prefill's lease alone: the answer of a
/// controller that read the later decode.
fn prefill_alone() -> proto::Decision {
    let mut told = paired();
    told.leases.truncate(1);
    told
}

/// `ask` asked over the peer's link at `now` and answered `told`.
async fn asked(peer: &mut Peer, ask: &Request<'_>, told: proto::Decision, now: Instant) -> Asked {
    peer.read_hello().await;
    let link = peer.link.clone();
    let exchange = async {
        let sent = peer.requests.next().await.expect("an ask went out");
        peer.answer(1, link.term_floor(), Answer::Decision(told));
        sent
    };
    let both = async {
        let held = pin!(DecisionGuard::asked(&link, ask, now, PATIENCE));
        tokio::join!(exchange, held)
    };
    timeout(PATIENCE, both).await.expect("an answer came back")
}

/// A handle asked over a session of protocol 2 states its request's later
/// decode. The answer comes under the prefill's lease alone, and the
/// decode it names stands chosen: nothing is booked for it until its
/// send, and the engine's own call refuses the handle as not chosen. A
/// decode never sent leaves with its prefill, and no word names it. A
/// request that states no later decode states none in its frame.
#[tokio::test(start_paused = true)]
async fn a_linked_pair_states_its_later_decode_and_books_it_at_its_send() {
    let now = Instant::now();
    let (first, second) = (proto::Side::Prefill, proto::Side::Decode);
    for sends_decode in [true, false] {
        let mut peer = Peer::speaking(1, 2);
        let ask = later();
        let (sent, handle) = asked(&mut peer, &ask, prefill_alone(), now).await;
        assert!(sent.decode_later, "the frame states the later decode");
        let mut handle = handle.expect("the pair is held");
        let lease = handle.lease().expect("the prefill's lease");
        assert_eq!(lease.lease.side, Side::Prefill);
        assert!(handle.decode_chosen());
        handle.dispatched(now);
        let refused = DecisionRefused::Decode(DecodeRefused::NotChosen);
        assert_eq!(handle.decide_decode(&ask, now).err(), Some(refused));
        assert!(handle.decode_chosen(), "a refused call leaves it chosen");
        let mut heard = vec![pair_dispatch(first, 0, 0)];
        if sends_decode {
            handle.dispatched_decode(now);
            assert!(!handle.decode_chosen());
            let decoded = Outcome {
                side: Side::Decode,
                ..outcome(WorkerId(47), TransportClass::Ok)
            };
            handle.completed(&decoded, now);
            heard.extend([pair_dispatch(second, 0, 0), pair_completion(second, 47)]);
        }
        handle.completed(&outcome(WorkerId(28), TransportClass::Ok), now);
        heard.push(pair_completion(first, 28));
        assert!(!handle.decode_chosen(), "a chosen decode left with it");
        drop(handle);
        reports(&mut peer, heard).await;
    }

    let mut peer = Peer::speaking(1, 2);
    let mut whole = later();
    whole.constraints.decode_later = false;
    let (sent, handle) = asked(&mut peer, &whole, paired(), now).await;
    assert!(!sent.decode_later, "a request that states none");
    assert!(!handle.expect("the pair is held").decode_chosen());
}

/// A frame that states the later decode can be answered both sides: by a
/// controller that predates the word, where the session changed between
/// the welcome's read and the send. The handle holds such a pair as
/// issued, and `decode_chosen` tells its host. Over a session of protocol
/// 1 the frame states no word, and the answer is held the same way.
#[tokio::test(start_paused = true)]
async fn a_linked_pair_answered_both_sides_behind_its_later_decode_is_held_as_issued() {
    let now = Instant::now();
    for (protocol, states) in [(2, true), (1, false)] {
        let mut peer = Peer::speaking(1, protocol);
        let (sent, handle) = asked(&mut peer, &later(), paired(), now).await;
        assert_eq!(sent.decode_later, states, "protocol {protocol}");
        let mut handle = handle.expect("the pair is held");
        assert!(!handle.decode_chosen(), "protocol {protocol}");
        handle.dispatched(now);
        handle.completed(&outcome(WorkerId(28), TransportClass::Ok), now);
        drop(handle);
        let heard = [
            pair_dispatch(proto::Side::Prefill, 0, 0),
            pair_completion(proto::Side::Prefill, 28),
            released(proto::Side::Decode, Reason::Abandoned),
        ];
        reports(&mut peer, heard).await;
    }
}

/// The word is the host's own to state: a single request that states it
/// is held as a single. Its frame states the word, its one lease is held,
/// and no decode stands chosen.
#[tokio::test(start_paused = true)]
async fn a_linked_single_request_that_states_a_later_decode_is_held_as_a_single() {
    let now = Instant::now();
    let mut peer = Peer::speaking(1, 2);
    let (sent, handle) = asked(&mut peer, &later(), picked(), now).await;
    assert!(sent.decode_later, "the frame states the host's word");
    let mut handle = handle.expect("the single is held");
    let lease = handle.lease().expect("its one lease");
    assert_eq!(lease.lease.side, Side::Single);
    assert!(!handle.decode_chosen());
    handle.dispatched(now);
    handle.completed(&outcome(WorkerId(28), TransportClass::Ok), now);
    drop(handle);
    let heard = [dispatch(0, 0), pair_completion(proto::Side::Single, 28)];
    reports(&mut peer, heard).await;
}

/// An encode request states its later decode as a pair's does. Where its
/// controller declines it under `decode-later`, the handle keeps that
/// name, as the door in process names it, and holds no lease: its host
/// asks it again with no such word. A stage of the controller's own
/// document reads `controller`, as before.
#[tokio::test(start_paused = true)]
async fn a_linked_encode_request_declined_for_its_later_decode_keeps_the_name() {
    for (told, kept) in [("decode-later", "decode-later"), ("a-stage", "controller")] {
        let mut peer = Peer::speaking(1, 2);
        peer.read_hello().await;
        let link = peer.link.clone();
        let mut ask = later();
        ask.facts.phase = Phase::Prefill;
        let keys = [Identity::hashed(11)];
        let items = EncodeItems {
            keys: &keys,
            decode_images: true,
            ..EncodeItems::default()
        };
        let mut placed = EncodePlaced::new();
        let declined = proto::Decision {
            outcome: Some(proto::decision::Outcome::Shed(proto::Shed {
                reason: proto::ShedReason::PolicyDeclined.into(),
                emptied_by: told.to_owned(),
                ..proto::Shed::default()
            })),
            ..proto::Decision::default()
        };
        let exchange = async {
            let sent = peer.requests.next().await.expect("an ask went out");
            peer.answer(1, link.term_floor(), Answer::Decision(declined));
            sent
        };
        let both = async {
            let now = Instant::now();
            let held = pin!(DecisionGuard::<&InProcess>::asked_encode(
                &link,
                &ask,
                items,
                &mut placed,
                now,
                PATIENCE
            ));
            tokio::join!(exchange, held)
        };
        let (sent, handle) = timeout(PATIENCE, both).await.expect("an answer came back");
        assert!(sent.decode_later, "the frame states the later decode");
        let handle = handle.expect("the decline is held");
        assert!(handle.lease().is_none());
        let Decision::Shed(shed) = handle.decision() else {
            panic!("a decline: {:?}", handle.decision());
        };
        assert_eq!(
            (shed.reason, shed.emptied_by),
            (ShedReason::PolicyDeclined, kept)
        );
        drop(handle);
        reports(&mut peer, []).await;
    }
}

/// A decode call's pick under the decode's lease alone: the answer of a
/// controller that read the call. Its two targets name the held prefill,
/// each with a decode the first answer did not name.
fn decode_alone() -> proto::Decision {
    let mut told = paired();
    told.leases.remove(0);
    let Some(proto::decision::Outcome::Pick(pick)) = &mut told.outcome else {
        panic!("a pick");
    };
    for (target, decode) in pick.targets.iter_mut().zip([51, 53]) {
        target.pair = Some(proto::Pair {
            decode_id: decode,
            decode_dp_rank: 3,
        });
    }
    told
}

/// What a case holds of a decode call: the frame that went out, and the
/// call's answer.
type Called = (proto::DecideRequest, Result<Option<Target>, DecodeRefused>);

/// The handle's decode call for `ask` over the peer's link at `now`,
/// answered `told`.
async fn called(
    peer: &mut Peer,
    handle: &mut DecisionGuard<&'static InProcess>,
    ask: &Request<'_>,
    told: Answer,
    now: Instant,
) -> Called {
    let link = peer.link.clone();
    let exchange = async {
        let sent = peer.requests.next().await.expect("a decode call went out");
        peer.answer(1, link.term_floor(), told);
        sent
    };
    let both = async {
        let call = pin!(handle.asked_decode(ask, now, PATIENCE));
        tokio::join!(exchange, call)
    };
    timeout(PATIENCE, both).await.expect("an answer came back")
}

/// A pair held under its prefill's lease alone, with its prefill sent at
/// `now`: the state a decode call is in turn at.
async fn sent_prefill(
    peer: &mut Peer,
    ask: &Request<'_>,
    now: Instant,
) -> DecisionGuard<&'static InProcess> {
    let (_, handle) = asked(peer, ask, prefill_alone(), now).await;
    let mut handle = handle.expect("the pair is held");
    handle.dispatched(now);
    handle
}

/// A handle its host asked by itself asks its decode again over its link.
/// The call's frame is the first ask's, under the lease the call names and
/// with no word of a later decode. A pick moves the handle to the first of
/// its targets that names the held prefill, and another target of the pick
/// can be taken. The decode's dispatch says its span since the first
/// decision. A second call is refused with nothing sent, and each side's
/// words go out once.
#[tokio::test(start_paused = true)]
async fn a_linked_handle_asks_its_decode_again_and_takes_the_calls_pick() {
    let now = Instant::now();
    let mut peer = Peer::speaking(4, 2);
    let ask = later();
    let mut handle = sent_prefill(&mut peer, &ask, now).await;
    let told = Answer::Decision(decode_alone());
    let (sent, taken) = called(&mut peer, &mut handle, &ask, told, now).await;
    assert_eq!(sent.decode_of, Some(73), "the frame names the lease");
    assert!(!sent.decode_later, "a decode call states no later decode");
    assert_eq!(sent.request_id, [1]);
    assert!(sent.encode.is_none() && sent.named_worker.is_none());
    let taken = taken.expect("the call is in turn");
    let taken = taken.expect("a decode is taken");
    assert_eq!(taken.id, WorkerId(28), "the held prefill");
    assert_eq!(taken.pair.expect("a decode").decode_id, WorkerId(51));
    assert!(!handle.decode_chosen());
    let again = handle.asked_decode(&ask, now, PATIENCE).await;
    assert_eq!(again, Err(DecodeRefused::DecodeStands));
    assert!(
        poll(pin!(peer.requests.next())).is_pending(),
        "nothing sent"
    );
    let other = handle.take_decode(1).expect("another decode of the pick");
    assert_eq!(other.pair.expect("a decode").decode_id, WorkerId(53));
    let sent_at = now + Duration::from_micros(300);
    handle.dispatched_decode(sent_at);
    let decoded = Outcome {
        side: Side::Decode,
        ..outcome(WorkerId(53), TransportClass::Ok)
    };
    handle.completed(&decoded, sent_at);
    handle.completed(&outcome(WorkerId(28), TransportClass::Ok), sent_at);
    drop(handle);
    let (first, second) = (proto::Side::Prefill, proto::Side::Decode);
    let heard = [
        pair_dispatch(first, 0, 0),
        pair_dispatch(second, 1, 300),
        pair_completion(second, 53),
        pair_completion(first, 28),
    ];
    reports(&mut peer, heard).await;
}

/// A decode call that leaves no issue leaves the decode chosen: its frame
/// did not leave, or its controller shed the call or answered it busy. The
/// call answers `None`, its host may ask again, and the first answer's
/// decode is booked at its send.
#[tokio::test(start_paused = true)]
async fn a_linked_decode_call_that_issues_nothing_leaves_the_decode_chosen() {
    let now = Instant::now();
    let mut peer = Peer::speaking(4, 2);
    let ask = later();
    let mut handle = sent_prefill(&mut peer, &ask, now).await;
    // A request whose budget is spent is not sent.
    let mut spent = later();
    spent.facts.budget_micros = 0;
    assert_eq!(handle.asked_decode(&spent, now, PATIENCE).await, Ok(None));
    assert!(
        poll(pin!(peer.requests.next())).is_pending(),
        "nothing sent"
    );
    assert!(handle.decode_chosen());
    let shed = proto::Decision {
        outcome: Some(proto::decision::Outcome::Shed(proto::Shed {
            reason: proto::ShedReason::Saturated.into(),
            ..proto::Shed::default()
        })),
        ..proto::Decision::default()
    };
    for told in [Answer::Decision(shed), Answer::Busy(proto::Busy::default())] {
        let (sent, taken) = called(&mut peer, &mut handle, &ask, told, now).await;
        assert_eq!(sent.decode_of, Some(73));
        assert_eq!(taken, Ok(None));
        assert!(handle.decode_chosen(), "the side stands chosen again");
    }
    handle.dispatched_decode(now);
    assert!(!handle.decode_chosen());
    let decoded = Outcome {
        side: Side::Decode,
        ..outcome(WorkerId(47), TransportClass::Ok)
    };
    handle.completed(&decoded, now);
    handle.completed(&outcome(WorkerId(28), TransportClass::Ok), now);
    drop(handle);
    let (first, second) = (proto::Side::Prefill, proto::Side::Decode);
    let heard = [
        pair_dispatch(first, 0, 0),
        pair_dispatch(second, 0, 0),
        pair_completion(second, 47),
        pair_completion(first, 28),
    ];
    reports(&mut peer, heard).await;
}

/// A decode call under a wait of zero sends nothing and leaves the decode
/// chosen: no answer could be read inside it, so its frame could only give
/// the side up. The placing call's decode call counts such a wait as unsent
/// too. The host may ask again: a call with a wait then picks.
#[tokio::test(start_paused = true)]
async fn a_linked_decode_call_under_a_wait_of_zero_sends_nothing() {
    let now = Instant::now();
    let mut peer = Peer::speaking(4, 2);
    let ask = later();
    let mut handle = sent_prefill(&mut peer, &ask, now).await;
    let unwaited = handle.asked_decode(&ask, now, Duration::ZERO).await;
    assert_eq!(unwaited, Ok(None));
    assert!(
        poll(pin!(peer.requests.next())).is_pending(),
        "nothing sent"
    );
    assert!(handle.decode_chosen(), "the side stands chosen again");
    let told = Answer::Decision(decode_alone());
    let (sent, taken) = called(&mut peer, &mut handle, &ask, told, now).await;
    assert_eq!(sent.decode_of, Some(73));
    let taken = taken.expect("the call is in turn");
    assert!(taken.is_some(), "a decode is taken");
}

/// A decode call made while no session stands sends nothing and leaves the
/// decode chosen: its frame did not leave. The link reads a session that is
/// gone as one that ended under the call, and the handle reads the link
/// first, as the placing call's first half does. The host may ask again.
#[tokio::test(start_paused = true)]
async fn a_linked_decode_call_with_no_session_leaves_the_decode_chosen() {
    let now = Instant::now();
    let mut peer = Peer::speaking(4, 2);
    let ask = later();
    let mut handle = sent_prefill(&mut peer, &ask, now).await;
    reports(&mut peer, [pair_dispatch(proto::Side::Prefill, 0, 0)]).await;
    peer.end_session().await;
    assert!(!peer.link.stands());
    for _ in 0..2 {
        assert_eq!(handle.asked_decode(&ask, now, PATIENCE).await, Ok(None));
        assert!(handle.decode_chosen(), "the side stands chosen again");
    }
    let sent = poll(pin!(peer.requests.next()));
    assert!(!matches!(sent, Poll::Ready(Some(_))), "nothing sent");
}

/// A decode call whose pick is not taken gives the side up. A pick held
/// past its dispatch deadline is released by name as abandoned. One none
/// of whose targets names the held prefill is released as a failed commit.
/// An answer that never came is given up with no word: an issue may stand
/// that the host never read. The first answer's decode is then sent with
/// no word said of it, and no call asks the side again.
#[tokio::test(start_paused = true)]
async fn a_linked_decode_call_whose_pick_is_not_taken_gives_the_side_up() {
    let now = Instant::now();
    let mut late = decode_alone();
    late.leases[0].dispatch_ttl_ms = 0;
    let mut elsewhere = decode_alone();
    if let Some(proto::decision::Outcome::Pick(pick)) = &mut elsewhere.outcome {
        for target in &mut pick.targets {
            target.id = 29;
        }
    }
    let (first, second) = (proto::Side::Prefill, proto::Side::Decode);
    for (told, reason) in [(late, Reason::Abandoned), (elsewhere, Reason::CommitFailed)] {
        let mut peer = Peer::speaking(4, 2);
        let ask = later();
        let mut handle = sent_prefill(&mut peer, &ask, now).await;
        let told = Answer::Decision(told);
        let (_, taken) = called(&mut peer, &mut handle, &ask, told, now).await;
        assert_eq!(taken, Ok(None), "{reason:?}");
        assert!(!handle.decode_chosen(), "the side is given up");
        let again = handle.asked_decode(&ask, now, PATIENCE).await;
        assert_eq!(again, Err(DecodeRefused::DecodeStands));
        handle.dispatched_decode(now);
        handle.completed(&outcome(WorkerId(28), TransportClass::Ok), now);
        drop(handle);
        let heard = [
            pair_dispatch(first, 0, 0),
            released(second, reason),
            pair_completion(first, 28),
        ];
        reports(&mut peer, heard).await;
    }

    // No answer inside the call's wait.
    let mut peer = Peer::speaking(4, 2);
    let ask = later();
    let mut handle = sent_prefill(&mut peer, &ask, now).await;
    let wait = Duration::from_millis(5);
    assert_eq!(handle.asked_decode(&ask, now, wait).await, Ok(None));
    assert!(
        poll(pin!(peer.requests.next())).is_ready(),
        "the frame left"
    );
    assert!(!handle.decode_chosen(), "the side is given up");
    handle.completed(&outcome(WorkerId(28), TransportClass::Ok), now);
    drop(handle);
    let heard = [pair_dispatch(first, 0, 0), pair_completion(first, 28)];
    reports(&mut peer, heard).await;
}

/// A decode call out of turn is refused by name, and nothing is sent: ahead
/// of the prefill's dispatch, behind the prefill's end, on a pair issued
/// both sides, on a single, and on a handle of the door in process.
#[tokio::test(start_paused = true)]
async fn a_linked_decode_call_out_of_turn_is_refused_by_name_with_nothing_sent() {
    let now = Instant::now();
    let silent = |peer: &mut Peer| poll(pin!(peer.requests.next())).is_pending();

    let mut peer = Peer::speaking(4, 2);
    let ask = later();
    let (_, handle) = asked(&mut peer, &ask, prefill_alone(), now).await;
    let mut handle = handle.expect("the pair is held");
    let early = handle.asked_decode(&ask, now, PATIENCE).await;
    assert_eq!(early, Err(DecodeRefused::PrefillNotHeld));
    assert!(handle.decode_chosen(), "a refused call leaves it chosen");
    handle.dispatched(now);
    handle.completed(&outcome(WorkerId(28), TransportClass::Ok), now);
    let ended = handle.asked_decode(&ask, now, PATIENCE).await;
    assert_eq!(ended, Err(DecodeRefused::NoLease));
    assert!(silent(&mut peer));

    for (told, protocol) in [(paired(), 2), (paired(), 1), (picked(), 2)] {
        let mut peer = Peer::speaking(4, protocol);
        let mut whole = later();
        whole.constraints.decode_later = protocol == 1;
        let (_, handle) = asked(&mut peer, &whole, told, now).await;
        let mut handle = handle.expect("the answer is held");
        handle.dispatched(now);
        let unchosen = handle.asked_decode(&whole, now, PATIENCE).await;
        assert_eq!(unchosen, Err(DecodeRefused::NotChosen), "{protocol}");
        assert!(silent(&mut peer));
    }

    let host = host();
    let mut own = host.held(&[1], now);
    own.dispatched(now);
    let unlinked = own.asked_decode(&stated(&[1]), now, PATIENCE).await;
    assert_eq!(unlinked, Err(DecodeRefused::NotChosen));
}
