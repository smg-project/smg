//! A later decode stated by a handle its host asks over a link
//! ([`DecisionGuard::asked`]). The frame states the request's own word over
//! a session of protocol 2 or later, and the answer is held in whichever
//! shape it comes.

use std::pin::pin;

use tokio::time::timeout;
use tokio_stream::StreamExt as _;

use super::{
    dispatch, outcome, pair_completion, pair_dispatch, paired, picked, released, reports, stated,
    Answer, DecisionGuard, DecisionRefused, DecisionUnavailable, DecodeRefused, EncodeItems,
    EncodePlaced, Identity, InProcess, Instant, Peer, Phase, Reason, Request, Side, TransportClass,
    WorkerId, PATIENCE,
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
