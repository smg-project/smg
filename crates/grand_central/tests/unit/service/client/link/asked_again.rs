//! An ask a session's end left unanswered: said again once, counted and fitted
//! to the call's size.

use super::*;

/// A session's end leaves two asks with no answer read: one whose asker
/// reads the end, and one whose asker left ahead of its answer. The next
/// ask the link sends under each says so, once. An ask whose answer was
/// read, or released as late, says nothing. Neither does an ask over the
/// session that carried the first one: it is in flight there.
#[tokio::test]
async fn an_ask_a_sessions_end_left_unanswered_says_again_once() {
    let mut peer = Peer::patient(8);
    peer.read_hello().await;
    let link = peer.link.clone();
    let mut waits = Box::pin(link.ask(request(1), WAIT));
    assert!(poll(waits.as_mut()).is_pending());
    let mut leaves = Box::pin(link.ask(request(2), WAIT));
    assert!(poll(leaves.as_mut()).is_pending());
    drop(leaves);
    let mut read = Box::pin(link.ask(request(3), WAIT));
    assert!(poll(read.as_mut()).is_pending());
    peer.answer(3, 5, decision(30, &[Side::Single]));
    within(read).await.expect("the answer of the third ask");
    let mut late = Box::pin(link.ask(request(4), WAIT));
    assert!(poll(late.as_mut()).is_pending());
    drop(late);
    peer.answer(4, 5, decision(40, &[Side::Single]));
    assert_eq!(
        within(peer.reports.next()).await.expect("a release").frame,
        Some(release(40, Side::Single, released::Reason::LateDecision))
    );
    assert!(matches!(
        poll(Box::pin(link.ask(request(2), WAIT)).as_mut()),
        Poll::Ready(Err(DecisionUnavailable::InFlight))
    ));
    for id in 1..=4 {
        assert_eq!(within(peer.requests.next()).await, Some(request(id)));
    }

    peer.end_session().await;
    assert!(matches!(
        within(waits).await,
        Err(DecisionUnavailable::Ended)
    ));
    drop(peer.redial(8));
    let mut asks = Vec::new();
    for id in 1..=4 {
        let mut ask = Box::pin(link.ask(request(id), WAIT));
        assert!(poll(ask.as_mut()).is_pending());
        asks.push(ask);
    }
    for sent in [again(1), again(2), request(3), request(4)] {
        assert_eq!(within(peer.requests.next()).await, Some(sent));
    }

    // Once: the ask after the one that said the word says nothing.
    peer.answer(1, 5, decision(10, &[Side::Single]));
    within(asks.remove(0))
        .await
        .expect("the answer of the ask sent again");
    let mut after = Box::pin(link.ask(request(1), WAIT));
    assert!(poll(after.as_mut()).is_pending());
    assert_eq!(within(peer.requests.next()).await, Some(request(1)));
}

/// The link keeps a bounded count of the ids a session's end left
/// unanswered: one end that leaves one more than the bound leaves one id
/// with no word. An ask the session refuses keeps its id's word for the
/// next one.
#[tokio::test]
async fn the_link_keeps_a_bounded_count_of_unanswered_ids_and_a_refused_ask_keeps_its_word() {
    let asks = UNANSWERED + 1;
    let window = u32::try_from(asks).expect("a window in range");
    let wide = |number: usize| DecideRequest {
        request_id: number.to_be_bytes().to_vec(),
        ..request(1)
    };
    let mut peer = Peer::patient(window);
    let link = peer.link.clone();
    for number in 0..asks {
        // Each asker leaves ahead of its answer.
        drop(
            link.shared
                .begin(wide(number), None, 0)
                .expect("an ask the session takes"),
        );
    }
    peer.end_session().await;

    // A session with no credit refuses each ask, and sends none.
    drop(peer.redial(0));
    for number in 0..asks {
        let refused = link.shared.begin(wide(number), None, 0);
        assert!(matches!(refused, Err(DecisionUnavailable::NoCredit)));
    }
    assert!(poll(Box::pin(peer.requests.next()).as_mut()).is_pending());
    peer.end_session().await;

    drop(peer.redial(window));
    let mut said = 0;
    for number in 0..asks {
        drop(
            link.shared
                .begin(wide(number), None, 0)
                .expect("an ask the next session takes"),
        );
        let sent = within(peer.requests.next()).await.expect("its frame");
        said += usize::from(sent.again);
    }
    assert_eq!(said, UNANSWERED);
}

/// The word of an ask sent again is two bytes of its frame. An ask whose
/// frame is as large as the call takes without them loses its last block
/// hash for the word, and the cut is counted: the peer reads a frame
/// within the call's size. With no hash to cut the ask is refused, nothing
/// is sent, and its id keeps the word for the next ask under it.
#[tokio::test]
async fn an_ask_sent_again_is_fitted_to_the_calls_size_with_its_word() {
    let (holds, bare) = (sized(1, 4_000, MAX_FRAME), sized(2, 0, MAX_FRAME));
    let mut peer = Peer::patient(2);
    peer.read_hello().await;
    let link = peer.link.clone();
    let mut first = Vec::new();
    for whole in [&holds, &bare] {
        let mut ask = Box::pin(link.ask(whole.clone(), WAIT));
        assert!(poll(ask.as_mut()).is_pending());
        assert_eq!(within(peer.requests.next()).await.as_ref(), Some(whole));
        first.push(ask);
    }
    assert_eq!(link.hashes_cut(), 0, "a frame at the size goes whole");
    peer.end_session().await;
    for ask in first {
        assert!(matches!(within(ask).await, Err(DecisionUnavailable::Ended)));
    }

    drop(peer.redial(2));
    let mut cut = DecideRequest {
        again: true,
        ..holds.clone()
    };
    if let Some(facts) = &mut cut.facts {
        facts.block_hashes.pop();
    }
    let mut ask = Box::pin(link.ask(holds, WAIT));
    assert!(poll(ask.as_mut()).is_pending());
    let sent = within(peer.requests.next())
        .await
        .expect("the ask sent again");
    assert!(sent.encoded_len() <= MAX_FRAME, "{}", sent.encoded_len());
    assert_eq!(sent, cut, "the last hash pays for the word");
    assert_eq!(link.hashes_cut(), 1);

    let small = DecideRequest {
        facts: None,
        ..bare.clone()
    };
    let refused = link.ask(bare, WAIT).await;
    assert!(
        matches!(refused, Err(DecisionUnavailable::Unsent(Error::TooLarge(size))) if size == MAX_FRAME + 2),
        "{refused:?}"
    );
    assert!(poll(Box::pin(peer.requests.next()).as_mut()).is_pending());
    let mut ask = Box::pin(link.ask(small.clone(), WAIT));
    assert!(poll(ask.as_mut()).is_pending());
    let sent = within(peer.requests.next()).await;
    let said = DecideRequest {
        again: true,
        ..small
    };
    assert_eq!(sent, Some(said), "the refused ask's id kept the word");
}
