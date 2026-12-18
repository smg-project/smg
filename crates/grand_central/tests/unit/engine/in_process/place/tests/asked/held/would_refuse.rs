//! The cases of the amount that a rate limit under `count-only` had no
//! room for at a host's controller. The controller's answer states it
//! beside its decision, and the host's call writes it in the cell that
//! its request lends ([`PlaceRequest::would_refuse_kept`]).

use std::cell::Cell;

use super::*;

/// `told` with `amount` stated beside its decision.
fn lacking(told: Answer, amount: proto::LimitAmount) -> Answer {
    let Answer::Decision(mut decision) = told else {
        panic!("a decision: {told:?}");
    };
    decision.would_refuse = amount.into();
    Answer::Decision(decision)
}

/// A controller's answer states the amount beside a pick, a shed and a
/// queue, and the host reads it in the cell that its request lent,
/// whatever the answer. The call's second half writes it, where the
/// request stands again. An answer that states none writes nothing:
/// where the answer of a ticket's later ask states none, the cell keeps
/// the word of the request's first ask.
#[tokio::test(start_paused = true)]
async fn the_amount_a_controllers_answer_states_is_written_in_the_requests_cell() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);

    // Beside a pick.
    let kept = Cell::new(None);
    let request = PlaceRequest {
        would_refuse_kept: Some(&kept),
        ..host.request()
    };
    let told = lacking(pick_of(&[host.rows[0]]), proto::LimitAmount::Tokens);
    let (_, asked) = host.asked(&mut peer, &request, told).await;
    assert_eq!(kept.get(), None, "the first half writes nothing");
    let placement = asked.place(&request).expect("the pick is placed");
    assert_eq!(placement.profile, "controller");
    assert_eq!(kept.get(), Some(LimitAmount::Tokens), "beside a pick");
    drop(placement);

    // Beside a shed.
    let kept = Cell::new(None);
    let request = PlaceRequest {
        would_refuse_kept: Some(&kept),
        ..host.request()
    };
    let told = lacking(shed_at_the_cap(), proto::LimitAmount::Requests);
    let (_, asked) = host.asked(&mut peer, &request, told).await;
    let refused = asked.place(&request).map(|_| ());
    assert!(matches!(refused, Err(Unplaced::Shed { .. })), "{refused:?}");
    assert_eq!(kept.get(), Some(LimitAmount::Requests), "beside a shed");

    // Beside a queue, and then the ask that states the queue's ticket.
    let kept = Cell::new(None);
    let request = PlaceRequest {
        would_refuse_kept: Some(&kept),
        ..host.request()
    };
    let told = lacking(queued(TICKET), proto::LimitAmount::CachedTokens);
    let ticket = held(&host, &mut peer, &request, told).await;
    let first = Some(LimitAmount::CachedTokens);
    assert_eq!(kept.get(), first, "beside a queue");
    turned(&host, &peer, &[TICKET]).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..request
    };
    let told = pick_of(&[host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &again, told).await;
    drop(asked.place(&again).expect("the pick is placed"));
    assert_eq!(
        kept.get(),
        first,
        "an answer that states none clears nothing"
    );
}
