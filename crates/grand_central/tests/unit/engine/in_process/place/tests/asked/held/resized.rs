//! A controller counts the blocks that a worker holds of a single request in the size of the
//! frame that took the request's ticket, and reads that count again of the frame that hands the
//! ticket back. So that frame states the block size of the frame that took the ticket, whatever
//! size the controller tells since. A frame that no such count is read of states the size told
//! last: a pair's, an encode request's, and one that hands no ticket back.

use super::*;

/// The block size the controller tells ahead of the first ask, and the one it tells behind it.
const FIRST: u32 = 32;
const PUSHED: u32 = 64;
/// The tokens of the cases' prompt: eight blocks of the first size, four of the second.
const PROMPT: u32 = 8 * FIRST;

/// A host that hashes a prompt's blocks and holds requests. With `own`, its own admission holds
/// every band for its controller alone, three seconds at the most.
fn hashing(own: bool) -> InProcess {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    if own {
        let held = admitting("enforce");
        (document.tenants, document.admissions) = (held.tenants, held.admissions);
        let batch = document.admissions.get_mut("batch").expect("the admission");
        let scheduler = batch.scheduler.as_mut().expect("a scheduler");
        scheduler.queues[0].timeout_ms = Some(3_000);
        document.bindings[0].admission = Some("batch".to_owned());
    }
    holds(document)
}

/// The controller tells `block_size` as the model's, and the link's reader takes the frame.
async fn tells(host: &Host, peer: &Peer, block_size: u32) {
    let models = vec![proto::ModelHashing {
        model: MODEL.to_owned(),
        block_size,
        kind: proto::HashKind::Token.into(),
        seed_rule: String::new(),
    }];
    let term = host.link.term_floor() + 1;
    let push = controller_frame::Frame::Hashing(proto::HashingPush { models });
    peer.controller(term, Some(push));
    read_to(host, term).await;
}

/// The block size a frame states, and the block hashes it states by that size.
fn hashed(sent: &proto::DecideRequest) -> (u32, &[u64]) {
    let facts = sent.facts.as_ref().expect("the request's facts");
    (facts.block_size, &facts.block_hashes)
}

/// A size told behind a ticket's answer changes the frame of a new arrival, and not the frame
/// that hands the ticket back: whether the first frame stated the host's wait, or the wait of a
/// band that the host holds for its controller.
#[tokio::test(start_paused = true)]
async fn a_ticket_handed_back_states_the_block_size_of_the_frame_that_took_it() {
    for own in [false, true] {
        let mut peer = Peer::speaking(8, 3);
        peer.read_hello().await;
        let host = Host::of(hashing(own), 2, &peer);
        let prompt: Vec<u32> = (1..=PROMPT).collect();
        let stating = |ticket| PlaceRequest {
            ticket,
            prompt: Prompt {
                tokens: Some(&prompt),
                ..Prompt::NONE
            },
            ..host.request()
        };
        tells(&host, &peer, FIRST).await;
        let told = queued(TICKET);
        let (first, asked) = host
            .asked_beside(&mut peer, &stating(None), told, None)
            .await;
        let (size, blocks) = hashed(&first);
        assert_eq!((size, blocks.len()), (FIRST, 8), "own: {own}");
        let ticket = kept_by(asked.place(&stating(None)));

        tells(&host, &peer, PUSHED).await;
        let arrival = PlaceRequest {
            request_id: Some("\u{2}"),
            ..stating(None)
        };
        let arrival = host.frame(&mut peer, &arrival);
        let (size, blocks) = hashed(&arrival);
        assert_eq!(
            (size, blocks.len()),
            (PUSHED, 4),
            "a new arrival, own: {own}"
        );
        let again = host.frame(&mut peer, &stating(Some(ticket)));
        assert_eq!(again.ticket, Some(TICKET), "the ask is the ticket's");
        assert_eq!(hashed(&again), hashed(&first), "own: {own}");
    }
}

/// A first ask that its host's own ticket keeps past the host's wait is answered a controller's
/// ticket behind another size told. That ticket's frame states the size of the kept ask's frame:
/// the one its controller counted by.
#[tokio::test(start_paused = true)]
async fn a_ticket_answered_to_a_kept_ask_states_the_block_size_of_that_asks_frame() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(hashing(true), 2, &peer);
    let prompt: Vec<u32> = (1..=PROMPT).collect();
    let stating = |ticket| PlaceRequest {
        ticket,
        prompt: Prompt {
            tokens: Some(&prompt),
            ..Prompt::NONE
        },
        ..host.request()
    };
    tells(&host, &peer, FIRST).await;
    let mut ask = pin!(host.ask(&stating(None)));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    let first = peer.requests.next().await.expect("the ask went out");
    let asked = timeout(PATIENCE, ask).await.expect("its host's wait ends");
    let own = kept_by(asked.place(&stating(None)));
    assert_ne!(own.id & LeaseId::OWN, 0, "a number of the host's own");

    tells(&host, &peer, PUSHED).await;
    let term = host.link.term_floor() + 1;
    peer.answer(1, term, queued(TICKET));
    read_to(&host, term).await;
    let kept = stating(Some(own));
    let asked = timeout(PATIENCE, host.ask(&kept)).await;
    let ticket = kept_by(asked.expect("the kept ask's answer").place(&kept));
    assert_eq!(ticket.id, TICKET, "its controller's ticket follows its own");

    let again = host.frame(&mut peer, &stating(Some(ticket)));
    assert_eq!(again.ticket, Some(TICKET), "the ask is the ticket's");
    assert_eq!(hashed(&again), hashed(&first));
}

/// A pair's frame and an encode request's are decided by no estimate, so no count is read of
/// their ticket: the frame that hands such a ticket back is hashed by the size told since, as
/// its controller's index of cache events keeps the blocks.
#[tokio::test(start_paused = true)]
async fn a_pairs_ticket_and_an_encode_requests_keep_no_block_size() {
    let mut handed_back = Vec::new();
    for encode in [false, true] {
        let mut peer = Peer::speaking(8, 3);
        peer.read_hello().await;
        let presets = if encode {
            PolicySpec::epd_presets("round_robin", "cache_aware", "round_robin")
        } else {
            PolicySpec::pair_presets("cache_aware", "round_robin")
        };
        let pair = PairHost::of(holds(presets.expect("presets")), 2, 2, &peer);
        let host = &pair.host;
        let prompt: Vec<u32> = (1..=PROMPT).collect();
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
        let stating = |ticket| PlaceRequest {
            request_id: Some(ID),
            encode: encode.then_some(items),
            ticket,
            prompt: Prompt {
                tokens: Some(&prompt),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(
                MODEL,
                if encode {
                    WorkerLists::Encode(three)
                } else {
                    WorkerLists::Pair(pair.lists(&Open))
                },
            )
        };
        tells(host, &peer, FIRST).await;
        let told = queued(TICKET);
        let (first, asked) = host
            .asked_beside(&mut peer, &stating(None), told, None)
            .await;
        let (size, blocks) = hashed(&first);
        assert_eq!((size, blocks.len()), (FIRST, 8), "encode: {encode}");
        let ticket = kept_by(asked.place(&stating(None)));

        tells(host, &peer, PUSHED).await;
        let again = host.frame(&mut peer, &stating(Some(ticket)));
        assert_eq!(again.ticket, Some(TICKET), "the ask is the ticket's");
        let (size, blocks) = hashed(&again);
        handed_back.push((encode, size, blocks.len()));
    }
    // The pair's frame, then the encode request's.
    assert_eq!(handed_back, [(false, PUSHED, 4), (true, PUSHED, 4)]);
}

/// A session that takes no tickets is handed none back, and its controller keeps no count of the
/// request: the frame is a new arrival's there, hashed by the size told last.
#[tokio::test(start_paused = true)]
async fn a_frame_that_hands_no_ticket_back_states_the_block_size_told_last() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(hashing(false), 2, &peer);
    let prompt: Vec<u32> = (1..=PROMPT).collect();
    let stating = |ticket| PlaceRequest {
        ticket,
        prompt: Prompt {
            tokens: Some(&prompt),
            ..Prompt::NONE
        },
        ..host.request()
    };
    tells(&host, &peer, FIRST).await;
    let told = queued(TICKET);
    let (first, asked) = host
        .asked_beside(&mut peer, &stating(None), told, None)
        .await;
    assert_eq!(hashed(&first).0, FIRST);
    let ticket = kept_by(asked.place(&stating(None)));

    // The link's next session chose protocol 2, which takes no tickets.
    drop(peer.redial_speaking(8, 2));
    tells(&host, &peer, PUSHED).await;
    let again = host.frame(&mut peer, &stating(Some(ticket)));
    assert_eq!(again.ticket, None, "the session takes no ticket");
    let (size, blocks) = hashed(&again);
    assert_eq!((size, blocks.len()), (PUSHED, 4));
}
