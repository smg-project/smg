use super::*;

const FIRST: u32 = 32;
const PUSHED: u32 = 64;
const EXPLICIT: u32 = 128;
const PROMPT: u32 = 8 * FIRST;

fn hashing(own: bool, view_block_size: Option<u32>) -> InProcess {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.view.block_size = view_block_size;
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

async fn tells(host: &Host, peer: &Peer, block_size: Option<u32>) {
    let models = block_size
        .map(|block_size| proto::ModelHashing {
            model: MODEL.to_owned(),
            block_size,
            kind: proto::HashKind::Token.into(),
            seed_rule: String::new(),
        })
        .into_iter()
        .collect();
    let term = host.link.term_floor() + 1;
    let push = controller_frame::Frame::Hashing(proto::HashingPush { models });
    peer.controller(term, Some(push));
    read_to(host, term).await;
}

fn hashed(sent: &proto::DecideRequest) -> (u32, usize) {
    let facts = sent.facts.as_ref().expect("the request's facts");
    (facts.block_size, facts.block_hashes.len())
}

#[tokio::test(start_paused = true)]
async fn a_hashing_push_updates_arrivals_and_single_ticket_turns() {
    for own in [false, true] {
        let mut peer = Peer::speaking(8, 3);
        peer.read_hello().await;
        let host = Host::of(hashing(own, None), 2, &peer);
        let prompt: Vec<u32> = (1..=PROMPT).collect();
        let stating = |ticket| PlaceRequest {
            ticket,
            prompt: Prompt {
                tokens: Some(&prompt),
                ..Prompt::NONE
            },
            ..host.request()
        };
        tells(&host, &peer, Some(FIRST)).await;
        let (first, asked) = host
            .asked_beside(&mut peer, &stating(None), queued(TICKET), None)
            .await;
        assert_eq!(hashed(&first), (FIRST, 8), "own: {own}");
        let ticket = kept_by(asked.place(&stating(None)));

        tells(&host, &peer, Some(PUSHED)).await;
        let arrival = PlaceRequest {
            request_id: Some("\u{2}"),
            ..stating(None)
        };
        assert_eq!(
            hashed(&host.frame(&mut peer, &arrival)),
            (PUSHED, 4),
            "arrival, own: {own}"
        );
        let again = host.frame(&mut peer, &stating(Some(ticket)));
        assert_eq!(again.ticket, Some(TICKET));
        assert_eq!(hashed(&again), (PUSHED, 4), "turn, own: {own}");

        tells(&host, &peer, None).await;
        let dropped = PlaceRequest {
            request_id: Some("\u{3}"),
            ..stating(None)
        };
        assert_eq!(
            hashed(&host.frame(&mut peer, &dropped)),
            (16, 16),
            "dropped, own: {own}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_pairs_ticket_and_an_encode_requests_state_the_pushed_block_size() {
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
        tells(host, &peer, Some(FIRST)).await;
        let (first, asked) = host
            .asked_beside(&mut peer, &stating(None), queued(TICKET), None)
            .await;
        assert_eq!(hashed(&first), (FIRST, 8), "encode: {encode}");
        let ticket = kept_by(asked.place(&stating(None)));

        tells(host, &peer, Some(PUSHED)).await;
        let again = host.frame(&mut peer, &stating(Some(ticket)));
        assert_eq!(again.ticket, Some(TICKET));
        let (size, blocks) = hashed(&again);
        handed_back.push((encode, size, blocks));
    }
    assert_eq!(handed_back, [(false, PUSHED, 4), (true, PUSHED, 4)]);
}

#[tokio::test(start_paused = true)]
async fn an_explicit_view_block_size_wins_over_hashing_push() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(hashing(false, Some(EXPLICIT)), 2, &peer);
    let prompt: Vec<u32> = (1..=PROMPT).collect();
    let req = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&prompt),
            ..Prompt::NONE
        },
        ..host.request()
    };
    tells(&host, &peer, Some(PUSHED)).await;
    assert_eq!(hashed(&host.frame(&mut peer, &req)), (EXPLICIT, 2));
}
