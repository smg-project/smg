//! What a request put out frees of its worker's load, against what the look for a request to
//! put out credited it with: the same, for each metric a look reads.

use super::{put_out::putting_out, *};

#[tokio::test]
async fn a_listed_pair_frees_the_tokens_of_its_decode_call_as_soon_as_they_count() {
    for (kept, dispatched) in [(false, false), (false, true), (true, true)] {
        let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let limits = json!({
            "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 256, "metrics": [{ "name": "sent.tokens" }] }],
        });
        let mut document = putting_out(holding(presets, 1, limits, 8));
        document.plans.pd_pair.decode = DecodePick::AfterPrefill;
        if kept {
            document.view.headers = vec!["x-talk".to_owned()];
            let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
            document.set_rule(0, Some(rule.expect("a sessions rule")));
        }
        let engine = hosted(&document);
        let sides = Sides::two();
        // One decode: a load limit judges each worker by itself.
        sides.published[1].workers()[1].set_status(WorkerStatus::NotReady);
        let headers = [("x-talk", "talk-1")];
        let initial = PlaceRequest {
            headers: &headers,
            ..sides.request(true)
        };
        let _first = kept.then(|| {
            let mut first = engine.place(&initial).expect("room to establish the pins");
            first.sent(Side::Prefill);
            assert_eq!(first.decode_again(&initial), Ok(()));
            first.sent(Side::Decode);
            first
        });
        let (pair, wait) = engine.preemptible(|| engine.place(&initial));
        let mut pair = pair.expect("room for a pair with no tokens");
        let wait = wait.expect("a listed pair");
        pair.sent(Side::Prefill);
        let call = PlaceRequest {
            headers: &headers,
            prompt: Prompt {
                tokens: Some(&[7; 512]),
                ..Prompt::NONE
            },
            ..sides.request(true)
        };
        assert_eq!(pair.decode_again(&call), Ok(()));
        assert_eq!(held(engine).0[1], if kept { 0.0 } else { 512.0 });
        if dispatched {
            pair.sent(Side::Decode);
        }
        assert_eq!(held(engine).0[1], 512.0);
        let arrival = PlaceRequest {
            priority: -5,
            prompt: Prompt {
                tokens: Some(&[1]),
                ..Prompt::NONE
            },
            ..sides.request(true)
        };
        let Err(Unplaced::Held(ticket)) = engine.place(&arrival) else {
            panic!("the decode pool is full");
        };
        assert!(
            put_out::put_out(&wait).is_some(),
            "kept {kept}, dispatched {dispatched}"
        );
        drop((pair, wait));
        assert_eq!(engine.turn(ticket).await, Turn::Now);
        assert_eq!(held(engine).0[1], 0.0, "a turn puts nothing on the worker");
    }
}

/// One worker under one load limit of `metric` at `limit`, which has room again under the
/// limit itself. A listed request of the band -100 with `victim` tokens, sent or not, and an
/// unlisted one with `filler` tokens stand on it. An arrival of the band -5 takes a ticket.
/// Where it puts the listed request out, that request's end hands the arrival its turn, which
/// puts nothing on the worker: its load behind the turn is what the end left there.
///
/// Answers whether the arrival put the request out, and the worker's load behind its turn.
async fn put_out_by(metric: &str, limit: u32, sent: bool, sizes: [usize; 2]) -> (bool, f64) {
    let [victim, filler] = sizes;
    let load_limits = json!({ "single": [{
        "limit": limit,
        "metrics": [{ "name": metric }],
        "reopen_at_percent": 100,
    }] });
    let engine = hosted(&putting_out(holding(
        stock("round_robin"),
        1,
        load_limits,
        4,
    )));
    let members = PublishedList::new(pool(1));
    let ids = vec![7_u32; victim.max(filler)];
    let place = |priority: i32, tokens: usize, ticket: Option<Ticket>| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let lists = WorkerLists::Single(members.lent());
        let request = PlaceRequest {
            prompt,
            ..request(priority, 0, ticket, lists)
        };
        engine.preemptible(|| engine.place(&request))
    };
    let (listed, wait) = place(-100, victim, None);
    let mut listed = listed.expect("room");
    let wait = wait.expect("a band under the queue is listed");
    if sent {
        listed.sent(Side::Single);
    }
    let lists = WorkerLists::Single(members.lent());
    let filler = engine.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids[..filler]),
            ..Prompt::NONE
        },
        ..request(-100, 0, None, lists)
    });
    let filler = filler.expect("room");
    let (arrival_placed, _) = place(-5, victim, None);
    let Err(Unplaced::Held(ticket)) = arrival_placed.map(|_| ()) else {
        panic!("{metric}: the worker is over its limit, so the arrival takes a ticket");
    };
    let Some(_) = put_out::put_out(&wait) else {
        drop((listed, wait, filler));
        return (false, held(engine).0[0]);
    };
    drop((listed, wait));
    assert_eq!(
        engine.turn(ticket).await,
        Turn::Now,
        "{metric}: the end hands its room on"
    );
    let used = held(engine).0[0];
    drop(filler);
    (true, used)
}

#[tokio::test]
async fn the_look_credits_a_request_put_out_what_its_end_frees_of_each_metric() {
    let cases = [
        ("sent.requests", 2, [1, 1], Some(1.0)),
        ("sent.tokens", 8192, [4096, 8191], Some(8191.0)),
        ("sent.tokens", 8192, [4096, 8192], None),
        ("sent.uncached_tokens", 8192, [4096, 8191], Some(8191.0)),
        ("sent.uncached_tokens", 8192, [4096, 8192], None),
    ];
    for (metric, limit, sizes, after) in cases {
        for sent in [false, true] {
            let (out, used) = put_out_by(metric, limit, sent, sizes).await;
            let case = format!("{metric}, sent {sent}, sizes {sizes:?}");
            assert_eq!(out, after.is_some(), "{case}: put out");
            if let Some(after) = after {
                assert_eq!(used, after, "{case}: the load behind the turn");
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_resized_ticket_frees_the_tokens_of_its_dispatch_when_put_out() {
    let limits = json!({ "single": [{
        "limit": 100, "reopen_at_percent": 50, "metrics": [{ "name": "sent.tokens" }]
    }] });
    let engine = hosted(&putting_out(holding(stock("round_robin"), 1, limits, 4)));
    let members = PublishedList::new(pool(1));
    let ids = [7; 100];
    let place = |priority, tokens: usize, ticket| {
        let lists = WorkerLists::Single(members.lent());
        let ask = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            ..request(priority, 0, ticket, lists)
        };
        engine.preemptible(|| engine.place(&ask))
    };
    let (first, wait) = place(-100, 100, None);
    let first = first.expect("the worker has room");
    let Err(Unplaced::Held(ticket)) = place(-100, 10, None).0 else {
        panic!("a ticket for ten tokens");
    };
    drop((first, wait));
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let (placed, wait) = place(-100, 100, Some(ticket));
    let mut placed = placed.expect("a turn with a longer prompt");
    let wait = wait.expect("a turn can be put out");
    assert_eq!(held(engine).0, [10.0], "the ticket's estimate");
    placed.sent(Side::Single);
    assert_eq!(held(engine).0, [100.0], "the actual prompt");
    let Err(Unplaced::Held(next)) = place(-5, 1, None).0 else {
        panic!("the worker is full");
    };
    assert!(
        put_out::put_out(&wait).is_some(),
        "its end frees all 100 tokens"
    );
    drop((placed, wait));
    assert_eq!(engine.turn(next).await, Turn::Now);
    assert_eq!(held(engine).0, [0.0]);
}
