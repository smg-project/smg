//! What a request put out frees of the sum its load limit reads, against what the look for
//! a request to put out credited it with: the same, for each metric a look reads.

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
        assert_eq!(held(engine).0[1], 1.0);
    }
}

/// One worker under one load limit of `metric` at `limit`. A listed request of the band -100
/// with `victim` tokens, sent or not, and an unlisted one with `filler` tokens fill it. An
/// arrival of the band -5 with `arrival` tokens takes a ticket. Where it puts the listed
/// request out, that request's end hands the arrival its turn: the use the arrival's
/// booking reads is then the sum after the put-out.
///
/// Answers whether the arrival put the request out, and the use behind its turn.
async fn put_out_by(metric: &str, limit: u32, sent: bool, sizes: [usize; 3]) -> (bool, f64) {
    let [victim, filler, arrival] = sizes;
    let load_limits = json!({ "single": [{ "limit": limit, "metrics": [{ "name": metric }] }] });
    let engine = hosted(&putting_out(holding(
        stock("round_robin"),
        1,
        load_limits,
        4,
    )));
    let members = PublishedList::new(pool(1));
    let ids = vec![7_u32; victim.max(filler).max(arrival)];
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
    let (arrival_placed, _) = place(-5, arrival, None);
    let Err(Unplaced::Held(ticket)) = arrival_placed.map(|_| ()) else {
        panic!("{metric}: the load limit is full, so the arrival takes a ticket");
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

/// The look credits a request what its end frees: its booked estimate before its send, and
/// what its send counts after. An arrival that lacks that much puts it out and fits at the
/// ceiling behind its end; one that lacks a unit more puts nobody out. Each estimate here
/// stands above the floor of 1,024 tokens: nobody holds the prompts.
#[tokio::test]
async fn the_look_credits_a_request_put_out_what_its_end_frees_of_each_metric() {
    let cases = [
        ("sent.requests", 2, [1, 1, 1], Some(2.0)),
        ("sent.tokens", 8192, [4096, 4096, 4096], Some(8192.0)),
        ("sent.tokens", 8192, [4096, 4096, 4097], None),
        (
            "sent.uncached_tokens",
            8192,
            [4096, 4096, 4096],
            Some(8192.0),
        ),
        ("sent.uncached_tokens", 8192, [4096, 4096, 4097], None),
    ];
    for (metric, limit, sizes, after) in cases {
        for sent in [false, true] {
            let (out, used) = put_out_by(metric, limit, sent, sizes).await;
            let case = format!("{metric}, sent {sent}, sizes {sizes:?}");
            assert_eq!(out, after.is_some(), "{case}: put out");
            if let Some(after) = after {
                assert_eq!(used, after, "{case}: the use behind the turn");
            }
        }
    }
}
