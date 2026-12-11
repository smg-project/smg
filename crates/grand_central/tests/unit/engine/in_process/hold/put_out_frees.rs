//! What a request put out frees of its worker's load, against what the look for a request to
//! put out credited it with: the same, for each metric a look reads.

use super::{put_out::putting_out, *};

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

/// The look credits a request what its end frees: its booked estimate before its send, and
/// what its send counts after. An arrival puts it out where the worker stands under its limit
/// without that much; where the rest is the whole limit, a unit more, nobody is put out. Each
/// estimate here stands above the floor of 1,024 tokens: nobody holds the prompts.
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
