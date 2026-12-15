//! Keep-alive frames protect silent SSE streams from idle proxy timeouts during long prefills.
//! Run the request on wall time, then pause Tokio's clock at the headers for exact timing.
//! Resume shortly before the engine responds because its frames cross a real socket.

use std::time::Duration;

use serde_json::{json, Value};
use support::{app, stream_to_end_paused_through, Arrival, MODEL};

use crate::support;

const COMMENT: &str = ": ping\n\n";
const PING: &str = "event: ping\ndata: {\"type\":\"ping\"}\n\n";
/// The engine's silence before its first token.
const SILENCE: Duration = Duration::from_millis(3500);
const INTERVAL: Duration = Duration::from_secs(1);
const BUDGET: Duration = Duration::from_secs(20);
/// The timer wheel's resolution: a timer fires on its deadline's millisecond.
const WHEEL: Duration = Duration::from_millis(1);

struct Endpoint {
    path: &'static str,
    body: Value,
    keep_alive: &'static str,
    end: &'static str,
}

fn endpoints() -> Vec<Endpoint> {
    vec![
        Endpoint {
            path: "/v1/chat/completions",
            body: json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": true,
                "max_tokens": 3,
            }),
            keep_alive: COMMENT,
            end: "data: [DONE]",
        },
        Endpoint {
            path: "/v1/completions",
            body: json!({"model": MODEL, "prompt": "Hello", "stream": true, "max_tokens": 3}),
            keep_alive: COMMENT,
            end: "data: [DONE]",
        },
        Endpoint {
            path: "/v1/responses",
            body: json!({
                "model": MODEL,
                "input": "Hello",
                "stream": true,
                "store": false,
                // The API's minimum; the held worker stops after three tokens anyway.
                "max_output_tokens": 16,
            }),
            keep_alive: COMMENT,
            end: "response.completed",
        },
        Endpoint {
            path: "/v1/messages",
            body: json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": true,
                "max_tokens": 3,
            }),
            keep_alive: PING,
            end: "message_stop",
        },
    ]
}

/// Early events accompany the headers, before any keep-alive. The first non-keep-alive
/// after a keep-alive marks the engine's first frame. Use order because the engine's
/// silence starts at the request, up to `slack` before the arrival clock starts at headers.
fn split_at_first_engine_frame<'a>(
    arrivals: &'a [Arrival],
    keep_alive: &str,
) -> (&'a [Arrival], &'a [Arrival]) {
    let first_keep_alive = arrivals
        .iter()
        .position(|arrival| arrival.text() == keep_alive);
    assert!(
        first_keep_alive.is_some(),
        "no keep-alive before the engine's first frame: {arrivals:#?}"
    );
    let searched_from = first_keep_alive.unwrap_or(arrivals.len());
    let first_frame = arrivals[searched_from..]
        .iter()
        .position(|arrival| arrival.text() != keep_alive)
        .map(|offset| searched_from + offset);
    assert!(
        first_frame.is_some(),
        "no frame of the engine's after the keep-alive frames: {arrivals:#?}"
    );
    arrivals.split_at(first_frame.unwrap_or(arrivals.len()))
}

fn keep_alives<'a>(arrivals: &'a [Arrival], keep_alive: &str) -> Vec<&'a Arrival> {
    arrivals
        .iter()
        .filter(|arrival| arrival.text() == keep_alive)
        .collect()
}

#[tokio::test]
async fn every_streaming_endpoint_carries_a_keep_alive_through_the_engine_s_silence() {
    let (app, server) = app(SILENCE, Some(INTERVAL.as_secs())).await;
    for endpoint in endpoints() {
        let read = stream_to_end_paused_through(
            &app,
            endpoint.path,
            endpoint.body.clone(),
            BUDGET,
            SILENCE,
        )
        .await;
        let arrivals = &read.arrivals;
        let (silence, flowing) = split_at_first_engine_frame(arrivals, endpoint.keep_alive);
        let during = keep_alives(silence, endpoint.keep_alive);
        // Count every whole interval before resumption, allowing for the rest of the silence.
        let at_least = read.resumed_at.as_millis() / INTERVAL.as_millis();
        let at_most = SILENCE.as_millis() / INTERVAL.as_millis();
        assert!(
            (at_least..=at_most).contains(&(during.len() as u128)),
            "{}: {} keep-alive frames during a {SILENCE:?} silence at a {INTERVAL:?} interval (the \
             clock resumed at {:?}, slack {:?}): {arrivals:#?}",
            endpoint.path,
            during.len(),
            read.resumed_at,
            read.slack
        );
        // On the paused clock, measure from the previous frame even if it carried data.
        for pair in silence.windows(2) {
            if pair[1].text() == endpoint.keep_alive && pair[1].at < read.resumed_at {
                let gap = pair[1].at.saturating_sub(pair[0].at);
                assert!(
                    gap >= INTERVAL && gap <= INTERVAL + WHEEL,
                    "{}: a keep-alive {gap:?} after the previous frame, not {INTERVAL:?}: {arrivals:#?}",
                    endpoint.path
                );
            }
        }
        // The timer may have been armed up to `slack` before the pause.
        if read.resumed_at >= INTERVAL {
            let first = during
                .first()
                .unwrap_or_else(|| {
                    panic!(
                        "{}: no keep-alive arrived in the silence, the first was due one interval \
                         after the headers: {arrivals:#?}",
                        endpoint.path
                    )
                })
                .at;
            assert!(
                first <= INTERVAL + WHEEL && first + read.slack >= INTERVAL,
                "{}: the first keep-alive at {first:?}, not one interval after the headers (slack \
                 {:?}): {arrivals:#?}",
                endpoint.path,
                read.slack
            );
        }
        assert!(
            keep_alives(flowing, endpoint.keep_alive).is_empty(),
            "{}: a keep-alive while deltas flow: {flowing:#?}",
            endpoint.path
        );
        let whole: String = arrivals.iter().map(Arrival::text).collect();
        assert!(
            read.eof && whole.contains(endpoint.end),
            "{}: the stream ends as before and the body closes (eof={}): {whole:?}",
            endpoint.path,
            read.eof
        );
        // A keep-alive must never split a data frame.
        for data in whole.lines().filter_map(|line| line.strip_prefix("data: ")) {
            assert!(
                data == "[DONE]" || serde_json::from_str::<Value>(data).is_ok(),
                "{}: a data line that is not JSON: {data:?}",
                endpoint.path
            );
        }
    }
    server.abort();
}

#[tokio::test]
async fn an_interval_of_zero_sends_nothing_through_the_silence() {
    let (app, server) = app(SILENCE, Some(0)).await;
    let endpoints = endpoints();
    let chat = &endpoints[0];
    let read =
        stream_to_end_paused_through(&app, chat.path, chat.body.clone(), BUDGET, SILENCE).await;
    let arrivals = &read.arrivals;
    assert!(
        keep_alives(arrivals, chat.keep_alive).is_empty(),
        "a keep-alive with the interval at zero: {arrivals:#?}"
    );
    // With keep-alive frames disabled, chat's first frame is due at the end of the engine's silence.
    let first = arrivals
        .first()
        .unwrap_or_else(|| {
            panic!(
                "no frame arrived within the budget (eof {}): the engine's frames were due at the \
                 end of its {SILENCE:?} silence",
                read.eof
            )
        })
        .at;
    assert!(
        first + read.slack + WHEEL >= SILENCE,
        "the engine's first frame at {first:?}, before the end of its {SILENCE:?} silence (slack \
         {:?}): {arrivals:#?}",
        read.slack
    );
    assert!(
        read.eof,
        "the stream ends as before and the body closes: {arrivals:#?}"
    );
    server.abort();
}
