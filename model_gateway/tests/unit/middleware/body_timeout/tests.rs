use std::convert::Infallible;

use axum::{body::to_bytes, http::HeaderValue, Router};
use futures::{stream, StreamExt};
use tokio::time::Instant;
use tower::ServiceExt;

use super::{super::request_start::RequestStarted, *};
use crate::middleware::{
    test_support::{echo_request, echo_route, json_of, ECHO_PATH},
    RequestBodyLimitLayer,
};

fn app(timeouts: RequestBodyTimeouts) -> Router {
    Router::new()
        .route(ECHO_PATH, echo_route())
        .layer(timeouts.layer())
}

fn timeouts(stall_secs: u64, total_secs: u64) -> RequestBodyTimeouts {
    RequestBodyTimeouts {
        stall: (stall_secs > 0).then(|| Duration::from_secs(stall_secs)),
        total: Duration::from_secs(total_secs),
        answers_too_large: true,
    }
}

fn trickle(frames: usize, interval: Duration) -> Body {
    Body::from_stream(stream::unfold(0usize, move |sent| async move {
        if sent == frames {
            return None;
        }
        tokio::time::sleep(interval).await;
        Some((Ok::<_, Infallible>(Bytes::from_static(b"x")), sent + 1))
    }))
}

async fn error_code(response: Response) -> String {
    let json = json_of(response).await;
    json["error"]["code"].as_str().unwrap().to_string()
}

#[tokio::test(start_paused = true)]
async fn a_complete_body_passes_through_untouched() {
    let response = app(timeouts(5, 60))
        .oneshot(echo_request(Body::from("payload")))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(&body[..], b"payload");
}

#[tokio::test(start_paused = true)]
async fn the_upload_wait_of_a_body_that_came_in_parts_is_what_its_read_waited() {
    const PAUSE: Duration = Duration::from_secs(2);
    const WAIT: Duration = Duration::from_secs(100);
    let app = || {
        Router::new()
            .route(
                ECHO_PATH,
                axum::routing::post(|body: Bytes| async move {
                    let stamp = RequestStarted::carried().expect("the request's stamp");
                    format!(
                        "{} {}",
                        body.len(),
                        stamp.less_upload_wait(WAIT).as_millis()
                    )
                }),
            )
            .layer(timeouts(5, 60).layer())
    };
    for (body, expected, what) in [
        (
            trickle(2, PAUSE),
            &b"2 96000"[..],
            "two bytes, the two pauses off the wait",
        ),
        (
            Body::from("ab"),
            &b"2 100000"[..],
            "a body that came whole takes nothing off",
        ),
    ] {
        let response = RequestStarted::now()
            .scope(app().oneshot(echo_request(body)))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let read = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(&read[..], expected, "{what}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_body_read_through_the_measure_outside_the_layer_adds_its_wait() {
    const PAUSE: Duration = Duration::from_secs(2);
    const WAIT: Duration = Duration::from_secs(100);
    for (body, expected) in [
        (trickle(2, PAUSE), Duration::from_secs(96)),
        (Body::from("ab"), WAIT),
    ] {
        let left = RequestStarted::now()
            .scope(async {
                let read = to_bytes(upload_measured(body), usize::MAX).await.unwrap();
                assert_eq!(read.len(), 2);
                RequestStarted::carried()
                    .expect("the request's stamp")
                    .less_upload_wait(WAIT)
            })
            .await;
        assert_eq!(left, expected);
    }
}

#[tokio::test(start_paused = true)]
async fn a_stalled_body_is_408_request_body_stalled() {
    let body = Body::from_stream(
        stream::iter([Ok::<_, Infallible>(Bytes::from_static(b"{\"partial\":"))])
            .chain(stream::pending()),
    );
    let started = Instant::now();
    let response = app(timeouts(5, 120))
        .oneshot(echo_request(body))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
    assert_eq!(error_code(response).await, REQUEST_BODY_STALLED);
    let waited = started.elapsed();
    assert!(
        waited >= Duration::from_secs(5) && waited < Duration::from_secs(6),
        "ended after {waited:?}, expected the 5 s stall timeout"
    );
}

#[tokio::test(start_paused = true)]
async fn a_trickling_body_is_cut_at_the_request_timeout() {
    let started = Instant::now();
    let response = app(timeouts(5, 20))
        .oneshot(echo_request(trickle(usize::MAX, Duration::from_secs(1))))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
    assert_eq!(error_code(response).await, REQUEST_BODY_TIMEOUT);
    let waited = started.elapsed();
    assert!(
        waited >= Duration::from_secs(20) && waited < Duration::from_secs(22),
        "ended after {waited:?}, expected the 20 s request timeout"
    );
}

#[tokio::test(start_paused = true)]
async fn time_before_this_layer_leaves_the_request_timeout_whole() {
    let started = Instant::now();
    let earlier = started
        .into_std()
        .checked_sub(Duration::from_secs(15))
        .expect("the clock has been running for fifteen seconds");
    let request = echo_request(trickle(usize::MAX, Duration::from_secs(1)));
    let response = RequestStarted::at(earlier)
        .scope(app(timeouts(5, 20)).oneshot(request))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
    assert_eq!(error_code(response).await, REQUEST_BODY_TIMEOUT);
    let waited = started.elapsed();
    assert!(
        waited >= Duration::from_secs(20) && waited < Duration::from_secs(22),
        "ended after {waited:?}, expected the whole 20 s request timeout from this layer"
    );
}

#[tokio::test(start_paused = true)]
async fn the_request_timeout_counts_from_the_wrap_not_from_the_first_read() {
    let wrapped_at = Instant::now();
    let (request, outcome) = timed(
        echo_request(trickle(usize::MAX, Duration::from_secs(1))),
        timeouts(0, 5),
    );
    tokio::time::sleep(Duration::from_secs(3)).await;
    let read = to_bytes(request.into_body(), usize::MAX).await;
    assert!(read.is_err(), "the body ends with the timeout's error");
    assert_eq!(outcome.load(Ordering::Acquire), TIMED_OUT);
    let waited = wrapped_at.elapsed();
    assert!(
        waited >= Duration::from_secs(5) && waited < Duration::from_secs(6),
        "cut {waited:?} after the wrap: the 5 s timeout counted from the wrap, not from the first read at 3 s"
    );
}

/// Only zero fails `request_timeout_secs` validation. Saturate on overflow for “no timeout”.
#[tokio::test(start_paused = true)]
async fn a_total_no_instant_can_hold_is_a_deadline_that_never_comes() {
    let (request, outcome) = timed(
        echo_request(trickle(3, Duration::from_secs(86_400 * 365))),
        timeouts(0, u64::MAX),
    );
    let read = to_bytes(request.into_body(), usize::MAX).await;
    assert_eq!(
        read.expect("three frames a year apart arrive whole"),
        Bytes::from_static(b"xxx")
    );
    assert_ne!(outcome.load(Ordering::Acquire), TIMED_OUT);
}

#[tokio::test(start_paused = true)]
async fn a_slow_but_moving_body_is_served() {
    let response = app(timeouts(5, 60))
        .oneshot(echo_request(trickle(4, Duration::from_secs(3))))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(&body[..], b"xxxx");
}

/// Multipart uploads use `stall_only` to allow long uploads while still detecting stalls.
#[tokio::test(start_paused = true)]
async fn the_stall_clock_alone_serves_a_moving_body_past_the_request_timeout() {
    let response = app(timeouts(5, 20).stall_only())
        .oneshot(echo_request(trickle(30, Duration::from_secs(1))))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(body.len(), 30);

    let stopped = Body::from_stream(stream::pending::<Result<Bytes, Infallible>>());
    let response = app(timeouts(5, 20).stall_only())
        .oneshot(echo_request(stopped))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
    assert_eq!(error_code(response).await, REQUEST_BODY_STALLED);
}

#[tokio::test(start_paused = true)]
async fn a_body_read_in_many_waits_holds_one_stall_timer() {
    let mut body = TimedBody::new(
        trickle(4, Duration::from_secs(3)),
        timeouts(5, 60),
        Arc::new(AtomicU8::new(0)),
    );
    let mut frames = 0;
    while let Some(frame) =
        std::future::poll_fn(|cx| http_body::Body::poll_frame(Pin::new(&mut body), cx)).await
    {
        assert!(frame.is_ok(), "a moving body reads each frame");
        frames += 1;
        let Some(timer) = body.stall_timer.as_ref() else {
            panic!("the stall timer of a body that waited is held past its frame");
        };
        assert_eq!(timer.deadline(), Instant::now() + Duration::from_secs(2));
    }
    assert_eq!(frames, 4);
}

#[tokio::test(start_paused = true)]
async fn stall_watchdog_off_leaves_the_request_timeout() {
    let body = Body::from_stream(stream::pending::<Result<Bytes, Infallible>>());
    let started = Instant::now();
    let response = app(timeouts(0, 10))
        .oneshot(echo_request(body))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
    assert_eq!(error_code(response).await, REQUEST_BODY_TIMEOUT);
    assert!(started.elapsed() >= Duration::from_secs(10));
}

/// The watchdog boxes the outer limit error beyond the extractors' search depth.
/// For that error, `answers_too_large` makes the layer override the handler's response with 413.
#[tokio::test(start_paused = true)]
async fn a_body_over_the_payload_limit_is_413_request_body_too_large() {
    let app = app(timeouts(5, 60)).layer(RequestBodyLimitLayer::new(8));
    let response = app
        .oneshot(echo_request(Body::from("more than eight bytes")))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(error_code(response).await, "request_body_too_large");
}

#[tokio::test(start_paused = true)]
async fn another_failed_read_keeps_the_handlers_answer() {
    let body = Body::from_stream(stream::iter([Err::<Bytes, _>(std::io::Error::other(
        "connection reset",
    ))]));
    let response = app(timeouts(5, 60))
        .oneshot(echo_request(body))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test(start_paused = true)]
async fn a_refused_body_is_read_to_its_end_within_its_bounds() {
    async fn waited(bounds: (u64, u64), reads: usize, request: Request<Body>) -> Duration {
        let started = Instant::now();
        timeouts(bounds.0, bounds.1)
            .discard_within(&Semaphore::new(reads), request)
            .await;
        started.elapsed()
    }
    let upload = |frames| echo_request(trickle(frames, Duration::from_secs(1)));
    let defaults = (300, 1800);
    assert_eq!(
        waited(defaults, 1, upload(10)).await,
        Duration::from_secs(10)
    );
    assert_eq!(waited(defaults, 1, upload(100)).await, REFUSED_BODY_TIMEOUT);
    // Shorter configured bounds hold, and with no read left the refusal answers at once.
    assert_eq!(waited((0, 5), 1, upload(10)).await, Duration::from_secs(5));
    let stalled = || echo_request(trickle(2, Duration::from_secs(4)));
    assert_eq!(
        waited((3, 1800), 1, stalled()).await,
        Duration::from_secs(3)
    );
    assert_eq!(
        waited((3, 1800), 1, upload(10)).await,
        Duration::from_secs(10)
    );
    assert_eq!(waited(defaults, 0, upload(10)).await, Duration::ZERO);
    // A read keeps its place until it ends: of two at once for one place, the second answers.
    let (place, started) = (Semaphore::new(1), Instant::now());
    let read = |request| timeouts(300, 1800).discard_within(&place, request);
    tokio::join!(read(upload(10)), async {
        read(upload(10)).await;
        assert_eq!(started.elapsed(), Duration::ZERO);
    });
    assert_eq!(started.elapsed(), Duration::from_secs(10));
    assert_eq!(place.available_permits(), 1);

    let mut expecting = upload(10);
    expecting
        .headers_mut()
        .insert(EXPECT, HeaderValue::from_static("100-continue"));
    assert_eq!(waited(defaults, 1, expecting).await, Duration::ZERO);
    let mut stream = upload(10);
    *stream.version_mut() = Version::HTTP_2;
    assert_eq!(waited(defaults, 1, stream).await, Duration::ZERO);
}
