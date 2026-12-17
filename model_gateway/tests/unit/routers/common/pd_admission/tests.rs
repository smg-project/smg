use std::sync::{
    atomic::{AtomicUsize, Ordering as AtomicOrdering},
    Mutex,
};

use axum::http::{header::RETRY_AFTER, StatusCode};
use futures::future::join_all;
use metrics_exporter_prometheus::PrometheusBuilder;
use openai_protocol::{
    model_card::ModelCard,
    worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
};
use smg_worker::{
    identity::basic::{ConnectionMode, WorkerType},
    test_support::no_health_check,
};

use super::*;
use crate::{
    middleware::test_support::json_of,
    routers::{
        common::retry::is_retryable_response,
        error::{extract_error_code_from_response, HEADER_X_SMG_ERROR_CODE},
        grpc::backend_client::BasicWorkerBuilder,
    },
};

async fn admit_alone(
    decode: &Arc<dyn Worker>,
    rooms: usize,
) -> Result<Option<PdAdmissionGuard>, Response> {
    let alone = || {
        decode
            .max_running_requests()
            .map(|window| (rooms, usize::from(window)))
    };
    admit_decode(decode, alone, "m", rooms).await
}

fn decode_worker(url: &str, window: Option<u16>) -> Arc<dyn Worker> {
    let mut labels = std::collections::HashMap::new();
    if let Some(window) = window {
        labels.insert("max_running_requests".to_string(), window.to_string());
    }
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .labels(labels)
            .health_config(no_health_check())
            .build(),
    )
}

/// One try with no wait claims a free room and holds nothing where the
/// window is full. It yields to an older place that is in line for the
/// room, so a dispatch that would move here passes no waiting request.
/// Where no window is reported the gate abstains.
#[test]
fn one_try_claims_now_or_holds_nothing() {
    let decode = decode_worker("grpc://one-try:9000", Some(1));
    let Tried::Claimed(claim) = try_admit_decode(&decode, 1) else {
        panic!("a free room is claimed");
    };
    assert_eq!(decode.pd_admitted(), 1);
    assert!(matches!(try_admit_decode(&decode, 1), Tried::Full));
    assert_eq!(decode.pd_waiting_rooms(), 0, "the try left its place");

    // A request waits for the room, and the room frees: the try yields.
    let waiting = decode.pd_enqueue(1);
    drop(claim);
    assert_eq!(decode.pd_admitted(), 0);
    assert!(matches!(try_admit_decode(&decode, 1), Tried::Full));
    assert_eq!(decode.pd_admitted(), 0);
    decode.pd_dequeue(waiting);
    assert!(matches!(try_admit_decode(&decode, 1), Tried::Claimed(_)));
    assert_eq!(
        decode.pd_admitted(),
        0,
        "a claim dropped gives its room back"
    );

    let open = decode_worker("grpc://no-window:9000", None);
    assert!(matches!(try_admit_decode(&open, 1), Tried::NoWindow));
}

/// The selection's read of the gate: a worker without a window always
/// has a room (the gate abstains there); with one, the rooms claimed and
/// the rooms the waiting places need both take from it.
#[tokio::test]
async fn a_free_room_is_one_no_claim_and_no_waiting_place_has_taken() {
    assert!(has_free_room(
        decode_worker("grpc://127.0.0.1:9910", None).as_ref()
    ));
    let decode = decode_worker("grpc://127.0.0.1:9911", Some(2));
    assert!(has_free_room(decode.as_ref()));
    let first = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");
    assert!(has_free_room(decode.as_ref()), "one of two rooms is free");
    let place = decode.pd_enqueue(1);
    assert!(
        !has_free_room(decode.as_ref()),
        "the free room is spoken for by the waiting place"
    );
    decode.pd_dequeue(place);
    assert!(has_free_room(decode.as_ref()), "the place gave it back");
    let second = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");
    assert!(!has_free_room(decode.as_ref()), "the window is full");
    drop(first);
    assert!(
        has_free_room(decode.as_ref()),
        "a released room is free again"
    );
    drop(second);
}

/// A wide place ahead counts every room it needs: the gate itself would
/// let a narrower newcomer pass it, the selection answers no, and the
/// request goes to a sibling with a room when there is one.
#[test]
fn a_waiting_batch_counts_every_room_it_needs() {
    let decode = decode_worker("grpc://127.0.0.1:9912", Some(4));
    let batch = decode.pd_enqueue(3);
    assert_eq!(decode.pd_waiting_rooms(), 3);
    assert!(
        has_free_room(decode.as_ref()),
        "one room beyond the batch's three"
    );
    let behind = decode.pd_enqueue(2);
    assert!(!has_free_room(decode.as_ref()));
    decode.pd_dequeue(behind);
    decode.pd_dequeue(batch);
    decode.pd_dequeue(batch);
    assert_eq!(
        decode.pd_waiting_rooms(),
        0,
        "a place given back twice counts once"
    );
    assert!(has_free_room(decode.as_ref()));
}

/// An engine that reports no window keeps the pre-gate behavior: dispatch,
/// however deep the gateway's in-flight count already is.
#[tokio::test]
async fn unknown_window_never_waits_or_sheds() {
    let decode = decode_worker("grpc://127.0.0.1:9901", None);
    for _ in 0..1_000 {
        decode.increment_load();
    }
    let admission = admit_alone(&decode, 1).await.expect("no shed");
    assert!(admission.is_none(), "an unreported window claims nothing");
    assert_eq!(decode.pd_admitted(), 0);
}

/// Below the window there is nothing to wait for — but the room is still
/// claimed, and released with the guard.
#[tokio::test(start_paused = true)]
async fn a_free_window_admits_without_waiting_and_releases_on_drop() {
    let decode = decode_worker("grpc://127.0.0.1:9902", Some(4));
    let started = Instant::now();
    let admission = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");
    assert_eq!(
        started.elapsed(),
        Duration::ZERO,
        "no wait below the window"
    );
    assert_eq!(decode.pd_admitted(), 1, "admission claims its room");

    drop(admission);
    assert_eq!(decode.pd_admitted(), 0, "the claim releases with the guard");
}

/// The claim, not a read, is what bounds the window: N requests racing a
/// window of one must produce exactly one admission, and the loser sheds.
#[tokio::test(start_paused = true)]
async fn concurrent_requests_never_exceed_a_window_of_one() {
    set_pd_admission_wait_secs(1);
    let decode = decode_worker("grpc://127.0.0.1:9903", Some(1));

    let live = AtomicUsize::new(0);
    let peak = AtomicUsize::new(0);
    let attempts = (0..8).map(|_| async {
        let outcome = admit_alone(&decode, 1).await;
        if outcome.as_ref().is_ok_and(Option::is_some) {
            let now = live.fetch_add(1, AtomicOrdering::SeqCst) + 1;
            peak.fetch_max(now, AtomicOrdering::SeqCst);
            // Hold the claim past every other attempt's deadline.
            tokio::time::sleep(Duration::from_secs(5)).await;
            live.fetch_sub(1, AtomicOrdering::SeqCst);
        }
        outcome
    });
    let outcomes = join_all(attempts).await;

    let admitted = outcomes
        .iter()
        .filter(|outcome| outcome.as_ref().is_ok_and(Option::is_some))
        .count();
    assert_eq!(admitted, 1, "a window of one admits exactly one request");
    assert_eq!(peak.load(AtomicOrdering::SeqCst), 1, "never two at once");
    assert_eq!(
        outcomes.iter().filter(|o| o.is_err()).count(),
        7,
        "every request that could not claim a room is shed"
    );
    set_pd_admission_wait_secs(DEFAULT_PD_ADMISSION_WAIT_SECS);
}

/// A batched plan claims one room per sub-request, so its siblings cannot
/// slip past a gate that only ever checked for one.
#[tokio::test(start_paused = true)]
async fn a_batched_plan_claims_one_room_per_sub_request() {
    set_pd_admission_wait_secs(1);
    let decode = decode_worker("grpc://127.0.0.1:9904", Some(4));

    let batch = admit_alone(&decode, 4)
        .await
        .expect("no shed")
        .expect("a claim");
    assert_eq!(decode.pd_admitted(), 4, "one room per sub-request");

    // The window is now full: a single-room request must shed, not slip in.
    assert!(
        admit_alone(&decode, 1).await.is_err(),
        "a full window admits nothing more"
    );

    drop(batch);
    assert!(admit_alone(&decode, 1).await.is_ok());
    set_pd_admission_wait_secs(DEFAULT_PD_ADMISSION_WAIT_SECS);
}

#[tokio::test(start_paused = true)]
async fn a_plan_wider_than_the_window_is_refused_at_once_without_retry_after() {
    let code = "pd_request_wider_than_decode_window";
    let decode = decode_worker("grpc://127.0.0.1:9905", Some(4));
    let started = Instant::now();

    // Five rooms on this decode; the widest decode that could serve the
    // request runs another runtime, which needs ten of its eight.
    let response = admit_decode(&decode, || Some((10, 8)), "m", 5)
        .await
        .expect_err("refused");

    assert_eq!(started.elapsed(), Duration::ZERO);
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(extract_error_code_from_response(&response), code);
    assert_eq!(response.headers()[HEADER_X_SMG_ERROR_CODE], code);
    assert!(response.headers().get(RETRY_AFTER).is_none());
    assert!(!is_retryable_response(&response));
    let body = json_of(response).await;
    assert_eq!(body["error"]["code"], code);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    let message = body["error"]["message"].as_str().expect("error message");
    for detail in [
        "model 'm'",
        "needs 10 concurrent requests on the widest decode that can serve it",
        "at most 8 concurrent requests",
        "Split it into smaller requests",
    ] {
        assert!(
            message.contains(detail),
            "missing {detail:?} in {message:?}"
        );
    }
    assert_eq!(decode.pd_admitted(), 0, "a refusal claims nothing");
    assert_eq!(decode.pd_waiting_rooms(), 0, "a refusal takes no place");
}

#[tokio::test]
async fn a_plan_wider_than_the_window_on_arrival_takes_no_place() {
    let decode = decode_worker("grpc://wide-on-arrival:9000", Some(1));
    let before = decode.pd_enqueue(1);
    decode.pd_dequeue(before);

    let refused = admit_alone(&decode, 2).await;

    assert!(refused.is_err(), "two rooms never fit a window of one");
    assert_eq!(decode.pd_enqueue(1), before + 1, "a place was taken");
}

#[tokio::test(start_paused = true)]
async fn only_a_503_increments_both_admission_shed_counters() {
    for (window, busy, never_fits, expected) in [
        (Some(4), 0, Some((5, 4)), Err(StatusCode::BAD_REQUEST)),
        (Some(4), 4, Some((5, 4)), Err(StatusCode::BAD_REQUEST)),
        (Some(4), 0, None, Err(StatusCode::SERVICE_UNAVAILABLE)),
        (Some(5), 0, Some((5, 4)), Ok(5)),
        (
            Some(5),
            1,
            Some((5, 4)),
            Err(StatusCode::SERVICE_UNAVAILABLE),
        ),
        (Some(8), 0, Some((5, 4)), Ok(5)),
        (Some(8), 3, Some((5, 4)), Ok(5)),
        (
            Some(8),
            4,
            Some((5, 4)),
            Err(StatusCode::SERVICE_UNAVAILABLE),
        ),
        (Some(0), 0, Some((5, 4)), Ok(0)),
        (None, 0, Some((5, 4)), Ok(0)),
    ] {
        let decode = decode_worker("grpc://127.0.0.1:9915", window);
        let _held = if busy == 0 {
            None
        } else {
            admit_alone(&decode, busy).await.expect("initial claim")
        };
        let ask = || {
            assert_eq!(window, Some(4), "only an oversized plan asks");
            never_fits
        };
        let recorder = PrometheusBuilder::new().build_recorder();
        let result = {
            let _guard = metrics::set_default_local_recorder(&recorder);
            admit_decode(&decode, ask, "m", 5).await
        };
        let shed = expected == Err(StatusCode::SERVICE_UNAVAILABLE);
        let outcome = match &result {
            Ok(Some(_)) => Ok(decode.pd_admitted() - busy),
            Ok(None) => Ok(0),
            Err(response) => {
                assert_eq!(response.headers().contains_key(RETRY_AFTER), shed);
                assert!(!is_retryable_response(response));
                Err(response.status())
            }
        };
        assert_eq!(
            outcome, expected,
            "window {window:?}, busy {busy}, never fits {never_fits:?}"
        );
        let rendered = recorder.handle().render();
        for (name, sample) in [
            ("smg_pd_admission_sheds_total", " 1"),
            (
                "smg_worker_overload_shed_total",
                r#"{stage="pd_admission"} 1"#,
            ),
        ] {
            let recorded = rendered.lines().find_map(|line| line.strip_prefix(name));
            assert_eq!(
                recorded,
                shed.then_some(sample),
                "{name}, window {window:?}, busy {busy}, never fits {never_fits:?}"
            );
        }
        drop(result);
        assert_eq!(decode.pd_admitted(), busy);
        assert_eq!(decode.pd_waiting_rooms(), 0);
    }
}

#[tokio::test]
async fn the_http_response_counter_identifies_a_plan_wider_than_the_window() {
    use std::convert::Infallible;

    use axum::{body::Body, extract::Request};
    use tower::{service_fn, Layer, ServiceExt};

    use crate::{
        middleware::HttpMetricsLayer,
        observability::{
            inflight_tracker::InFlightRequestTracker, metrics::test_support::assert_metric,
        },
    };

    let decode = decode_worker("grpc://127.0.0.1:9916", Some(4));
    let gate = service_fn(|_| async {
        let refusal = admit_alone(&decode, 5).await.expect_err("too wide");
        Ok::<_, Infallible>(refusal)
    });
    let recorder = PrometheusBuilder::new().build_recorder();
    let _recording = metrics::set_default_local_recorder(&recorder);
    let response = HttpMetricsLayer::new(InFlightRequestTracker::new())
        .layer(gate)
        .oneshot(Request::new(Body::empty()))
        .await
        .expect("the gate answers");
    json_of(response).await;
    assert_metric(
        &recorder.handle().render(),
        "smg_http_responses_total",
        &[
            r#"status_code="400""#,
            r#"error_code="pd_request_wider_than_decode_window""#,
        ],
        "1",
    );
}

/// A room freeing mid-wait releases the request instead of shedding it.
#[tokio::test(start_paused = true)]
async fn a_freed_room_admits_the_waiting_request() {
    let claimed = AtomicUsize::new(1);
    let free_a_room = async {
        tokio::time::sleep(Duration::from_millis(500)).await;
        claimed.store(0, AtomicOrdering::SeqCst);
    };
    let gate = claim_within(Duration::from_secs(30), None, || {
        match claimed.compare_exchange(0, 1, AtomicOrdering::SeqCst, AtomicOrdering::SeqCst) {
            Ok(_) => Try::Claimed,
            Err(_) => Try::Full,
        }
    });

    let ((), claim) = tokio::join!(free_a_room, gate);

    assert_eq!(claim, Claim::Waited);
}

/// A one-rank load record that states `window`.
fn stating(window: i32) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            max_running_requests: window,
            ..Default::default()
        }],
        ..Default::default()
    }
}

/// A record that narrows the window while a request waits binds its claim,
/// and the shed names the window it was refused under.
#[tokio::test(start_paused = true)]
async fn a_window_narrowed_while_a_request_waits_binds_its_claim() {
    let decode = decode_worker("http://d-narrowed:8000", None);
    decode.record_running_window(&stating(2));
    let first = admit_alone(&decode, 1).await;
    let _second = admit_alone(&decode, 1).await;

    let narrow_then_free = async {
        tokio::task::yield_now().await;
        decode.record_running_window(&stating(1));
        drop(first);
    };
    let (claim, ()) = tokio::join!(admit_alone(&decode, 1), narrow_then_free);

    let body = json_of(claim.expect_err("one room held under a window of one")).await;
    let message = body["error"]["message"].as_str().expect("error message");
    assert!(
        message.ends_with("within its running window of 1"),
        "{message:?}"
    );
}

/// A waiting plan that a narrowed window can no longer fit is answered at
/// once, as it would have been on arrival, not at the end of the wait.
#[tokio::test(start_paused = true)]
async fn a_plan_a_narrowed_window_cannot_fit_stops_waiting_at_once() {
    let decode = decode_worker("http://d-narrowed-wide:8000", None);
    decode.record_running_window(&stating(2));
    let _held = admit_alone(&decode, 1).await;
    let started = Instant::now();

    let narrow = async {
        tokio::task::yield_now().await;
        decode.record_running_window(&stating(1));
    };
    let (refused, ()) = tokio::join!(admit_alone(&decode, 2), narrow);

    let response = refused.expect_err("two rooms never fit a window of one");
    assert!(
        started.elapsed() < admission_wait(),
        "{:?}",
        started.elapsed()
    );
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(decode.pd_waiting_rooms(), 0, "the place is given back");
}

/// A try is decided by the newest window it reads: a claim holds only if
/// the window read after it is no narrower, else the try runs again on that
/// reading, which may find the plan wider than the window.
#[test]
fn a_try_is_decided_by_the_newest_window_it_reads() {
    for (held, rooms, readings, tried, window) in [
        (0, 1, &[2, 2][..], Try::Claimed, 2),
        (0, 1, &[2, 3][..], Try::Claimed, 2),
        (0, 1, &[2, 1, 1][..], Try::Claimed, 1),
        (1, 1, &[2, 1][..], Try::Full, 1),
        (2, 1, &[2][..], Try::Full, 2),
        (0, 2, &[2, 1][..], Try::Wider, 1),
        (0, 2, &[1][..], Try::Wider, 1),
    ] {
        let decode = decode_worker("http://d-reread:8000", None);
        assert!(decode.try_admit_pd(held, 2));
        let mut reads = readings.iter().copied();
        let place = Place::take(decode.as_ref(), rooms);
        let decided = place.claim(rooms, || reads.next().expect("a reading"));
        drop(place);
        let claimed = matches!(tried, Try::Claimed);
        assert_eq!(
            (decided, decode.pd_admitted()),
            ((tried, window), held + if claimed { rooms } else { 0 }),
            "{held} held, {rooms} rooms, readings {readings:?}"
        );
        assert_eq!(reads.next(), None, "every reading is taken");
    }
}

/// A window that never frees sheds at the deadline, not before it.
#[tokio::test(start_paused = true)]
async fn a_full_window_sheds_at_the_deadline() {
    let started = Instant::now();
    let claim = claim_within(Duration::from_secs(30), None, || Try::Full).await;
    assert_eq!(claim, Claim::Refused);
    assert!(
        started.elapsed() >= Duration::from_secs(30),
        "the shed must wait out the whole admission window, waited {:?}",
        started.elapsed()
    );
}

/// A zero wait is the "shed immediately" setting: no sleep, no admission.
#[tokio::test(start_paused = true)]
async fn a_zero_wait_sheds_without_sleeping() {
    let started = Instant::now();
    let claim = claim_within(Duration::ZERO, None, || Try::Full).await;
    assert_eq!(claim, Claim::Refused);
    assert_eq!(started.elapsed(), Duration::ZERO);
}

/// A decode worker that reports no window is announced once, as a WARN,
/// with the gauge at zero; one that reports a window publishes it.
#[tokio::test]
async fn an_unreported_window_is_announced_and_published_as_zero() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    use crate::observability::metrics::test_support::render_with_recorder;

    let rendered = render_with_recorder(|| {
        announce_decode_window(decode_worker("grpc://127.0.0.1:9907", None).as_ref());
        announce_decode_window(decode_worker("grpc://127.0.0.1:9908", Some(64)).as_ref());
    });
    logs.assert(|lines: &[&str]| {
        let warned: Vec<&&str> = lines
            .iter()
            .filter(|line| line.contains("PD admission is off for this decode worker"))
            .collect();
        match warned.as_slice() {
            [line]
                if line.contains("grpc://127.0.0.1:9907")
                    && line.contains("--disable-load-monitoring") =>
            {
                Ok(())
            }
            _ => Err(format!(
                "one warning, for the worker without a window, naming the flag under which \
                 no record may come, expected: {warned:?}"
            )),
        }
    });
    for (worker, value) in [("9907", " 0"), ("9908", " 64")] {
        let line = rendered
            .lines()
            .find(|line| {
                line.starts_with("smg_pd_admission_window{")
                    && line.contains(&format!("worker=\"grpc://127.0.0.1:{worker}\""))
            })
            .unwrap_or_else(|| panic!("no window gauge for {worker}:\n{rendered}"));
        assert!(line.ends_with(value), "{line}");
    }
}

/// A load record that states the window of a decode worker without a label
/// moves its gauge from zero to that window.
#[test]
fn a_window_a_record_states_moves_the_gauge() {
    use crate::observability::metrics::test_support::render_with_recorder;

    let decode = decode_worker("grpc://127.0.0.1:9910", None);
    let rendered = render_with_recorder(|| {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime");
        runtime.block_on(async {
            announce_decode_window(decode.as_ref());
            decode.record_running_window(&stating(8));
            // The publisher, woken by the move, runs before this test resumes.
            tokio::task::yield_now().await;
        });
    });
    let line = rendered
        .lines()
        .find(|line| line.starts_with("smg_pd_admission_window{") && line.contains(":9910\""))
        .unwrap_or_else(|| panic!("no window gauge:\n{rendered}"));
    assert!(line.ends_with(" 8"), "{line}");
}

/// A rebuilt decode worker's gauge follows the window of the new object,
/// which the gate reads, not that of the object it replaced.
#[test]
fn the_gauge_follows_the_window_of_a_rebuilt_decode() {
    use crate::observability::metrics::test_support::render_with_recorder;

    let decode = decode_worker("grpc://127.0.0.1:9911", None);
    let rendered = render_with_recorder(|| {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime");
        runtime.block_on(async {
            announce_decode_window(decode.as_ref());
            let rebuilt: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::carrying(&decode).build());
            follow_rebuilt_decode_window(rebuilt.as_ref());
            rebuilt.record_running_window(&stating(8));
            tokio::task::yield_now().await;
        });
    });
    let line = rendered
        .lines()
        .find(|line| line.starts_with("smg_pd_admission_window{") && line.contains(":9911\""))
        .unwrap_or_else(|| panic!("no window gauge:\n{rendered}"));
    assert!(line.ends_with(" 8"), "{line}");
}

/// Only decode workers carry the gate's window; a prefill worker without
/// one is not announced.
#[test]
fn only_decode_workers_are_announced() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    use crate::observability::metrics::test_support::render_with_recorder;

    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9909")
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    let rendered = render_with_recorder(|| announce_decode_window(prefill.as_ref()));
    assert!(!logs.contain("PD admission is off"));
    assert!(!rendered.contains("smg_pd_admission_window{"), "{rendered}");
}

/// A room that frees goes to the request that has waited longest. With
/// the window full and two requests waiting, a newcomer that tries in the
/// instant the room frees — before either sleeping waiter wakes — claims
/// nothing: the first waiter is admitted, then the second, then the
/// newcomer.
#[tokio::test(start_paused = true)]
async fn a_freed_room_goes_to_the_oldest_waiter_not_to_a_newcomer() {
    let decode = decode_worker("grpc://127.0.0.1:9910", Some(1));
    let order = Mutex::new(Vec::new());
    let holder = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");

    // Arrive after `at`; once admitted, hold the room a moment so who
    // comes next is observable.
    async fn arrive(
        decode: &Arc<dyn Worker>,
        order: &Mutex<Vec<&'static str>>,
        name: &'static str,
        at: Duration,
    ) {
        tokio::time::sleep(at).await;
        let admission = admit_alone(decode, 1)
            .await
            .expect("no shed")
            .expect("a claim");
        order.lock().unwrap().push(name);
        tokio::time::sleep(Duration::from_millis(10)).await;
        drop(admission);
    }
    // The room frees at 20 ms, and the newcomer tries in that same
    // instant: well inside both waiters' retry interval.
    let free_the_room = async {
        tokio::time::sleep(Duration::from_millis(20)).await;
        drop(holder);
    };
    tokio::time::timeout(
        Duration::from_secs(5),
        futures::future::join4(
            arrive(&decode, &order, "first waiter", Duration::ZERO),
            arrive(&decode, &order, "second waiter", Duration::from_millis(10)),
            free_the_room,
            arrive(&decode, &order, "newcomer", Duration::from_millis(20)),
        ),
    )
    .await
    .expect("everyone is admitted well within the budget");

    assert_eq!(
        *order.lock().unwrap(),
        ["first waiter", "second waiter", "newcomer"],
        "rooms are handed out in arrival order"
    );
    assert_eq!(decode.pd_admitted(), 0);
}

/// A dispatch that stops waiting (its client went away) gives its place
/// back: the waiter behind it is served when the room frees, not left
/// behind a place nobody holds until the budget sheds it.
#[tokio::test(start_paused = true)]
async fn a_waiter_that_stops_waiting_gives_its_place_to_the_next() {
    let decode = decode_worker("grpc://127.0.0.1:9911", Some(1));
    let holder = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");

    // Both take their places with the window full; then the first is
    // dropped mid-wait.
    let mut abandoned = Box::pin(admit_alone(&decode, 1));
    assert!(futures::poll!(abandoned.as_mut()).is_pending());
    let mut behind = Box::pin(admit_alone(&decode, 1));
    assert!(futures::poll!(behind.as_mut()).is_pending());
    drop(abandoned);

    drop(holder);
    let started = Instant::now();
    let admission = tokio::time::timeout(Duration::from_secs(5), behind)
        .await
        .expect("served, not stuck behind a place nobody holds")
        .expect("no shed")
        .expect("a claim");
    assert_eq!(
        started.elapsed(),
        Duration::ZERO,
        "woken by the release, not served at a later retry"
    );
    drop(admission);
}

/// A room released wakes the oldest waiter at once: it claims without
/// waiting for its next retry, so a freed room does not idle under a full
/// window.
#[tokio::test(start_paused = true)]
async fn a_released_room_wakes_the_oldest_waiter_at_once() {
    let decode = decode_worker("grpc://127.0.0.1:9913", Some(1));
    let holder = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");
    let mut waiter = Box::pin(admit_alone(&decode, 1));
    assert!(
        futures::poll!(waiter.as_mut()).is_pending(),
        "the window is full"
    );

    drop(holder);
    let started = Instant::now();
    let admission = waiter.await.expect("no shed").expect("a claim");
    assert_eq!(
        started.elapsed(),
        Duration::ZERO,
        "woken by the release, not by the retry interval"
    );
    drop(admission);
}

/// A request that needs more rooms than are free does not hold back the
/// narrower requests behind it: they take the rooms that free one at a
/// time, and the wide request claims when its rooms are free together.
#[tokio::test(start_paused = true)]
async fn a_wide_request_at_the_front_does_not_hold_back_the_narrow_ones_behind_it() {
    let decode = decode_worker("grpc://127.0.0.1:9914", Some(2));
    let first_room = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");
    let second_room = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");

    // The wide request is the oldest waiter, a narrow one behind it.
    let mut wide = Box::pin(admit_alone(&decode, 2));
    assert!(futures::poll!(wide.as_mut()).is_pending());
    let mut narrow = Box::pin(admit_alone(&decode, 1));
    assert!(futures::poll!(narrow.as_mut()).is_pending());

    // One room frees: the narrow request takes it, the wide one waits on.
    drop(first_room);
    let narrow = tokio::time::timeout(Duration::from_secs(5), narrow)
        .await
        .expect("the narrow request is not held back by the wide one")
        .expect("no shed")
        .expect("a claim");
    assert!(
        futures::poll!(wide.as_mut()).is_pending(),
        "two rooms are not free together yet"
    );
    assert_eq!(decode.pd_admitted(), 2);

    // The other held room frees: still one room free, the wide one waits.
    drop(second_room);
    assert!(futures::poll!(wide.as_mut()).is_pending());

    // The narrow request ends: its rooms are free together, it claims.
    drop(narrow);
    let wide = tokio::time::timeout(Duration::from_secs(5), wide)
        .await
        .expect("the wide request claims once its rooms are free together")
        .expect("no shed")
        .expect("a claim");
    assert_eq!(decode.pd_admitted(), 2);
    drop(wide);
}

/// The budget is still the bound: a waiter whose room never frees sheds
/// at the deadline, and its place goes with it, so the next request that
/// finds the room free claims it at once.
#[tokio::test(start_paused = true)]
async fn the_shed_at_the_deadline_gives_the_place_back() {
    set_pd_admission_wait_secs(1);
    let decode = decode_worker("grpc://127.0.0.1:9912", Some(1));
    let holder = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");

    let started = Instant::now();
    let response = admit_alone(&decode, 1)
        .await
        .expect_err("a room that never frees sheds");
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(
        started.elapsed() >= Duration::from_secs(1),
        "the shed waits out the budget"
    );

    drop(holder);
    let started = Instant::now();
    let admission = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");
    assert_eq!(
        started.elapsed(),
        Duration::ZERO,
        "a shed waiter holds no place"
    );
    drop(admission);
    set_pd_admission_wait_secs(DEFAULT_PD_ADMISSION_WAIT_SECS);
}

/// The shed is the overload guard's 503, terminal for the retry layer and
/// carrying the client's pacing hint.
#[tokio::test(start_paused = true)]
async fn the_shed_is_the_overload_503_with_retry_after() {
    set_pd_admission_wait_secs(1);
    let decode = decode_worker("grpc://127.0.0.1:9906", Some(2));
    assert!(decode.try_admit_pd(2, 2), "fill the window");

    let response = admit_alone(&decode, 1)
        .await
        .expect_err("a full window sheds");
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&response),
        "worker_overload_protection_shed"
    );
    assert!(
        response
            .headers()
            .get(RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok())
            .is_some_and(|secs| secs >= 1),
        "Retry-After must carry whole seconds"
    );
    assert!(
        !is_retryable_response(&response),
        "the wait already outlived any backoff a retry would add"
    );
    set_pd_admission_wait_secs(DEFAULT_PD_ADMISSION_WAIT_SECS);
}

fn metric_value(rendered: &str, name: &str) -> Option<f64> {
    rendered.lines().find_map(|line| {
        line.strip_prefix(name)?
            .strip_prefix(' ')?
            .trim()
            .parse::<f64>()
            .ok()
    })
}

/// Concurrent arrivals against an uncontended decode window count zero waits,
/// while a request that waits on a full window counts exactly one.
#[test]
fn uncontended_concurrent_arrivals_count_zero_waits_while_a_contended_one_counts_one() {
    use std::sync::Barrier;

    let recorder = PrometheusBuilder::new().build_recorder();
    let decode = decode_worker("grpc://127.0.0.1:9920", Some(64));
    let threads = 8;
    let rounds = 200;
    let start = Barrier::new(threads);
    let release = Barrier::new(threads);

    let failures = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let decode = Arc::clone(&decode);
            let recorder = &recorder;
            let start = &start;
            let release = &release;
            let failures = &failures;
            scope.spawn(move || {
                let _guard = metrics::set_default_local_recorder(recorder);
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_time()
                    .build()
                    .expect("runtime");
                for _ in 0..rounds {
                    start.wait();
                    let guard = match rt.block_on(admit_alone(&decode, 1)) {
                        Ok(Some(guard)) => Some(guard),
                        _ => {
                            failures.fetch_add(1, Ordering::Relaxed);
                            None
                        }
                    };
                    release.wait();
                    drop(guard);
                }
            });
        }
    });
    assert_eq!(
        failures.load(Ordering::Relaxed),
        0,
        "uncontended concurrent arrivals must claim without shedding"
    );

    let rendered = recorder.handle().render();
    assert_eq!(
        metric_value(&rendered, "smg_pd_admission_waits_total"),
        None,
        "uncontended concurrent arrivals must not record waits:\n{rendered}"
    );
    assert_eq!(
        metric_value(&rendered, "smg_pd_admission_queued"),
        None,
        "uncontended arrivals must not enter the queue:\n{rendered}"
    );
    assert_eq!(
        metric_value(&rendered, "smg_pd_admission_wait_seconds_count"),
        None,
        "uncontended arrivals must not record wait durations:\n{rendered}"
    );

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .start_paused(true)
        .build()
        .expect("runtime");
    rt.block_on(async {
        let _guard = metrics::set_default_local_recorder(&recorder);
        let one = decode_worker("grpc://127.0.0.1:9921", Some(1));
        let holder = admit_alone(&one, 1)
            .await
            .expect("no shed")
            .expect("a claim");
        let mut waiter = Box::pin(admit_alone(&one, 1));
        assert!(futures::poll!(waiter.as_mut()).is_pending());
        drop(holder);
        let admitted = waiter.await.expect("no shed").expect("a claim");
        drop(admitted);
    });

    let rendered = recorder.handle().render();
    assert_eq!(
        metric_value(&rendered, "smg_pd_admission_waits_total"),
        Some(1.0),
        "a contended arrival must count exactly one wait:\n{rendered}"
    );
}

/// The wait-duration histogram observes held requests and the queued gauge
/// rises and falls across workers as requests enter and leave the queue.
#[tokio::test(start_paused = true)]
async fn wait_histogram_and_queued_gauge_track_held_requests() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let decode_a = decode_worker("grpc://127.0.0.1:9922", Some(1));
    let decode_b = decode_worker("grpc://127.0.0.1:9923", Some(1));

    let holder_a = admit_alone(&decode_a, 1)
        .await
        .expect("no shed")
        .expect("a claim");
    let holder_b = admit_alone(&decode_b, 1)
        .await
        .expect("no shed")
        .expect("a claim");

    let rendered = recorder.handle().render();
    assert_eq!(metric_value(&rendered, "smg_pd_admission_queued"), None);
    assert_eq!(
        metric_value(&rendered, "smg_pd_admission_wait_seconds_count"),
        None
    );

    let mut waiter_a = Box::pin(admit_alone(&decode_a, 1));
    assert!(futures::poll!(waiter_a.as_mut()).is_pending());
    assert_eq!(
        metric_value(&recorder.handle().render(), "smg_pd_admission_queued"),
        Some(1.0)
    );

    let mut waiter_b = Box::pin(admit_alone(&decode_b, 1));
    assert!(futures::poll!(waiter_b.as_mut()).is_pending());
    assert_eq!(
        metric_value(&recorder.handle().render(), "smg_pd_admission_queued"),
        Some(2.0)
    );

    tokio::time::advance(Duration::from_millis(100)).await;
    drop(waiter_b);
    let rendered = recorder.handle().render();
    assert_eq!(
        metric_value(&rendered, "smg_pd_admission_queued"),
        Some(1.0)
    );
    assert_eq!(
        metric_value(&rendered, "smg_pd_admission_wait_seconds_count"),
        Some(1.0)
    );
    let sum_after_cancel =
        metric_value(&rendered, "smg_pd_admission_wait_seconds_sum").expect("wait sum");
    assert!(
        (sum_after_cancel - 0.1).abs() < 1e-3,
        "expected ~0.1s wait sum after cancel, got {sum_after_cancel}"
    );

    tokio::time::advance(Duration::from_millis(250)).await;
    drop(holder_a);
    let admitted_a = waiter_a.await.expect("no shed").expect("a claim");
    let rendered = recorder.handle().render();
    assert_eq!(
        metric_value(&rendered, "smg_pd_admission_queued"),
        Some(0.0)
    );
    assert_eq!(
        metric_value(&rendered, "smg_pd_admission_wait_seconds_count"),
        Some(2.0)
    );
    let sum_after_admit =
        metric_value(&rendered, "smg_pd_admission_wait_seconds_sum").expect("wait sum");
    assert!(
        (sum_after_admit - 0.45).abs() < 1e-3,
        "expected ~0.45s wait sum after admit, got {sum_after_admit}"
    );

    // Shedding at the deadline also leaves the queue and records the wait.
    let started = Instant::now();
    let shed = admit_alone(&decode_b, 1).await;
    let waited = started.elapsed().as_secs_f64();
    assert!(shed.is_err());
    let rendered = recorder.handle().render();
    assert_eq!(
        metric_value(&rendered, "smg_pd_admission_queued"),
        Some(0.0)
    );
    assert_eq!(
        metric_value(&rendered, "smg_pd_admission_wait_seconds_count"),
        Some(3.0)
    );
    let sum_after_shed =
        metric_value(&rendered, "smg_pd_admission_wait_seconds_sum").expect("wait sum");
    assert!(
        waited > 0.0 && (sum_after_shed - sum_after_admit - waited).abs() < 1e-3,
        "expected the shed's {waited}s wait in the sum, got {sum_after_shed}"
    );

    drop(admitted_a);
    drop(holder_b);
}
