use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering as AtomicOrdering},
        Mutex,
    },
};

use axum::http::{header::RETRY_AFTER, StatusCode};
use futures::future::join_all;
use metrics_exporter_prometheus::PrometheusBuilder;
use openai_protocol::{
    model_card::ModelCard,
    worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
};
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, WorkerType},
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
    let mut labels = HashMap::new();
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

#[test]
fn one_try_claims_now_or_holds_nothing() {
    let decode = decode_worker("grpc://one-try:9000", Some(1));
    let Tried::Claimed(claim) = try_admit_decode(&decode, 1) else {
        panic!("a free room is claimed");
    };
    assert_eq!(decode.pd_admitted(), 1);
    assert!(matches!(try_admit_decode(&decode, 1), Tried::Full));
    assert_eq!(decode.pd_waiting_rooms(), 0, "the try left its place");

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

#[tokio::test(start_paused = true)]
async fn a_batched_plan_claims_one_room_per_sub_request() {
    set_pd_admission_wait_secs(1);
    let decode = decode_worker("grpc://127.0.0.1:9904", Some(4));

    let batch = admit_alone(&decode, 4)
        .await
        .expect("no shed")
        .expect("a claim");
    assert_eq!(decode.pd_admitted(), 4, "one room per sub-request");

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

#[tokio::test(start_paused = true)]
async fn a_zero_wait_sheds_without_sleeping() {
    let started = Instant::now();
    let claim = claim_within(Duration::ZERO, None, || Try::Full).await;
    assert_eq!(claim, Claim::Refused);
    assert_eq!(started.elapsed(), Duration::ZERO);
}

#[tokio::test]
async fn an_unreported_window_is_announced_and_published_as_zero() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    use crate::observability::metrics::test_support::render_with_recorder;

    let registry = Arc::new(WorkerRegistry::new());
    let w_open = decode_worker("grpc://127.0.0.1:9907", None);
    let w_bound = decode_worker("grpc://127.0.0.1:9908", Some(64));
    registry.register(Arc::clone(&w_open));
    registry.register(Arc::clone(&w_bound));
    let rendered = render_with_recorder(|| {
        announce_decode_window(&registry, &w_open);
        announce_decode_window(&registry, &w_bound);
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

#[test]
fn a_window_a_record_states_moves_the_gauge() {
    use crate::observability::metrics::test_support::render_with_recorder;

    let registry = Arc::new(WorkerRegistry::new());
    let decode = decode_worker("grpc://127.0.0.1:9910", None);
    registry.register(Arc::clone(&decode));
    let rendered = render_with_recorder(|| {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime");
        runtime.block_on(async {
            announce_decode_window(&registry, &decode);
            decode.record_running_window(&stating(8));
            tokio::task::yield_now().await;
        });
    });
    let line = rendered
        .lines()
        .find(|line| line.starts_with("smg_pd_admission_window{") && line.contains(":9910\""))
        .unwrap_or_else(|| panic!("no window gauge:\n{rendered}"));
    assert!(line.ends_with(" 8"), "{line}");
}

#[test]
fn the_gauge_follows_the_window_of_a_rebuilt_decode() {
    use crate::observability::metrics::test_support::render_with_recorder;

    let registry = Arc::new(WorkerRegistry::new());
    let decode = decode_worker("grpc://127.0.0.1:9911", None);
    let rendered = render_with_recorder(|| {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime");
        runtime.block_on(async {
            registry.register(Arc::clone(&decode));
            announce_decode_window(&registry, &decode);
            let rebuilt: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::carrying(&decode).build());
            registry.register_or_replace(Arc::clone(&rebuilt));
            follow_rebuilt_decode_window(&registry, &rebuilt);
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
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&prefill));
    let rendered = render_with_recorder(|| announce_decode_window(&registry, &prefill));
    assert!(!logs.contain("PD admission is off"));
    assert!(!rendered.contains("smg_pd_admission_window{"), "{rendered}");
}

#[tokio::test(start_paused = true)]
async fn a_freed_room_goes_to_the_oldest_waiter_not_to_a_newcomer() {
    let decode = decode_worker("grpc://127.0.0.1:9910", Some(1));
    let order = Mutex::new(Vec::new());
    let holder = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");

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

#[tokio::test(start_paused = true)]
async fn a_waiter_that_stops_waiting_gives_its_place_to_the_next() {
    let decode = decode_worker("grpc://127.0.0.1:9911", Some(1));
    let holder = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");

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

    let mut wide = Box::pin(admit_alone(&decode, 2));
    assert!(futures::poll!(wide.as_mut()).is_pending());
    let mut narrow = Box::pin(admit_alone(&decode, 1));
    assert!(futures::poll!(narrow.as_mut()).is_pending());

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

    drop(second_room);
    assert!(futures::poll!(wide.as_mut()).is_pending());

    drop(narrow);
    let wide = tokio::time::timeout(Duration::from_secs(5), wide)
        .await
        .expect("the wide request claims once its rooms are free together")
        .expect("no shed")
        .expect("a claim");
    assert_eq!(decode.pd_admitted(), 2);
    drop(wide);
}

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

#[test]
fn http_decode_worker_reports_admission_off_without_warning() {
    use crate::observability::{
        logging::test_support::every_line, metrics::test_support::render_with_recorder,
    };

    let logs = every_line();
    let http_decode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:9919")
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Http)
            .label("max_running_requests", "32")
            .health_config(no_health_check())
            .build(),
    );
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&http_decode));
    assert_eq!(admission_window(http_decode.as_ref()), None);
    let rendered = render_with_recorder(|| announce_decode_window(&registry, &http_decode));
    assert!(!logs.contain("PD admission is off for this decode worker"));
    let line = rendered
        .lines()
        .find(|line| line.starts_with("smg_pd_admission_window{") && line.contains(":9919\""))
        .unwrap_or_else(|| panic!("no window gauge:\n{rendered}"));
    assert!(line.ends_with(" 0"), "{line}");
}

#[test]
fn followed_decode_windows_drain_tracks_incarnations_changes_removals_and_role_flips() {
    use std::collections::BTreeMap;

    use smg_grand_central::{
        engine::{Role, WireModes},
        store::{HealthPolicy, MemoryStore, Registrant, WorkerFacts, WorkerPatch},
    };
    use smg_worker::metrics::series::{self as worker_series, WorkerSeriesRecorder};

    use crate::observability::logging::test_support::every_line;

    const URL: &str = "grpc://127.0.0.1:9921";
    let logs = every_line();
    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let registry = Arc::new(WorkerRegistry::new());
    let objects = Objects::new(Arc::clone(&registry));
    let store = MemoryStore::new();
    let followed = FollowedDecodeWindows::new(&registry, false);

    let facts = |role: Role, incarnation: u64, window: Option<u16>| WorkerFacts {
        key: URL.to_owned(),
        engine: URL.to_owned(),
        incarnation,
        role,
        wire_modes: WireModes::GRPC,
        models: vec!["m".to_owned()],
        dp_size: 1,
        labels: window
            .map(|w| BTreeMap::from([("max_running_requests".to_owned(), w.to_string())]))
            .unwrap_or_default(),
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    };

    metrics::with_local_recorder(&recorder, || {
        let render = || {
            let mut out = String::new();
            series.render_into(&mut out);
            out
        };

        let row1 = objects
            .upsert(&store, facts(Role::Decode, 1, None), Registrant::Control)
            .expect("row1 upsert")
            .id();
        followed.drain(&registry, &objects);
        assert!(
            render().contains(&format!("smg_pd_admission_window{{worker=\"{URL}\"}} 0")),
            "{}",
            render()
        );
        assert_eq!(followed.warned_rows.lock().len(), 1);

        let rev = objects.read_row(row1).expect("row1").revision;
        objects
            .patch(
                &store,
                row1,
                WorkerPatch {
                    labels: Some(BTreeMap::from([(
                        "max_running_requests".to_owned(),
                        "24".to_owned(),
                    )])),
                    ..WorkerPatch::default()
                },
                rev,
            )
            .expect("relabel row1");
        followed.drain(&registry, &objects);
        assert!(
            render().contains(&format!("smg_pd_admission_window{{worker=\"{URL}\"}} 24")),
            "{}",
            render()
        );

        objects
            .upsert(&store, facts(Role::Decode, 2, None), Registrant::Control)
            .expect("row2 incarnation");
        followed.drain(&registry, &objects);
        assert!(
            render().contains(&format!("smg_pd_admission_window{{worker=\"{URL}\"}} 0")),
            "{}",
            render()
        );
        assert_eq!(
            followed.warned_rows.lock().len(),
            1,
            "superseded row1 must be pruned from warned_rows"
        );

        let prefill_row = objects
            .upsert(&store, facts(Role::Prefill, 3, None), Registrant::Control)
            .expect("role flip to prefill")
            .id();
        followed.drain(&registry, &objects);
        assert!(
            !render().contains(&format!("smg_pd_admission_window{{worker=\"{URL}\"}}")),
            "{}",
            render()
        );
        assert!(followed.warned_rows.lock().is_empty());

        let rev = objects.read_row(prefill_row).expect("prefill").revision;
        objects
            .remove(&store, prefill_row, rev)
            .expect("remove prefill");
        followed.drain(&registry, &objects);
    });

    logs.assert(|lines: &[&str]| {
        let warns = lines
            .iter()
            .filter(|line| {
                line.contains("PD admission is off for this decode worker") && line.contains(URL)
            })
            .count();
        if warns == 2 {
            Ok(())
        } else {
            Err(format!(
                "expected 2 warnings (row1 and row2) for {URL}, got {warns}"
            ))
        }
    });
}

#[test]
fn delayed_non_decode_rebuild_does_not_clear_newer_decoders_gauge() {
    use smg_worker::metrics::series::{self as worker_series, WorkerSeriesRecorder};

    const URL: &str = "grpc://127.0.0.1:9922";
    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let stale_prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(URL)
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    let newer_decode = decode_worker(URL, Some(64));
    let registry = Arc::new(WorkerRegistry::new());
    metrics::with_local_recorder(&recorder, || {
        registry.register(Arc::clone(&stale_prefill));
        registry.register_or_replace_clearing_drain(Arc::clone(&newer_decode));
        announce_decode_window(&registry, &newer_decode);

        follow_rebuilt_decode_window(&registry, &stale_prefill);

        let mut rendered = String::new();
        series.render_into(&mut rendered);
        assert!(
            rendered.contains(&format!("smg_pd_admission_window{{worker=\"{URL}\"}} 64")),
            "stale non-decode rebuild must not clear a newer decoder's gauge:\n{rendered}"
        );
    });
}

#[test]
fn local_role_changing_replacement_from_decode_to_prefill_clears_gauge() {
    use smg_worker::metrics::series::{self as worker_series, WorkerSeriesRecorder};

    const URL: &str = "grpc://127.0.0.1:9923";
    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let decode = decode_worker(URL, Some(16));
    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(URL)
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    let registry = Arc::new(WorkerRegistry::new());
    metrics::with_local_recorder(&recorder, || {
        registry.register(Arc::clone(&decode));
        announce_decode_window(&registry, &decode);
        let mut rendered = String::new();
        series.render_into(&mut rendered);
        assert!(
            rendered.contains(&format!("smg_pd_admission_window{{worker=\"{URL}\"}} 16")),
            "{rendered}"
        );

        registry.register_or_replace_clearing_drain(Arc::clone(&prefill));
        announce_decode_window(&registry, &prefill);

        rendered.clear();
        series.render_into(&mut rendered);
        assert!(
            !rendered.contains(&format!("smg_pd_admission_window{{worker=\"{URL}\"}}")),
            "role-changing replacement away from Decode must clear the gauge:\n{rendered}"
        );
    });
}

#[test]
fn queued_load_window_move_does_not_recreate_gauge_after_role_change_to_prefill() {
    use smg_worker::metrics::series::{self as worker_series, WorkerSeriesRecorder};

    const URL: &str = "grpc://127.0.0.1:9924";
    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let decode = decode_worker(URL, None);
    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(URL)
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    let registry = Arc::new(WorkerRegistry::new());
    metrics::with_local_recorder(&recorder, || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("current-thread runtime");
        runtime.block_on(async {
            registry.register(Arc::clone(&decode));
            announce_decode_window(&registry, &decode);
            decode.record_running_window(&stating(8));
            registry.register_or_replace_clearing_drain(Arc::clone(&prefill));
            tokio::task::yield_now().await;
            tokio::task::yield_now().await;
        });
        let mut rendered = String::new();
        series.render_into(&mut rendered);
        assert!(
            !rendered.contains(&format!("smg_pd_admission_window{{worker=\"{URL}\"}}")),
            "queued window move must not recreate gauge after role change:\n{rendered}"
        );
    });
}

#[test]
fn stale_decode_announce_and_rebuild_do_not_recreate_gauge_after_role_change() {
    use smg_worker::metrics::series::{self as worker_series, WorkerSeriesRecorder};

    const URL: &str = "grpc://127.0.0.1:9925";
    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let stale_decode = decode_worker(URL, Some(64));
    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(URL)
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    let registry = Arc::new(WorkerRegistry::new());
    metrics::with_local_recorder(&recorder, || {
        registry.register(Arc::clone(&stale_decode));
        registry.register_or_replace_clearing_drain(Arc::clone(&prefill));

        follow_rebuilt_decode_window(&registry, &stale_decode);
        announce_decode_window(&registry, &stale_decode);

        let mut rendered = String::new();
        series.render_into(&mut rendered);
        assert!(
            !rendered.contains(&format!("smg_pd_admission_window{{worker=\"{URL}\"}}")),
            "stale decode publish must not recreate gauge after role change:\n{rendered}"
        );
    });
}

#[test]
fn followed_decode_windows_drain_recovers_after_broadcast_lag() {
    use smg_grand_central::{
        engine::{Role, WireModes},
        store::{HealthPolicy, MemoryStore, Registrant, WorkerFacts},
    };
    use smg_worker::metrics::series::{self as worker_series, WorkerSeriesRecorder};

    use crate::observability::logging::test_support::every_line;

    const URL: &str = "grpc://127.0.0.1:9926";
    const CHURN_URL: &str = "grpc://127.0.0.1:9927";
    let logs = every_line();
    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let registry = Arc::new(WorkerRegistry::new());
    let objects = Objects::new(Arc::clone(&registry));
    let store = MemoryStore::new();
    let followed = FollowedDecodeWindows::new(&registry, false);

    let decode_row = objects
        .upsert(
            &store,
            WorkerFacts {
                key: URL.to_owned(),
                engine: URL.to_owned(),
                incarnation: 1,
                role: Role::Decode,
                wire_modes: WireModes::GRPC,
                models: vec!["m".to_owned()],
                dp_size: 1,
                health: HealthPolicy {
                    probes: false,
                    ..HealthPolicy::default()
                },
                ..WorkerFacts::default()
            },
            Registrant::Control,
        )
        .expect("decode row")
        .id();

    let throwaway: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(CHURN_URL)
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    for _ in 0..520 {
        let id = registry
            .register(Arc::clone(&throwaway))
            .expect("throwaway registers");
        registry.remove(&id);
    }

    metrics::with_local_recorder(&recorder, || {
        followed.drain(&registry, &objects);
        let mut rendered = String::new();
        series.render_into(&mut rendered);
        assert!(
            rendered.contains(&format!("smg_pd_admission_window{{worker=\"{URL}\"}} 0")),
            "lagged rescan must publish dropped decode window:\n{rendered}"
        );
    });
    assert!(followed.warned_rows.lock().contains(&decode_row));
    logs.assert(|lines: &[&str]| {
        let warns = lines
            .iter()
            .filter(|line| {
                line.contains("PD admission is off for this decode worker") && line.contains(URL)
            })
            .count();
        if warns == 1 {
            Ok(())
        } else {
            Err(format!(
                "expected 1 warning after lag recovery, got {warns}"
            ))
        }
    });
}

fn grouped_decode_worker(
    url: &str,
    labels: &[(&str, &str)],
    discovered: &[(&str, &str)],
    dp_config: Option<(usize, usize)>,
) -> Arc<dyn Worker> {
    let mut builder = BasicWorkerBuilder::new(url)
        .model(ModelCard::new("m"))
        .worker_type(WorkerType::Decode)
        .connection_mode(ConnectionMode::Grpc)
        .labels(
            labels
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect(),
        )
        .discovered_labels(
            discovered
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect(),
        )
        .health_config(no_health_check());
    if let Some((rank, size)) = dp_config {
        builder = builder.dp_config(rank, size);
    }
    Arc::new(builder.build())
}

#[tokio::test]
async fn grouped_dp_admission_window_scales_discovered_per_rank_window() {
    use crate::observability::metrics::test_support::render_with_recorder;

    let dp1 = grouped_decode_worker(
        "grpc://127.0.0.1:9931",
        &[("dp_size", "1"), ("max_num_seqs", "64")],
        &[("dp_size", "1"), ("max_num_seqs", "64")],
        None,
    );
    assert_eq!(admission_window(dp1.as_ref()), Some(64));

    let dp4 = grouped_decode_worker(
        "grpc://127.0.0.1:9932",
        &[("dp_size", "4"), ("max_num_seqs", "64")],
        &[("dp_size", "4"), ("max_num_seqs", "64")],
        None,
    );
    assert_eq!(admission_window(dp4.as_ref()), Some(256));

    let dp8 = grouped_decode_worker(
        "grpc://127.0.0.1:9933",
        &[("dp_size", "8"), ("max_num_seqs", "64")],
        &[("dp_size", "8"), ("max_num_seqs", "64")],
        None,
    );
    assert_eq!(admission_window(dp8.as_ref()), Some(512));

    let explicit_mrr = grouped_decode_worker(
        "grpc://127.0.0.1:9934",
        &[("dp_size", "4"), ("max_running_requests", "80")],
        &[("dp_size", "4"), ("max_num_seqs", "64")],
        None,
    );
    assert_eq!(admission_window(explicit_mrr.as_ref()), Some(80));

    let explicit_mns = grouped_decode_worker(
        "grpc://127.0.0.1:9935",
        &[("dp_size", "4"), ("max_num_seqs", "80")],
        &[("dp_size", "4")],
        None,
    );
    assert_eq!(admission_window(explicit_mns.as_ref()), Some(80));

    let missing_dp = grouped_decode_worker(
        "grpc://127.0.0.1:9936",
        &[("max_num_seqs", "64")],
        &[("max_num_seqs", "64")],
        None,
    );
    assert_eq!(admission_window(missing_dp.as_ref()), Some(64));

    let pinned_rank = grouped_decode_worker(
        "grpc://127.0.0.1:9937@0",
        &[("dp_size", "4"), ("max_num_seqs", "64")],
        &[("dp_size", "4"), ("max_num_seqs", "64")],
        Some((0, 4)),
    );
    assert_eq!(admission_window(pinned_rank.as_ref()), Some(64));

    let attn_dp = grouped_decode_worker(
        "grpc://127.0.0.1:9938",
        &[
            ("dp_size", "8"),
            ("enable_dp_attention", "true"),
            ("max_running_requests", "16384"),
        ],
        &[
            ("dp_size", "8"),
            ("enable_dp_attention", "true"),
            ("max_running_requests", "16384"),
        ],
        None,
    );
    assert_eq!(admission_window(attn_dp.as_ref()), Some(16384));

    let overflow_u16 = grouped_decode_worker(
        "grpc://127.0.0.1:9939",
        &[("dp_size", "4"), ("max_num_seqs", "30000")],
        &[("dp_size", "4"), ("max_num_seqs", "30000")],
        None,
    );
    assert_eq!(admission_window(overflow_u16.as_ref()), Some(u16::MAX));

    let max_u64 = u64::MAX.to_string();
    let overflow_u64 = grouped_decode_worker(
        "grpc://127.0.0.1:9940",
        &[("dp_size", &max_u64), ("max_num_seqs", "64")],
        &[("dp_size", &max_u64), ("max_num_seqs", "64")],
        None,
    );
    assert_eq!(admission_window(overflow_u64.as_ref()), Some(u16::MAX));

    let grouped_small = grouped_decode_worker(
        "grpc://127.0.0.1:9941",
        &[("dp_size", "4"), ("max_num_seqs", "2")],
        &[("dp_size", "4"), ("max_num_seqs", "2")],
        None,
    );
    let mut guards = Vec::new();
    for _ in 0..8 {
        assert!(has_free_room(grouped_small.as_ref()));
        let Tried::Claimed(guard) = try_admit_decode(&grouped_small, 1) else {
            panic!("expected room within 2 * 4 = 8 grouped-DP window");
        };
        guards.push(guard);
    }
    assert!(!has_free_room(grouped_small.as_ref()));
    assert!(matches!(try_admit_decode(&grouped_small, 1), Tried::Full));
    drop(guards);

    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&dp4));
    let rendered = render_with_recorder(|| {
        announce_decode_window(&registry, &dp4);
    });
    let line = rendered
        .lines()
        .find(|line| line.starts_with("smg_pd_admission_window{") && line.contains(":9932\""))
        .unwrap_or_else(|| panic!("no window gauge for grouped-DP decode:\n{rendered}"));
    assert!(line.ends_with(" 256"), "{line}");
}

#[test]
fn grouped_dp_admission_window_handles_multi_frontend_and_provisional_sglang_loads() {
    let local_two = grouped_decode_worker(
        "grpc://127.0.0.1:9942",
        &[
            ("dp_size", "4"),
            ("dp_size_local", "2"),
            ("max_num_seqs", "64"),
        ],
        &[
            ("dp_size", "4"),
            ("dp_size_local", "2"),
            ("max_num_seqs", "64"),
        ],
        None,
    );
    assert_eq!(admission_window(local_two.as_ref()), Some(128));

    let multi_fe_from_load = grouped_decode_worker(
        "grpc://127.0.0.1:9943",
        &[("dp_size", "4"), ("max_num_seqs", "64")],
        &[("dp_size", "4"), ("max_num_seqs", "64")],
        None,
    );
    assert_eq!(admission_window(multi_fe_from_load.as_ref()), Some(256));
    multi_fe_from_load.record_running_window(&WorkerLoadResponse {
        dp_rank_count: 2,
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 2,
                max_running_requests: 64,
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 3,
                max_running_requests: 64,
                ..Default::default()
            },
        ],
        ..Default::default()
    });
    assert_eq!(admission_window(multi_fe_from_load.as_ref()), Some(128));

    let sglang_provisional = grouped_decode_worker(
        "grpc://127.0.0.1:9944",
        &[("dp_size", "2"), ("max_running_requests", "2048")],
        &[("dp_size", "2"), ("max_running_requests", "2048")],
        None,
    );
    assert_eq!(admission_window(sglang_provisional.as_ref()), Some(4096));
    sglang_provisional.record_running_window(&WorkerLoadResponse {
        dp_rank_count: 2,
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                max_running_requests: 2048,
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                max_running_requests: 1024,
                ..Default::default()
            },
        ],
        ..Default::default()
    });
    assert_eq!(admission_window(sglang_provisional.as_ref()), Some(3072));

    let vllm_unknown_local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9945")
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .label("dp_size", "4")
            .label("max_num_seqs", "64")
            .discovered_labels(HashMap::from([
                ("dp_size".to_string(), "4".to_string()),
                ("max_num_seqs".to_string(), "64".to_string()),
            ]))
            .health_config(no_health_check())
            .build(),
    );
    assert_eq!(admission_window(vllm_unknown_local.as_ref()), Some(64));
    vllm_unknown_local.record_running_window(&WorkerLoadResponse {
        dp_rank_count: 2,
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 2,
                max_running_requests: 64,
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 3,
                max_running_requests: 64,
                ..Default::default()
            },
        ],
        ..Default::default()
    });
    assert_eq!(admission_window(vllm_unknown_local.as_ref()), Some(128));
}
