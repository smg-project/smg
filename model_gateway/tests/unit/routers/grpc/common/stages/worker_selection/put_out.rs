//! For controller placements, [`watched`] listens for the controller to name the request's
//! lease. Preemption before the first byte ends the work and gives up the lease. The 503
//! carries a one-second retry hint and `X-SMG-Preempted` to distinguish it from overload.
//! After the first byte, preemption fails. The controller counts no preemption and the
//! arrival waits for the running request to finish.

use std::cell::Cell;

use axum::body::Body;
use futures::FutureExt;

use super::*;
use crate::{
    app_context::worker_follower_tests::{dispatched_whole, leases_the_controller_holds},
    middleware::scheduler::HEADER_X_SMG_PREEMPTED,
    routers::common::placement::{
        committed,
        hold::{banded_spec, read},
        watched, PREEMPTED_CODE,
    },
};

const PUT_OUT_ROWS: &str = "smg_policy_admission_preempted_total{";

/// Observation window after the controller counts the arrival as held.
const HELD: Duration = Duration::from_millis(300);

/// One send fills the limit for bands up to 0. The queue for -99 through 0 can preempt
/// `bulk` (-100) before its first byte. An arrival without a class defaults to band 0.
fn with_the_right(pair: bool) -> PolicySpec {
    let banded = serde_json::to_value(banded_spec(serde_json::json!({})));
    let mut banded = banded.expect("the spec's text");
    let mut scheduler = banded["admissions"]["batch"]["scheduler"].take();
    scheduler["queues"][2]["can_preempt"] = true.into();
    scheduler["queues"][0]["preemptible"] = "before_first_byte".into();
    scheduler["queues"][1]["preemptible"] = "before_first_byte".into();
    let mut text = serde_json::to_value(holding_spec(60_000, pair)).expect("the spec's text");
    text["admissions"]["batch"]["scheduler"] = scheduler;
    serde_json::from_value(text).expect("a spec whose upper queue holds the right")
}

struct Bed {
    app: AppContext,
    stage: WorkerSelectionStage,
    control: SocketAddr,
    admin: SocketAddr,
    sides: usize,
}

impl Bed {
    /// The controller lists a request for preemption on dispatch. Wait for one lease with all
    /// sides dispatched before starting the arrival.
    async fn heard_the_sends(&self) {
        let whole = dispatched_whole(self.sides);
        leases_the_controller_holds(self.control, "the request's sends", whole).await;
    }

    /// Sum the rows matching every supplied label in one read of the controller's metrics.
    async fn counted(&self, family: &str, labels: &[&str]) -> u64 {
        let client = http_client_builder().no_proxy().build();
        let page = client.expect("a client");
        let page = page.get(format!("http://{}/metrics", self.admin));
        let page = page.send().await.expect("the admin listener answers");
        counted_in(&page.text().await.expect("the page's text"), family, labels)
    }
}

/// Supply prefill then decode URLs for a pair. A regular request uses only the first URL.
async fn on_a_bed<F: Future<Output = ()>>(
    mode: WorkerSelectionMode,
    urls: [&str; 2],
    steps: impl FnOnce(Bed) -> F,
) {
    let pair = matches!(mode, WorkerSelectionMode::PrefillDecode);
    let spec = with_the_right(pair);
    let pushed = spec.digest().expect("the spec's digest");
    let BoundOver {
        controller,
        address,
        control,
        _spec,
    } = bound_over(&spec).await;
    let admin = controller.addresses().admin;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let tell = |url, role| tell_over(&store, &holder, url, role, MODEL, WireModes::GRPC);
        let sides = if pair {
            tell(urls[0], Role::Prefill);
            tell(urls[1], Role::Decode);
            2
        } else {
            tell(urls[0], Role::Single);
            1
        };
        let settings = RouterConfig::default();
        let (app, stage) = stage_at(address, settings, pushed, sides, mode).await;
        let bed = Bed {
            app,
            stage,
            control,
            admin,
            sides,
        };
        steps(bed).await;
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

type Kept = (RequestContext, (Option<PrefillLoadGuard>, LoadGuards));

/// Keep the context and dispatch guards alive so the arrival finds the limit full.
async fn sent_turn(bed: &Bed, class: Option<&'static str>) -> Option<Kept> {
    let mut ctx = accepted_now(&bed.app);
    ctx.input.headers = class.map(headers_asking);
    bed.stage.execute(&mut ctx).await.ok()?;
    let sent = say_sent(&mut ctx);
    Some((ctx, sent))
}

fn waits<F: Future + Unpin>(request: &mut F) -> bool {
    request.now_or_never().is_none()
}

/// The arrival must wait for the watch to end the victim's work before taking its place.
async fn a_placed_request_is_put_out_ahead_of_its_first_byte(bed: Bed) {
    let sent = Cell::new(false);
    let work = async {
        let kept = sent_turn(&bed, Some("bulk")).await;
        let _kept = kept.expect("the load limit has room for the first request");
        sent.set(true);
        std::future::pending::<Response>().await
    };
    let mut victim = Box::pin(watched(&bed.app.policy_registry, work));
    let said = || {
        assert!(waits(&mut victim), "the workers are silent");
        sent.get()
    };
    until("the first request's sends", said).await;
    bed.heard_the_sends().await;

    let mut arrival = Box::pin(sent_turn(&bed, None));
    let named = async {
        loop {
            assert!(waits(&mut arrival), "the arrival waits for its room");
            if let Some(answer) = victim.as_mut().now_or_never() {
                break answer;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    let refusal = tokio::time::timeout(WITHIN, named).await;
    let refusal = refusal.expect("the watch answers a request that was put out");
    let unavailable = StatusCode::SERVICE_UNAVAILABLE;
    assert_eq!(read(&refusal), (unavailable, PREEMPTED_CODE, Some("1")));
    let marked = refusal.headers().get(HEADER_X_SMG_PREEMPTED);
    let marked = marked.map(|value| value.to_str().expect("a word"));
    assert_eq!(marked, Some("true"));

    let turned = tokio::time::timeout(WITHIN, arrival).await;
    let kept = turned.expect("the arrival's turn comes");
    assert!(kept.is_some(), "the arrival is placed at its turn");
    let by_bands = [r#"admission="batch""#, r#"band="-100""#, r#"by_band="0""#];
    assert_eq!(bed.counted(PUT_OUT_ROWS, &by_bands).await, 1);
    let every = bed.counted(PUT_OUT_ROWS, &[]).await;
    assert_eq!(every, 1, "one request put out, and no other");
    assert!(stands(&bed.app), "the session stood throughout");
}

#[tokio::test]
async fn a_single_request_its_controller_names_is_put_out_ahead_of_its_first_byte() {
    let mode = WorkerSelectionMode::Regular;
    let urls = ["grpc://127.0.0.1:8461", ""];
    let steps = a_placed_request_is_put_out_ahead_of_its_first_byte;
    Box::pin(on_a_bed(mode, urls, steps)).await;
}

#[tokio::test]
async fn a_pair_its_controller_names_is_put_out_ahead_of_its_first_byte() {
    let mode = WorkerSelectionMode::PrefillDecode;
    let urls = ["grpc://127.0.0.1:8462", "grpc://127.0.0.1:8463"];
    let steps = a_placed_request_is_put_out_ahead_of_its_first_byte;
    Box::pin(on_a_bed(mode, urls, steps)).await;
}

/// `committed()` marks the first byte for the watch before the worker answers.
async fn a_request_whose_first_byte_went_ends_whole(bed: Bed) {
    let sent = Cell::new(false);
    let (answer, answered) = oneshot::channel::<()>();
    let work = async {
        let kept = sent_turn(&bed, Some("bulk")).await;
        let (_ctx, (_, guards)) = kept.expect("the load limit has room for the first request");
        assert!(committed(), "nobody put the request out ahead of its byte");
        sent.set(true);
        answered.await.expect("the case answers the request");
        guards.end().report(200, || true);
        Response::new(Body::empty())
    };
    let mut first = Box::pin(watched(&bed.app.policy_registry, work));
    let said = || {
        assert!(waits(&mut first), "the worker has not answered");
        sent.get()
    };
    until("the first request's send", said).await;
    bed.heard_the_sends().await;

    let mut arrival = Box::pin(sent_turn(&bed, None));
    let family = "smg_policy_admission_requests_total{";
    let its_ticket = [r#"admission="batch""#, r#"band="0""#, r#"result="held""#];
    let began = Instant::now();
    loop {
        assert!(waits(&mut first), "the first request is not put out");
        assert!(waits(&mut arrival), "the arrival waits for its room");
        if bed.counted(family, &its_ticket).await >= 1 {
            break;
        }
        assert!(began.elapsed() < WITHIN, "timed out waiting for the ticket");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let named = Instant::now();
    while named.elapsed() < HELD {
        assert!(waits(&mut first), "the first request is not put out");
        assert!(waits(&mut arrival), "the arrival waits for its room");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    answer.send(()).expect("the first request still runs");
    let whole = tokio::time::timeout(WITHIN, first).await;
    let whole = whole.expect("the first request ends");
    assert_eq!(whole.status(), StatusCode::OK, "its worker's own answer");
    let turned = tokio::time::timeout(WITHIN, arrival).await;
    let kept = turned.expect("the arrival's turn comes");
    assert!(kept.is_some(), "the arrival is placed behind that end");
    let every = bed.counted(PUT_OUT_ROWS, &[]).await;
    assert_eq!(every, 0, "nobody was put out");
    assert!(stands(&bed.app), "the session stood throughout");
}

#[tokio::test]
async fn a_request_whose_first_byte_went_is_named_in_vain_and_ends_whole() {
    let mode = WorkerSelectionMode::Regular;
    let urls = ["grpc://127.0.0.1:8464", ""];
    let steps = a_request_whose_first_byte_went_ends_whole;
    Box::pin(on_a_bed(mode, urls, steps)).await;
}
