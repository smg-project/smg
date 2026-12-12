//! A placed request that its controller puts out, over the gRPC stage. The
//! controller's spec holds every band up to zero behind one send, and its
//! queue of the bands -99 to 0 holds the right (`can_preempt`). A request
//! that states no class is of the band zero, and one of the class `bulk`,
//! the band -100, is its victim. The controller lists a request at the word
//! of its send, and names its lease to the gateway that holds it where an
//! arrival puts it out. The gateway's handler runs its route under a watch
//! ([`watched`]), which takes the wait of a request that the controller's
//! answer placed.
//!
//! Put out ahead of its first byte, a request reads the 503 of its own
//! code, with the header that tells a preemption from an overload and the
//! hint of one second: a single request, and a pair. The controller's page
//! counts the request once, by its band and by the arrival's, and the
//! arrival is placed at its turn.
//!
//! A request whose first byte went is named in vain: a lost try. It ends
//! whole, the controller's page counts no request put out, and the arrival
//! is placed behind that end.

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

/// The series of the requests that an arrival put out, up to its labels.
const PUT_OUT_ROWS: &str = "smg_policy_admission_preempted_total{";

/// How long a case watches a request before it says that the request
/// waits.
const HELD: Duration = Duration::from_millis(300);

/// The spec of the cases, a pair's where `pair`: the load limit of
/// [`holding_spec`], one send, under the three queues of [`banded_spec`],
/// with the right on the queue of the bands -99 to 0. The queue of the
/// band -100 lies under it.
fn with_the_right(pair: bool) -> PolicySpec {
    let banded = serde_json::to_value(banded_spec(serde_json::json!({})));
    let mut banded = banded.expect("the spec's text");
    let mut scheduler = banded["admissions"]["batch"]["scheduler"].take();
    scheduler["queues"][2]["can_preempt"] = true.into();
    let mut text = serde_json::to_value(holding_spec(60_000, pair)).expect("the spec's text");
    text["admissions"]["batch"]["scheduler"] = scheduler;
    serde_json::from_value(text).expect("a spec whose upper queue holds the right")
}

/// A gateway under a served controller, as a case's steps hold it.
struct Bed {
    app: AppContext,
    /// The gateway's stage, of the case's mode.
    stage: WorkerSelectionStage,
    /// The controller's control listener, which tells the leases on file.
    control: SocketAddr,
    /// The controller's admin listener, whose page tells the series that
    /// its engine keeps.
    admin: SocketAddr,
    /// The sides of a request's lease: a single request's one, a pair's
    /// two.
    sides: usize,
}

impl Bed {
    /// Waits until the controller's file holds one lease with each side
    /// dispatched ([`dispatched_whole`]): the controller heard the sends of
    /// the request that runs, and so listed it.
    async fn heard_the_sends(&self) {
        let whole = dispatched_whole(self.sides);
        leases_the_controller_holds(self.control, "the request's sends", whole).await;
    }

    /// One read of the controller's admin page: what it counts in the
    /// series family `family`, under every label of `labels`
    /// ([`counted_in`]).
    async fn counted(&self, family: &str, labels: &[&str]) -> u64 {
        let client = http_client_builder().no_proxy().build();
        let page = client.expect("a client");
        let page = page.get(format!("http://{}/metrics", self.admin));
        let page = page.send().await.expect("the admin listener answers");
        counted_in(&page.text().await.expect("the page's text"), family, labels)
    }
}

/// Runs `steps` on a gateway under a controller that serves
/// [`with_the_right`] and is told the workers of `mode` at `urls`: one
/// regular gRPC worker of [`MODEL`], or a prefill and a decode. The
/// gateway's stage is of `mode` ([`stage_at`]). The controller serves
/// beside the steps, and stops behind them.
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
        // The digest can change before the gateway starts reading priority headers.
        let policies = &stage.policy_registry;
        let engine = policies.engine().expect("the gateway's own engine");
        let callers = policies.callers();
        let caller = TenantRequestMeta::new(TenantKey::new(OWN_TENANT));
        let bulk = headers_asking("bulk");
        let stated = |headers| callers.states(placement::Stated::nothing(), headers, Some(&caller));
        until("preemption and the bulk priority band", || {
            engine.can_preempt() && stated(Some(&bulk)) != stated(None)
        })
        .await;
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

/// What a request keeps behind its stage's turn: its context, and its
/// sends as the dispatch behind the stage says them ([`say_sent`]).
type Kept = (RequestContext, (Option<PrefillLoadGuard>, LoadGuards));

/// One turn of the bed's stage for a generate request of [`MODEL`] under
/// the priority header `class`, with its sends said: `None` where the
/// stage placed nothing. The controller lists a request at the word of its
/// send, so an arrival names no request that said none.
async fn sent_turn(bed: &Bed, class: Option<&'static str>) -> Option<Kept> {
    let mut ctx = accepted_now(&bed.app);
    ctx.input.headers = class.map(headers_asking);
    bed.stage.execute(&mut ctx).await.ok()?;
    let sent = say_sent(&mut ctx);
    Some((ctx, sent))
}

/// Whether `request` still waits, by one poll of it.
fn waits<F: Future + Unpin>(request: &mut F) -> bool {
    request.now_or_never().is_none()
}

/// A gateway under a served controller puts a placed request out ahead of
/// its first byte. A request of the class `bulk` is placed under a watch,
/// says its sends and hears no byte of its workers. A request that states
/// no class finds the load limit full. Its queue holds the right, so the
/// controller names the first request's lease to the gateway, and the
/// request waits on. The watch answers 503 under `policy_preempted`, with
/// `Retry-After: 1` and `X-SMG-Preempted: true`, and ends its work: the
/// lease ends as given up ahead of its first byte. The controller's page
/// counts one request put out, of the band -100 by the band zero, and the
/// arrival is placed at its turn.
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

/// A request whose first byte went is named in vain, and ends whole: a lost
/// try. A request of the class `bulk` is placed under a watch, says its
/// send and comes to work that no later ask takes back ([`committed`]): its
/// wait is told the first byte. A request that states no class finds the
/// load limit full and takes the controller's ticket: the controller's page
/// counts it as held. The first request is the one that such an arrival
/// puts out, as the cases above hold, and here nobody is put out: both
/// requests wait on. The first request's worker then answers it, and the
/// watch hands that answer on. The controller's page counts no request put
/// out, and the arrival is placed behind that end.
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
