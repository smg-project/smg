//! The order of the tickets that a controller holds, over the gRPC stage.
//! A queue of an admission's scheduler states the age past which a band's
//! first ticket is starved, and the queue's order. The controller's
//! spec states each, and the controller turns its tickets by them. A
//! starved ticket takes the next room ahead of a higher band's ticket.
//! Under `first-fit` a request that fits is placed while its band's first
//! one waits. Under `best-fit` the request that leaves the least room is
//! placed past its band's first one. Under `tenant-fair` another tenant's
//! request is placed while a tenant's second one waits.

use futures::FutureExt;

use super::*;
use crate::routers::common::placement::hold::banded_spec;

/// How long a case watches a request before it says that the request
/// waits.
const HELD: Duration = Duration::from_millis(300);

/// A controller that serves `spec` and is told one regular gRPC worker of
/// [`MODEL`] at `url`, with a gateway under it and that gateway's stage of
/// the single mode ([`stage_under`]).
async fn stage_holding(spec: PolicySpec, url: &str) -> (Served, AppContext, WorkerSelectionStage) {
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    let (store, holder) = (&served.store, &served.holder);
    tell_over(store, holder, url, Role::Single, MODEL, WireModes::GRPC);
    let mode = WorkerSelectionMode::Regular;
    let settings = RouterConfig::default();
    let (app, stage) = stage_under(&served, settings, pushed, 1, mode).await;
    (served, app, stage)
}

/// One turn of `stage` for `ctx`, a tenant's generate request of
/// [`MODEL`], with a prompt of `size` token ids and under the priority
/// header `class`: its context behind the turn, and whether the stage
/// placed it. A context that is kept keeps its placement's send.
async fn kept_turn(
    stage: &WorkerSelectionStage,
    mut ctx: RequestContext,
    class: Option<&'static str>,
    size: usize,
) -> (RequestContext, bool) {
    ctx.input.headers = class.map(headers_asking);
    ctx.state.preparation = Some(PreparationOutput::Generate {
        original_text: None,
        token_ids: vec![1; size],
    });
    let placed = stage.execute(&mut ctx).await.is_ok();
    (ctx, placed)
}

/// Whether `request` still waits, by one poll of it.
fn waits<F: Future + Unpin>(request: &mut F) -> bool {
    request.now_or_never().is_none()
}

/// What `page`, a read of a controller's admin page ([`Served::page`]),
/// tells of its admission `batch` in the family `family`, for the band
/// `band` under the label `word`.
fn batch_counted(page: &str, family: &str, band: i32, word: &str) -> u64 {
    let band = format!(r#"band="{band}""#);
    let labels = [r#"admission="batch""#, band.as_str(), word];
    counted_in(page, family, &labels)
}

/// The requests of `band` that the controller's admission answered a
/// ticket, as `page` tells them.
fn held_in(page: &str, band: i32) -> u64 {
    let family = "smg_policy_admission_requests_total{";
    batch_counted(page, family, band, r#"result="held""#)
}

/// Waits until a read of the controller's page `reads` so, [`WITHIN`] at
/// the most. Each round runs `drive` first, by which a case polls the
/// requests that wait meanwhile.
async fn until_its_page(
    served: &Served,
    what: &str,
    mut drive: impl FnMut(),
    reads: impl Fn(&str) -> bool,
) {
    let began = Instant::now();
    loop {
        drive();
        if reads(&served.page().await) {
            break;
        }
        assert!(began.elapsed() < WITHIN, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// The first of `ahead` and `behind` that the stage answers once room
/// opens, [`WITHIN`] at the most: the answer of `ahead`, or `None` where
/// `behind` is answered first.
async fn first_answered<F>(ahead: &mut F, behind: &mut F) -> Option<F::Output>
where
    F: Future + Unpin,
{
    let first = async {
        tokio::select! {
            answered = ahead => Some(answered),
            _ = behind => None,
        }
    };
    let first = tokio::time::timeout(WITHIN, first).await;
    first.expect("room opens for one of the two tickets")
}

/// A starved ticket of its controller takes the next room ahead of a
/// higher band's ticket. The controller's spec holds every band up to zero
/// behind the worker's one send, and its queue of the band -100 gives
/// that band a threshold of two seconds ([`banded_spec`]). The gateway
/// takes that spec. A request of the class `bulk`, the band -100, is placed
/// and keeps the send. The next request of that class waits, and so does a
/// request of the band zero behind it: the controller's page counts a held
/// request of each band.
///
/// Three seconds later the lower band's ticket is starved. The first
/// request is let go, and the starved request is placed with its ticket
/// while the higher band's request still waits. The controller's page
/// counts that ticket's end once under `aged`. The higher band's request
/// is placed once the starved one is let go.
#[tokio::test]
async fn a_starved_ticket_of_its_controller_takes_the_room_ahead_of_a_higher_band() {
    let words = serde_json::json!({ "starvation_threshold_ms": 2_000 });
    let url = "grpc://127.0.0.1:8447";
    let (served, app, stage) = Box::pin(stage_holding(banded_spec(words), url)).await;
    let in_class = |class| Box::pin(kept_turn(&stage, accepted_now(&app), class, 3));
    let (ahead, placed) = in_class(Some("bulk")).await;
    assert!(placed, "the first request takes the worker's one send");

    let mut low = in_class(Some("bulk"));
    let its_ticket = |page: &str| held_in(page, -100) >= 1;
    let drive = || assert!(waits(&mut low), "the band -100 waits");
    until_its_page(&served, "the lower band's ticket", drive, its_ticket).await;
    let mut high = in_class(None);
    let its_ticket = |page: &str| held_in(page, 0) >= 1;
    let drive = || {
        assert!(waits(&mut low), "the band -100 waits");
        assert!(waits(&mut high), "the band zero waits");
    };
    until_its_page(&served, "the higher band's ticket", drive, its_ticket).await;

    let starved = Instant::now() + Duration::from_secs(3);
    while Instant::now() < starved {
        assert!(waits(&mut low), "the band -100 waits past its threshold");
        assert!(waits(&mut high), "the band zero waits");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    drop(ahead);
    let first = first_answered(&mut low, &mut high).await;
    let (kept, placed) = first.expect("the starved ticket goes ahead of the higher band's");
    assert!(placed, "the starved request is placed at its turn");
    let waits_on = tokio::time::timeout(HELD, &mut high).await.is_err();
    assert!(waits_on, "the higher band's ticket still waits");
    let family = "smg_policy_admission_tickets_total{";
    let aged = batch_counted(&served.page().await, family, -100, r#"end="aged""#);
    assert_eq!(aged, 1, "the controller counts the ticket's end as aged");

    drop(kept);
    let turned = tokio::time::timeout(WITHIN, high).await;
    let (_kept, placed) = turned.expect("the higher band's turn comes");
    assert!(placed, "the higher band's request is placed behind it");
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

/// [`banded_spec`] whose load limit sizes a request by its tokens, ten
/// tokens a worker in the place of one send, on eight tickets a queue.
/// Its queue of the band -100 says `order` as its order, under a
/// threshold of half a minute: no ticket of a case is starved. The
/// threshold stands under the minute that a ticket waits at the longest,
/// as the validator asks.
fn sized_spec(order: &str) -> PolicySpec {
    let words = serde_json::json!({
        "starvation_threshold_ms": 30_000,
        "order": order,
    });
    let mut text = serde_json::to_value(banded_spec(words)).expect("the spec's text");
    let batch = &mut text["admissions"]["batch"];
    let sized = serde_json::json!([{ "used": { "sent.tokens": 1 }, "capacity_per_worker": 10 }]);
    batch["load_limits"] = sized;
    batch["scheduler"]["size"] = 8.into();
    let queues = batch["scheduler"]["queues"].as_array_mut();
    for queue in queues.expect("the scheduler's queues") {
        queue["size"] = 8.into();
    }
    serde_json::from_value(text).expect("a spec whose load limit reads tokens")
}

/// Under `first-fit` its controller places a small request while a large
/// one of its band waits. The controller's spec sizes a request by its
/// tokens on a load limit of ten tokens a worker, and its queue of the band
/// -100 says `first-fit` ([`sized_spec`]). The gateway takes that spec,
/// and every request is of the class `bulk`. Two requests of five and of
/// four tokens are placed, so one token stays free. A request of eight
/// tokens then waits, and one of two tokens waits behind it: the
/// controller's page counts two held requests.
///
/// The request of four tokens is let go. Five tokens are free: room for
/// the small request alone. The controller turns its ticket past the
/// band's first one, and the small request is placed while the large one
/// still waits. The large one is placed once the other two are let go.
#[tokio::test]
async fn under_first_fit_its_controller_places_a_small_request_while_a_large_one_waits() {
    let url = "grpc://127.0.0.1:8448";
    let (served, app, stage) = Box::pin(stage_holding(sized_spec("first-fit"), url)).await;
    let sized = |size| Box::pin(kept_turn(&stage, accepted_now(&app), Some("bulk"), size));
    let (stays, placed) = sized(5).await;
    assert!(placed, "the load limit has room for five tokens");
    let (leaves, placed) = sized(4).await;
    assert!(placed, "the load limit has room for four more");

    let mut large = sized(8);
    let its_ticket = |page: &str| held_in(page, -100) >= 1;
    let drive = || assert!(waits(&mut large), "the large request waits");
    until_its_page(&served, "the large request's ticket", drive, its_ticket).await;
    let mut small = sized(2);
    let its_ticket = |page: &str| held_in(page, -100) >= 2;
    let drive = || {
        assert!(waits(&mut large), "the large request waits");
        assert!(waits(&mut small), "the small request waits behind it");
    };
    until_its_page(&served, "the small request's ticket", drive, its_ticket).await;

    drop(leaves);
    let first = first_answered(&mut small, &mut large).await;
    let (kept, placed) = first.expect("the small request goes past the large one");
    assert!(placed, "the small request is placed at its turn");
    let waits_on = tokio::time::timeout(HELD, &mut large).await.is_err();
    assert!(waits_on, "the large request still waits");

    drop((stays, kept));
    let turned = tokio::time::timeout(WITHIN, large).await;
    let (_kept, placed) = turned.expect("the large request's turn comes");
    assert!(placed, "the large request is placed behind them");
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

/// The tenant whose two requests come first in the case of `tenant-fair`.
const ONE: &str = "auth:one";

/// The tenant whose one request comes behind them.
const OTHER: &str = "auth:other";

/// [`accepted_now`] for a request of the tenant `tenant`, in the place of
/// the cases' one tenant. The stage reads the tenant from the request, as
/// it does for a route's request.
fn accepted_of(app: &AppContext, tenant: &str) -> RequestContext {
    let mut ctx = accepted_now(app);
    let caller = TenantRequestMeta::new(TenantKey::new(tenant));
    ctx.input.tenant_request_meta = Some(caller.with_extension(AcceptedAt::now()));
    ctx
}

/// Waits until the controller's page counts `filed` held requests of the
/// band -100, [`WITHIN`] at the most. Each request of `waiting` is polled
/// meanwhile, and waits.
async fn until_held<F: Future + Unpin>(served: &Served, filed: u64, waiting: &mut [F]) {
    let its_ticket = |page: &str| held_in(page, -100) >= filed;
    let drive = || assert!(waiting.iter_mut().all(waits), "each request waits");
    until_its_page(served, "a ticket of the band -100", drive, its_ticket).await;
}

/// Under `tenant-fair` its controller places another tenant's request
/// while a tenant's second one waits. The controller's spec sizes a
/// request by its tokens on a load limit of ten tokens a worker, and its
/// queue of the band -100 says `tenant-fair` ([`sized_spec`]). The gateway
/// takes that spec, and every request is of the class `bulk`. Two requests
/// of five and of four tokens are placed, so one token stays free. Two
/// requests of one tenant then wait, and one of another tenant behind
/// them, each of two tokens: the controller's page counts three held
/// requests.
///
/// The request of four tokens is let go. Five tokens are free: room for
/// two of the three. The controller turns the first tenant's first ticket
/// and then the other tenant's, past the first tenant's second one. Both
/// requests are placed while that second one still waits. It is placed
/// once the others are let go.
///
/// The stage reads each request's tenant from the request and tells the
/// controller, which keeps a line of tickets for each tenant it is told.
#[tokio::test]
async fn under_tenant_fair_its_controller_places_another_tenant_past_a_tenants_second_request() {
    let url = "grpc://127.0.0.1:8449";
    let (served, app, stage) = Box::pin(stage_holding(sized_spec("tenant-fair"), url)).await;
    let sized = |size| Box::pin(kept_turn(&stage, accepted_now(&app), Some("bulk"), size));
    let (stays, placed) = sized(5).await;
    assert!(placed, "the load limit has room for five tokens");
    let (leaves, placed) = sized(4).await;
    assert!(placed, "the load limit has room for four more");

    let of = |tenant| {
        Box::pin(kept_turn(
            &stage,
            accepted_of(&app, tenant),
            Some("bulk"),
            2,
        ))
    };
    let mut first = of(ONE);
    until_held(&served, 1, &mut [&mut first]).await;
    let mut second = of(ONE);
    until_held(&served, 2, &mut [&mut first, &mut second]).await;
    let mut other = of(OTHER);
    until_held(&served, 3, &mut [&mut first, &mut second, &mut other]).await;

    drop(leaves);
    let both = Box::pin(async { tokio::join!(&mut first, &mut other) });
    let turned = tokio::time::timeout(WITHIN, both).await;
    let ((kept, placed), (kept_other, placed_other)) =
        turned.expect("the turns of the two tenants' first tickets come");
    assert!(placed, "the first tenant's request is placed at its turn");
    assert!(
        placed_other,
        "the other tenant's request is placed at its turn"
    );
    let waits_on = tokio::time::timeout(HELD, &mut second).await.is_err();
    assert!(waits_on, "the first tenant's second request still waits");

    drop((stays, kept, kept_other));
    let turned = tokio::time::timeout(WITHIN, second).await;
    let (_kept, placed) = turned.expect("the second request's turn comes");
    assert!(placed, "the second request is placed behind them");
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}

/// Under `best-fit` its controller places the request that leaves the
/// least room, past its band's first one. The controller's spec sizes a
/// request by its tokens on a load limit of ten tokens a worker, and its
/// queue of the band -100 says `best-fit` ([`sized_spec`]). The gateway
/// takes that spec, and every request is of the class `bulk`. Two requests
/// of five and of four tokens are placed, so one token stays free. A
/// request of two tokens then waits, and one of five tokens waits behind
/// it: the controller's page counts two held requests.
///
/// The request of four tokens is let go. Five tokens are free, and both
/// fit: the first would leave three of them free, and the later one none.
/// The controller turns the later one's ticket past the band's first one,
/// and that request is placed while the first still waits: no room is
/// left. The first is placed once the other two are let go.
#[tokio::test]
async fn under_best_fit_its_controller_places_the_request_that_leaves_the_least_room() {
    let url = "grpc://127.0.0.1:8450";
    let (served, app, stage) = Box::pin(stage_holding(sized_spec("best-fit"), url)).await;
    let sized = |size| Box::pin(kept_turn(&stage, accepted_now(&app), Some("bulk"), size));
    let (stays, placed) = sized(5).await;
    assert!(placed, "the load limit has room for five tokens");
    let (leaves, placed) = sized(4).await;
    assert!(placed, "the load limit has room for four more");

    let mut small = sized(2);
    until_held(&served, 1, &mut [&mut small]).await;
    let mut snug = sized(5);
    until_held(&served, 2, &mut [&mut small, &mut snug]).await;

    drop(leaves);
    let first = first_answered(&mut snug, &mut small).await;
    let (kept, placed) = first.expect("the tighter request goes past the band's first one");
    assert!(placed, "the tighter request is placed at its turn");
    let waits_on = tokio::time::timeout(HELD, &mut small).await.is_err();
    assert!(waits_on, "the band's first request still waits");

    drop((stays, kept));
    let turned = tokio::time::timeout(WITHIN, small).await;
    let (_kept, placed) = turned.expect("the first request's turn comes");
    assert!(placed, "the first request is placed behind them");
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}
