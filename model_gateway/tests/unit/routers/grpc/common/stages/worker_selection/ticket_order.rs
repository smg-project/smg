use futures::FutureExt;

use super::*;
use crate::routers::common::placement::hold::banded_spec;

const HELD: Duration = Duration::from_millis(300);

fn on_a_pair(mut spec: PolicySpec) -> PolicySpec {
    spec.bindings = holding_spec(60_000, true).bindings;
    let batch = spec.admissions.get_mut("batch");
    let batch = batch.expect("the spec's admission");
    let listed = batch.load_limits.remove("single").expect("the single role");
    batch.load_limits.insert("prefill".to_owned(), listed);
    spec
}

async fn stage_holding(
    spec: PolicySpec,
    mode: WorkerSelectionMode,
    [first, decode]: [&str; 2],
) -> (Served, AppContext, WorkerSelectionStage) {
    let pair = !matches!(mode, WorkerSelectionMode::Regular);
    let spec = if pair { on_a_pair(spec) } else { spec };
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    let (store, holder) = (&served.store, &served.holder);
    let tell = |url, role| tell_over(store, holder, url, role, MODEL, WireModes::GRPC);
    if pair {
        tell(first, Role::Prefill);
        tell(decode, Role::Decode);
    } else {
        tell(first, Role::Single);
    }
    let settings = RouterConfig::default();
    let told = if pair { 2 } else { 1 };
    let (app, stage) = stage_under(&served, settings, pushed, told, mode).await;
    (served, app, stage)
}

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

fn waits<F: Future + Unpin>(request: &mut F) -> bool {
    request.now_or_never().is_none()
}

fn batch_counted(page: &str, family: &str, band: i32, word: &str) -> u64 {
    let band = format!(r#"band="{band}""#);
    let labels = [r#"admission="batch""#, band.as_str(), word];
    counted_in(page, family, &labels)
}

fn held_in(page: &str, band: i32) -> u64 {
    let family = "smg_policy_admission_requests_total{";
    batch_counted(page, family, band, r#"result="held""#)
}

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

async fn a_starved_ticket_takes_the_room_ahead_of_a_higher_band(mode: WorkerSelectionMode) {
    let words = serde_json::json!({ "starvation_threshold_ms": 2_000 });
    let urls = ["grpc://127.0.0.1:8447", "grpc://127.0.0.1:8461"];
    let (served, app, stage) = Box::pin(stage_holding(banded_spec(words), mode, urls)).await;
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

#[tokio::test]
async fn a_starved_ticket_of_its_controller_takes_the_room_ahead_of_a_higher_band() {
    let mode = WorkerSelectionMode::Regular;
    Box::pin(a_starved_ticket_takes_the_room_ahead_of_a_higher_band(mode)).await;
}

#[tokio::test]
async fn a_starved_pair_of_its_controller_takes_the_room_ahead_of_a_higher_band() {
    let mode = WorkerSelectionMode::PrefillDecode;
    Box::pin(a_starved_ticket_takes_the_room_ahead_of_a_higher_band(mode)).await;
}

/// The starvation threshold stays under the minute a ticket waits at the longest, as the validator
/// asks.
fn sized_spec(order: &str) -> PolicySpec {
    let words = serde_json::json!({
        "starvation_threshold_ms": 30_000,
        "order": order,
    });
    let mut text = serde_json::to_value(banded_spec(words)).expect("the spec's text");
    let batch = &mut text["admissions"]["batch"];
    let sized =
        serde_json::json!({ "single": [{ "limit": 10, "metrics": [{ "name": "sent.tokens" }] }] });
    batch["load_limits"] = sized;
    batch["scheduler"]["size"] = 8.into();
    let queues = batch["scheduler"]["queues"].as_array_mut();
    for queue in queues.expect("the scheduler's queues") {
        queue["size"] = 8.into();
    }
    serde_json::from_value(text).expect("a spec whose load limit reads tokens")
}

async fn first_fit_places_a_small_request_past_a_large_one(mode: WorkerSelectionMode) {
    let urls = ["grpc://127.0.0.1:8448", "grpc://127.0.0.1:8462"];
    let (served, app, stage) = Box::pin(stage_holding(sized_spec("first-fit"), mode, urls)).await;
    let sized = |size| Box::pin(kept_turn(&stage, accepted_now(&app), Some("bulk"), size));
    let (stays, placed) = sized(6).await;
    assert!(placed, "the load limit has room for six tokens");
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

#[tokio::test]
async fn under_first_fit_its_controller_places_a_small_request_while_a_large_one_waits() {
    let mode = WorkerSelectionMode::Regular;
    Box::pin(first_fit_places_a_small_request_past_a_large_one(mode)).await;
}

#[tokio::test]
async fn under_first_fit_its_controller_places_a_small_pair_while_a_large_one_waits() {
    let mode = WorkerSelectionMode::PrefillDecode;
    Box::pin(first_fit_places_a_small_request_past_a_large_one(mode)).await;
}

const ONE: &str = "auth:one";

const OTHER: &str = "auth:other";

fn accepted_of(app: &AppContext, tenant: &str) -> RequestContext {
    let mut ctx = accepted_now(app);
    let caller = TenantRequestMeta::new(TenantKey::new(tenant));
    ctx.input.tenant_request_meta = Some(caller.with_extension(AcceptedAt::now()));
    ctx
}

async fn until_held<F: Future + Unpin>(served: &Served, filed: u64, waiting: &mut [F]) {
    let its_ticket = |page: &str| held_in(page, -100) >= filed;
    let drive = || assert!(waiting.iter_mut().all(waits), "each request waits");
    until_its_page(served, "a ticket of the band -100", drive, its_ticket).await;
}

async fn tenant_fair_turns_another_tenant_past_a_tenants_second(mode: WorkerSelectionMode) {
    let urls = ["grpc://127.0.0.1:8449", "grpc://127.0.0.1:8463"];
    let (served, app, stage) = Box::pin(stage_holding(sized_spec("tenant-fair"), mode, urls)).await;
    let sized = |size| Box::pin(kept_turn(&stage, accepted_now(&app), Some("bulk"), size));
    let (stays, placed) = sized(6).await;
    assert!(placed, "the load limit has room for six tokens");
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

#[tokio::test]
async fn under_tenant_fair_its_controller_places_another_tenant_past_a_tenants_second_request() {
    let mode = WorkerSelectionMode::Regular;
    Box::pin(tenant_fair_turns_another_tenant_past_a_tenants_second(mode)).await;
}

#[tokio::test]
async fn under_tenant_fair_its_controller_places_another_tenants_pair_past_a_tenants_second_one() {
    let mode = WorkerSelectionMode::PrefillDecode;
    Box::pin(tenant_fair_turns_another_tenant_past_a_tenants_second(mode)).await;
}

async fn best_fit_places_the_request_that_leaves_the_least_room(mode: WorkerSelectionMode) {
    let urls = ["grpc://127.0.0.1:8450", "grpc://127.0.0.1:8464"];
    let (served, app, stage) = Box::pin(stage_holding(sized_spec("best-fit"), mode, urls)).await;
    let sized = |size| Box::pin(kept_turn(&stage, accepted_now(&app), Some("bulk"), size));
    let (stays, placed) = sized(5).await;
    assert!(placed, "the load limit has room for five tokens");
    let (leaves, placed) = sized(5).await;
    assert!(placed, "five more fill the worker");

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

#[tokio::test]
async fn under_best_fit_its_controller_places_the_request_that_leaves_the_least_room() {
    let mode = WorkerSelectionMode::Regular;
    Box::pin(best_fit_places_the_request_that_leaves_the_least_room(mode)).await;
}

#[tokio::test]
async fn under_best_fit_its_controller_places_the_pair_that_leaves_the_least_room() {
    let mode = WorkerSelectionMode::PrefillDecode;
    Box::pin(best_fit_places_the_request_that_leaves_the_least_room(mode)).await;
}
