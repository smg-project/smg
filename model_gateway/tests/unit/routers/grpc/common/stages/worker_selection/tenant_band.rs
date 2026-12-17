//! Here the gateway sends band 100 for the `interactive` priority header. Both engines use
//! the same spec and can cut that band to the tenant's maximum. A 501 alone cannot tell
//! which engine decided the request, so check the controller's cut counter.

use super::*;

const BOUND: &str = "auth:acme";

/// Only bands above `default` match, so no priority header can give `BOUND` a binding.
fn binding_the_bands_over_a_bound_tenant() -> PolicySpec {
    let mut spec = binding_the_bands_over_default(false);
    spec.tenants
        .entry(BOUND.to_owned())
        .or_default()
        .max_priority = Some(0);
    spec
}

fn cuts_in(page: &str) -> u64 {
    counted_in(page, "smg_policy_tenant_priority_cut_total ", &[])
}

/// `Ok(true)` means the controller placed the request. A refusal leaves it without a worker.
async fn turn_of(
    stage: &WorkerSelectionStage,
    app: &AppContext,
    tenant: &'static str,
    class: &'static str,
) -> Result<bool, (StatusCode, String)> {
    let mut ctx = accepted_now(app);
    ctx.input.tenant_request_meta = Some(TenantRequestMeta::new(TenantKey::new(tenant)));
    ctx.input.headers = Some(headers_asking(class));
    turned(stage, ctx).await
}

#[tokio::test]
async fn a_grpc_request_under_a_controller_is_bound_by_its_tenants_highest_band() {
    const OTHER: &str = "auth:other";
    const CLASS: &str = "interactive";
    let spec = binding_the_bands_over_a_bound_tenant();
    let pushed = spec.digest().expect("the spec's digest");
    let served = served_under(spec).await;
    let (store, holder) = (&served.store, &served.holder);
    let url = "grpc://127.0.0.1:8446";
    tell_over(store, holder, url, Role::Single, MODEL, WireModes::GRPC);
    let mode = WorkerSelectionMode::Regular;
    let (app, stage) = stage_under(&served, RouterConfig::default(), pushed, 1, mode).await;

    let mut last = None;
    let theirs = async {
        loop {
            let placed = turn_of(&stage, &app, OTHER, CLASS).await;
            if placed == Ok(true) {
                break;
            }
            last = Some(placed);
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    let theirs = tokio::time::timeout(WITHIN, theirs).await;
    assert!(
        theirs.is_ok(),
        "its controller places another tenant's band: last {last:?}"
    );
    let cuts = cuts_in(&served.page().await);
    assert_eq!(cuts, 0, "another tenant's band is its own");

    let unbound = Err((StatusCode::NOT_IMPLEMENTED, NO_PLAN_BOUND_CODE.to_owned()));
    let cut = async {
        loop {
            let refused = turn_of(&stage, &app, BOUND, CLASS).await;
            assert_eq!(refused, unbound, "the cut band is bound to nothing");
            if cuts_in(&served.page().await) > 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    let cut = tokio::time::timeout(WITHIN, cut).await;
    assert!(cut.is_ok(), "its controller cuts a frame that it decides");
    let placed = turn_of(&stage, &app, OTHER, CLASS).await;
    assert!(
        placed.is_ok(),
        "another tenant's band behind it: {placed:?}"
    );
    assert!(stands(&app), "the session stood throughout");

    served.stopped().await;
}
