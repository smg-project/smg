//! A tenant's highest band under a controller, over the gRPC stage. The
//! controller's spec states `tenants`. A request states its band to the
//! controller with its ask, and the controller cuts that band to the
//! highest of the request's tenant where it decides the request. The
//! binding of the cut band takes the request, and the controller counts
//! the cut.

use super::*;

/// The tenant that the case's spec holds to the band zero.
const BOUND: &str = "auth:acme";

/// [`binding_the_bands_over_default`] for a single request, whose
/// `tenants` holds [`BOUND`] to the band zero: no binding takes a request
/// of that tenant, whatever band it states. The section is laid into the
/// spec's text and the text is read back.
fn binding_the_bands_over_a_bound_tenant() -> PolicySpec {
    let spec = binding_the_bands_over_default(false);
    let mut text = serde_json::to_value(spec).expect("the spec's text");
    text["tenants"] = serde_json::json!({ BOUND: { "max_priority": 0 } });
    serde_json::from_value(text).expect("a spec with the section `tenants`")
}

/// The cuts that `page` tells, a read of a controller's admin page
/// ([`Served::page`]): the requests whose band the controller's engine cut
/// to the highest of their tenant.
fn cuts_in(page: &str) -> u64 {
    counted_in(page, "smg_policy_tenant_priority_cut_total ", &[])
}

/// One turn of `stage` for a generate request of [`MODEL`] of the tenant
/// `tenant`, under the priority header `class`. Its answer is [`turned`]'s.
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

/// Under a controller a gRPC request is bound by the highest band of its
/// tenant. The controller's spec binds the bands over `default` alone, and
/// its `tenants` holds one tenant to the band zero
/// ([`binding_the_bands_over_a_bound_tenant`]). The gateway takes that
/// spec. Every tenant's highest class is `system` at this gateway, so a
/// request under the priority header `interactive` states the band 100
/// with its ask.
///
/// Another tenant's request of that class keeps its band. The case asks it
/// until the controller's own answer places one, and the controller's page
/// counts no cut.
///
/// The bound tenant's request of that class is cut to the band zero, which
/// no binding takes. The stage answers it the 501 of a model with no plan
/// bound, and the request takes no worker, whoever decides it: the
/// gateway's own engine runs the same spec. The case asks it until the
/// controller's page counts a cut, so the controller cut a frame that it
/// decided. Another tenant's request is still placed behind it.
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
    let settings = RouterConfig {
        priority_scheduler_default_max_class: "system".to_owned(),
        ..RouterConfig::default()
    };
    let mode = WorkerSelectionMode::Regular;
    let (app, stage) = stage_under(&served, settings, pushed, 1, mode).await;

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
