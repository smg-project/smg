//! The class admission resolves a request to, beside the class a placement
//! states of the same request to Grand Central: one answer.
use std::sync::Arc;

use smg_external_router::metrics::BoundedLabels;

use super::*;
use crate::middleware::scheduler::{
    PriorityScheduler, SchedulerSettings, StaticTenantPolicyResolver,
};

/// [`Class::admitted`] answers the class admission resolves a request to,
/// for each word a priority header carries and with none, under each of
/// the four classes as the tenant's highest: the same two steps. A
/// placement's band is read off the first, so a binding that matches by a
/// band takes the requests admission runs in it.
#[test]
fn the_class_a_placement_states_is_the_class_admission_resolves() {
    let settings = SchedulerSettings::from_cli_and_yaml(true, Class::Default, 32, None).unwrap();
    let headers = [
        None,
        Some("system"),
        Some("Interactive"),
        Some(" default "),
        Some("bulk"),
        Some("urgent"),
        Some(""),
    ];
    let tenant = TenantKey::new("auth:acme");
    for max_class in Class::ALL {
        let state = SchedulerState {
            scheduler: PriorityScheduler::new(&settings, 256).unwrap(),
            resolver: Arc::new(StaticTenantPolicyResolver::with_default(max_class)),
            rate_limiter: None,
            tenant_labels: BoundedLabels::new(4),
        };
        for header in headers {
            let mut request = Request::builder();
            if let Some(word) = header {
                request = request.header(PRIORITY_HEADER, word);
            }
            let request = request.body(Body::empty()).unwrap();
            let resolved = resolve_priority(&request, &state, &tenant);
            assert_eq!(
                Class::admitted(header, max_class),
                resolved.effective,
                "{header:?} under {max_class:?}"
            );
        }
    }
}

/// The 503 of a request that an arrival of the policy spec put out counts
/// as `preempted` in the scheduler's admit bucket. With the priority
/// scheduler on, a request of the default class is admitted, and its
/// handler answers what the placement's watch answers for a request that
/// was put out: the 503 that bears `X-SMG-Preempted`. The admission layer
/// reads that header: it counts the request once under `preempted`, and
/// not under `admitted`.
#[test]
fn a_request_the_policy_spec_put_out_counts_as_preempted_in_the_admit_bucket() {
    use std::num::NonZeroU16;

    use axum::{http::StatusCode, middleware::from_fn_with_state, routing::post, Router};
    use tower::ServiceExt;

    use crate::{
        observability::metrics::test_support::render_with_recorder, routers::common::placement,
    };

    let settings = SchedulerSettings::from_cli_and_yaml(true, Class::Default, 32, None).unwrap();
    let state = Arc::new(SchedulerState {
        scheduler: PriorityScheduler::new(&settings, 256).unwrap(),
        resolver: Arc::new(StaticTenantPolicyResolver::with_default(Class::Default)),
        rate_limiter: None,
        tenant_labels: BoundedLabels::new(4),
    });
    let put_out = || async { placement::preempted(Some(NonZeroU16::MIN)) };
    let app = Router::new()
        .route("/v1/chat/completions", post(put_out))
        .layer(from_fn_with_state(state, priority_admission_middleware));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let rendered = render_with_recorder(|| {
        let request = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .body(Body::empty())
            .unwrap();
        let answer = runtime.block_on(app.oneshot(request)).unwrap();
        assert_eq!(answer.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(answer.headers().contains_key(HEADER_X_SMG_PREEMPTED));
    });
    let preempted = "smg_scheduler_admit_total{class=\"default\",outcome=\"preempted\"} 1";
    assert!(rendered.contains(preempted), "{rendered}");
    let admitted = "smg_scheduler_admit_total{class=\"default\",outcome=\"admitted\"}";
    assert!(!rendered.contains(admitted), "{rendered}");
}
