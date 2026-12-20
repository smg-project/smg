use std::sync::Arc;

use smg_external_router::metrics::BoundedLabels;

use super::*;
use crate::middleware::scheduler::{
    PriorityScheduler, SchedulerSettings, StaticTenantPolicyResolver,
};

#[test]
fn admission_resolves_the_headers_class_under_the_tenants_highest() {
    let settings = SchedulerSettings::from_cli_and_yaml(true, Class::Default, 32, None).unwrap();
    let tenant = TenantKey::new("auth:acme");
    for (header, max_class, admitted) in [
        (None, Class::System, Class::Default),
        (None, Class::Bulk, Class::Bulk),
        (Some("system"), Class::System, Class::System),
        (Some("system"), Class::Default, Class::Default),
        (Some(" Interactive "), Class::System, Class::Interactive),
        (Some("bulk"), Class::Interactive, Class::Bulk),
        (Some("urgent"), Class::System, Class::Default),
        (Some(""), Class::System, Class::Default),
    ] {
        let state = SchedulerState {
            scheduler: PriorityScheduler::new(&settings, 256).unwrap(),
            resolver: Arc::new(StaticTenantPolicyResolver::with_default(max_class)),
            rate_limiter: None,
            tenant_labels: BoundedLabels::new(4),
        };
        let mut request = Request::builder();
        if let Some(word) = header {
            request = request.header(PRIORITY_HEADER, word);
        }
        let request = request.body(Body::empty()).unwrap();
        let resolved = resolve_priority(&request, &state, &tenant);
        assert_eq!(
            resolved.effective, admitted,
            "{header:?} under {max_class:?}"
        );
    }
}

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
