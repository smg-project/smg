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
