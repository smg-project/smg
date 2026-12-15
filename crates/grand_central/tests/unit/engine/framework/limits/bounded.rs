//! A limit of the whole admission bounds the tenants that a full table passes uncounted.

use super::*;

fn enforcing(by: RateLimitBy, requests: Option<u32>) -> Limit {
    Limit::new(by, requests, None, 1.0).enforcing(true)
}

fn judge(limits: &[Limit], tenant: u64) -> bool {
    super::judge(limits, true, tenant, 0, MINUTE, |_| ()).is_none()
}

/// rate-limit-tenants.md, "How a budget is counted": past the bound a new tenant
/// passes a limit by tenant uncounted, and a limit with `shared: true` still bounds
/// them all. Its refusal counts nothing past the bound.
#[test]
fn a_shared_limit_still_bounds_the_tenants_past_the_bound() {
    let tenants = u64::try_from(TENANTS).expect("a count that fits");
    let whole = u32::try_from(TENANTS + 1).expect("a count that fits");
    let limits = [
        enforcing(RateLimitBy::Tenant, Some(1)),
        enforcing(RateLimitBy::Admission, Some(whole)),
    ];
    for number in 0..tenants {
        assert!(judge(&limits, tenant(number)), "tenant {number} has room");
    }
    assert!(
        judge(&limits, tenant(tenants)),
        "the last of the shared budget"
    );
    assert!(
        !judge(&limits, tenant(tenants + 1)),
        "the shared budget is spent"
    );
    assert_eq!(limits[0].counted("past-bound"), 1);
    assert_eq!(limits[0].held(), TENANTS);
    assert_eq!(limits[1].counted("passed"), tenants + 1);
    assert_eq!(limits[1].counted("refused"), 1);
}
