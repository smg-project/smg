use super::*;

fn enforcing(by: RateLimitBy, requests: Option<u32>) -> Limit {
    Limit::new(by, requests, None, 1.0).enforcing(true)
}

fn judge(limits: &[Limit], tenant: u64) -> bool {
    super::judge(limits, true, tenant, 0, MINUTE, |_| ()).is_none()
}

/// Past the bound, overflow tenants share one fallback budget of the limit's size, and a limit
/// with `shared: true` still bounds every request together.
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
        "takes the shared overflow fallback budget and the last of the shared budget"
    );
    assert!(
        !judge(&limits, tenant(tenants + 1)),
        "both the overflow fallback and shared budgets are spent"
    );
    assert_eq!(limits[0].counted("past-bound"), 1);
    assert_eq!(limits[0].counted("refused"), 1);
    assert_eq!(limits[0].held(), TENANTS);
    assert_eq!(limits[1].counted("passed"), tenants + 1);
    assert_eq!(limits[1].counted("refused"), 1);
}
