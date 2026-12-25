use std::sync::Arc;

use super::super::limiter::{LimitKind, NativeRealtimeLimiter, NativeRealtimeLimits};
use crate::tenant::TenantKey;

#[test]
fn pending_and_active_limits_isolate_tenants_and_promote_atomically() {
    let limits = NativeRealtimeLimits {
        max_pending_total: 3,
        max_pending_per_tenant: 2,
        max_sessions_total: 2,
        max_sessions_per_tenant: 1,
        ..NativeRealtimeLimits::default()
    };
    let limiter = Arc::new(NativeRealtimeLimiter::new(limits));
    let t1 = TenantKey::from("auth:t1");
    let t2 = TenantKey::from("auth:t2");

    let p1 = limiter.try_acquire_pending(t1.clone()).unwrap();
    let p2 = limiter.try_acquire_pending(t1.clone()).unwrap();
    assert_eq!(
        limiter.try_acquire_pending(t1.clone()).unwrap_err(),
        LimitKind::PendingPerTenant
    );
    let p3 = limiter.try_acquire_pending(t2.clone()).unwrap();
    assert_eq!(
        limiter
            .try_acquire_pending(TenantKey::from("auth:t3"))
            .unwrap_err(),
        LimitKind::PendingTotal
    );
    assert_eq!(limiter.snapshot(), (3, 0));

    let a1 = limiter.promote(p1).unwrap();
    assert_eq!(limiter.snapshot(), (2, 1));
    assert_eq!(limiter.promote(p2).unwrap_err(), LimitKind::ActivePerTenant);
    assert_eq!(limiter.snapshot(), (1, 1));

    let a2 = limiter.promote(p3).unwrap();
    assert_eq!(limiter.snapshot(), (0, 2));
    assert_eq!(
        limiter
            .try_acquire_active(TenantKey::from("auth:t3"))
            .unwrap_err(),
        LimitKind::ActiveTotal
    );

    drop(a1);
    drop(a2);
    assert_eq!(limiter.snapshot(), (0, 0));
}
