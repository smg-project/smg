use super::*;

#[test]
fn test_backoff_calculation() {
    let manager = ReconnectionManager::new();
    assert_eq!(manager.calculate_backoff(0), Duration::ZERO);
    assert_eq!(manager.calculate_backoff(1), Duration::from_millis(500));
    assert_eq!(manager.calculate_backoff(2), Duration::from_millis(1000));
    assert_eq!(manager.calculate_backoff(5), Duration::from_millis(8000));
    assert_eq!(manager.calculate_backoff(7), Duration::from_secs(30));
    assert_eq!(manager.calculate_backoff(u32::MAX), Duration::from_secs(30));
}

#[test]
fn backoff_does_not_truncate_large_max_or_base_delays() {
    // 2^64 milliseconds: `as_millis() as u64` wraps to 0.
    let two_pow_64_ms = Duration::new(18_446_744_073_709_551, 616_000_000);
    assert_eq!(two_pow_64_ms.as_millis(), 1u128 << 64);

    let wrapped_max = ReconnectionManager {
        max_retries: 5,
        base_delay: Duration::from_millis(500),
        max_delay: two_pow_64_ms,
    };
    assert_eq!(wrapped_max.calculate_backoff(1), Duration::from_millis(500));
    assert_eq!(
        wrapped_max.calculate_backoff(2),
        Duration::from_millis(1000)
    );
    assert_eq!(wrapped_max.calculate_backoff(200), two_pow_64_ms);

    let max_cap = ReconnectionManager {
        max_retries: 5,
        base_delay: Duration::from_millis(500),
        max_delay: Duration::MAX,
    };
    assert_eq!(max_cap.calculate_backoff(1), Duration::from_millis(500));
    assert_eq!(max_cap.calculate_backoff(200), Duration::MAX);
    assert_eq!(max_cap.calculate_backoff(u32::MAX), Duration::MAX);

    let max_base = ReconnectionManager {
        max_retries: 5,
        base_delay: Duration::MAX,
        max_delay: Duration::MAX,
    };
    assert_eq!(max_base.calculate_backoff(1), Duration::MAX);
    assert_eq!(max_base.calculate_backoff(2), Duration::MAX);

    let clamped = ReconnectionManager {
        max_retries: 5,
        base_delay: Duration::from_secs(60),
        max_delay: Duration::from_secs(10),
    };
    assert_eq!(clamped.calculate_backoff(1), Duration::from_secs(10));
}

#[test]
fn backoff_preserves_sub_millisecond_precision_and_zero_base() {
    let sub_ms = ReconnectionManager {
        max_retries: 5,
        base_delay: Duration::from_micros(500),
        max_delay: Duration::from_millis(5),
    };
    assert_eq!(sub_ms.calculate_backoff(0), Duration::ZERO);
    assert_eq!(sub_ms.calculate_backoff(1), Duration::from_micros(500));
    assert_eq!(sub_ms.calculate_backoff(2), Duration::from_millis(1));
    assert_eq!(sub_ms.calculate_backoff(4), Duration::from_millis(4));
    assert_eq!(sub_ms.calculate_backoff(5), Duration::from_millis(5));

    let one_ns = ReconnectionManager {
        max_retries: 5,
        base_delay: Duration::from_nanos(1),
        max_delay: Duration::MAX,
    };
    assert_eq!(one_ns.calculate_backoff(1), Duration::from_nanos(1));
    assert_eq!(
        one_ns.calculate_backoff(33),
        Duration::from_nanos(1u64 << 32)
    );
    assert_eq!(one_ns.calculate_backoff(129), Duration::MAX);

    let zero_base = ReconnectionManager {
        max_retries: 5,
        base_delay: Duration::ZERO,
        max_delay: Duration::from_secs(30),
    };
    assert_eq!(zero_base.calculate_backoff(1), Duration::ZERO);
    assert_eq!(zero_base.calculate_backoff(u32::MAX), Duration::ZERO);
}
