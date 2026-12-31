use super::*;

#[test]
fn resolve_resilience_sanitizes_invalid_retry_float_overrides_to_base() {
    let base_retry = RetryConfig {
        backoff_multiplier: 2.5,
        jitter_factor: 0.4,
        ..RetryConfig::default()
    };
    let base_cb = CircuitBreakerConfig::default();

    for bad_backoff in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -1.0,
        0.0,
        0.5,
        0.999,
    ] {
        let overrides = ResilienceUpdate {
            backoff_multiplier: Some(bad_backoff),
            ..Default::default()
        };
        let (resolved, _) = resolve_resilience(&base_retry, &base_cb, true, true, &overrides);
        assert_eq!(
            resolved.retry.backoff_multiplier, 2.5,
            "invalid backoff_multiplier={bad_backoff} must fall back to valid base"
        );
    }

    for bad_jitter in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.1,
        -1.0,
        1.01,
        2.0,
    ] {
        let overrides = ResilienceUpdate {
            jitter_factor: Some(bad_jitter),
            ..Default::default()
        };
        let (resolved, _) = resolve_resilience(&base_retry, &base_cb, true, true, &overrides);
        assert_eq!(
            resolved.retry.jitter_factor, 0.4,
            "invalid jitter_factor={bad_jitter} must fall back to valid base"
        );
    }
}

#[test]
fn resolve_resilience_sanitizes_invalid_base_retry_floats_to_defaults() {
    let defaults = RetryConfig::default();
    let base_cb = CircuitBreakerConfig::default();

    for (bad_backoff, bad_jitter) in [
        (f32::NAN, f32::NAN),
        (f32::INFINITY, f32::INFINITY),
        (f32::NEG_INFINITY, f32::NEG_INFINITY),
        (0.5, -0.5),
        (-2.0, 1.5),
    ] {
        let bad_base = RetryConfig {
            backoff_multiplier: bad_backoff,
            jitter_factor: bad_jitter,
            ..defaults.clone()
        };
        let (resolved, _) = resolve_resilience(
            &bad_base,
            &base_cb,
            true,
            true,
            &ResilienceUpdate::default(),
        );
        assert_eq!(
            resolved.retry.backoff_multiplier, defaults.backoff_multiplier,
            "invalid base backoff_multiplier={bad_backoff} must fall back to default"
        );
        assert_eq!(
            resolved.retry.jitter_factor, defaults.jitter_factor,
            "invalid base jitter_factor={bad_jitter} must fall back to default"
        );

        // Both override and base invalid also fall back to defaults.
        let bad_override = ResilienceUpdate {
            backoff_multiplier: Some(f32::NAN),
            jitter_factor: Some(f32::INFINITY),
            ..Default::default()
        };
        let (resolved_both, _) = resolve_resilience(&bad_base, &base_cb, true, true, &bad_override);
        assert_eq!(
            resolved_both.retry.backoff_multiplier,
            defaults.backoff_multiplier
        );
        assert_eq!(resolved_both.retry.jitter_factor, defaults.jitter_factor);
    }
}

#[test]
fn resolve_resilience_preserves_valid_and_boundary_retry_floats() {
    let base_retry = RetryConfig::default();
    let base_cb = CircuitBreakerConfig::default();

    for (backoff, jitter) in [(1.0, 0.0), (1.0, 1.0), (2.0, 0.5), (4.5, 0.25)] {
        let overrides = ResilienceUpdate {
            backoff_multiplier: Some(backoff),
            jitter_factor: Some(jitter),
            ..Default::default()
        };
        let (resolved, _) = resolve_resilience(&base_retry, &base_cb, true, true, &overrides);
        assert_eq!(resolved.retry.backoff_multiplier, backoff);
        assert_eq!(resolved.retry.jitter_factor, jitter);
    }
}
