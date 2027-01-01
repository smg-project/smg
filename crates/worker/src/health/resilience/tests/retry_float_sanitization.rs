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

#[cfg(feature = "runtime")]
#[test]
fn resolve_resilience_warns_when_sanitizing_invalid_retry_floats() {
    use std::{
        fmt,
        sync::{Arc, Mutex},
    };

    use tracing::{
        field::{Field, Visit},
        span::{Attributes, Id, Record},
        subscriber, Event, Level, Metadata, Subscriber,
    };

    struct Collector(Arc<Mutex<Vec<String>>>);
    struct Line(String);

    impl Visit for Line {
        fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
            if !self.0.is_empty() {
                self.0.push(' ');
            }
            self.0.push_str(&format!("{}={value:?}", field.name()));
        }
    }

    impl Subscriber for Collector {
        fn enabled(&self, metadata: &Metadata<'_>) -> bool {
            *metadata.level() <= Level::WARN
        }
        fn new_span(&self, _: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }
        fn record(&self, _: &Id, _: &Record<'_>) {}
        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn event(&self, event: &Event<'_>) {
            if *event.metadata().level() == Level::WARN {
                let mut line = Line(String::new());
                event.record(&mut line);
                if let Ok(mut guard) = self.0.lock() {
                    guard.push(line.0);
                }
            }
        }
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}
    }

    let capture = |f: &dyn Fn()| -> Vec<String> {
        let buf = Arc::new(Mutex::new(Vec::new()));
        let _second = tracing::Dispatch::new(subscriber::NoSubscriber::default());
        subscriber::with_default(Collector(Arc::clone(&buf)), f);
        buf.lock().map(|guard| guard.clone()).unwrap_or_default()
    };

    let base_retry = RetryConfig {
        backoff_multiplier: 2.5,
        jitter_factor: 0.4,
        ..RetryConfig::default()
    };
    let base_cb = CircuitBreakerConfig::default();

    // Valid overrides emit no warning.
    let clean = capture(&|| {
        let overrides = ResilienceUpdate {
            backoff_multiplier: Some(1.5),
            jitter_factor: Some(0.25),
            ..Default::default()
        };
        resolve_resilience(&base_retry, &base_cb, true, true, &overrides);
    });
    assert!(clean.is_empty(), "valid values must not warn: {clean:?}");

    // Invalid overrides warn naming field, rejected value, and fallback value.
    let override_warns = capture(&|| {
        let overrides = ResilienceUpdate {
            backoff_multiplier: Some(f32::NAN),
            jitter_factor: Some(1.5),
            ..Default::default()
        };
        resolve_resilience(&base_retry, &base_cb, true, true, &overrides);
    });
    assert!(
        override_warns.iter().any(|w| {
            w.contains("field=\"backoff_multiplier\"")
                && w.contains("rejected=NaN")
                && w.contains("fallback=2.5")
        }),
        "expected backoff_multiplier override warning, got {override_warns:?}"
    );
    assert!(
        override_warns.iter().any(|w| {
            w.contains("field=\"jitter_factor\"")
                && w.contains("rejected=1.5")
                && w.contains("fallback=0.4")
        }),
        "expected jitter_factor override warning, got {override_warns:?}"
    );

    // Invalid base floats warn naming field, rejected value, and default fallback.
    let base_warns = capture(&|| {
        let bad_base = RetryConfig {
            backoff_multiplier: 0.5,
            jitter_factor: f32::NAN,
            ..RetryConfig::default()
        };
        resolve_resilience(
            &bad_base,
            &base_cb,
            true,
            true,
            &ResilienceUpdate::default(),
        );
    });
    assert!(
        base_warns.iter().any(|w| {
            w.contains("field=\"backoff_multiplier\"")
                && w.contains("rejected=0.5")
                && w.contains("fallback=1.5")
        }),
        "expected base backoff_multiplier warning, got {base_warns:?}"
    );
    assert!(
        base_warns.iter().any(|w| {
            w.contains("field=\"jitter_factor\"")
                && w.contains("rejected=NaN")
                && w.contains("fallback=0.2")
        }),
        "expected base jitter_factor warning, got {base_warns:?}"
    );
}
