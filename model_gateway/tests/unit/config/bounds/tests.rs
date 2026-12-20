use super::*;

type FloatSetter = fn(&mut RouterConfig, f32);
type CountSetter = fn(&mut RouterConfig, Option<u64>);

fn refusal(config: &RouterConfig) -> (String, String, String) {
    match validate(config) {
        Err(ConfigError::InvalidValue {
            field,
            value,
            reason,
        }) => (field, value, reason),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn the_default_configuration_is_within_every_bound() {
    assert!(validate(&RouterConfig::default()).is_ok());
}

#[test]
fn every_row_names_a_distinct_field() {
    let rows = rows(&RouterConfig::default());
    let mut fields: Vec<_> = rows.iter().map(|row| row.field).collect();
    fields.sort_unstable();
    fields.dedup();
    assert_eq!(fields.len(), rows.len());
}

#[test]
fn unit_fractions_refuse_nan_infinities_and_values_outside_zero_to_one() {
    let knobs: [(&str, FloatSetter); 2] = [
        ("worker_warmup_share", |config, value| {
            config.worker_warmup_share = value;
        }),
        ("worker_warmup_thin_ratio", |config, value| {
            config.worker_warmup_thin_ratio = value;
        }),
    ];
    for (field, set) in knobs {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 1.5, 1e30] {
            let mut config = RouterConfig::default();
            set(&mut config, bad);
            let (named, _, reason) = refusal(&config);
            assert_eq!(named, field, "{field} = {bad}");
            assert!(
                reason.starts_with("Must be a finite value from 0.0 to 1.0"),
                "{field} = {bad}: {reason}"
            );
        }
        for good in [0.0, 0.25, 1.0] {
            let mut config = RouterConfig::default();
            set(&mut config, good);
            assert!(validate(&config).is_ok(), "{field} = {good}");
        }
    }
    let config = RouterConfig {
        worker_warmup_share: f32::NAN,
        ..RouterConfig::default()
    };
    assert_eq!(refusal(&config).1, "NaN");
}

/// A value under the floor is refused: 1 for a plain count, one 1024-byte unit for the media
/// budget, which rounds anything smaller to 0.
#[test]
fn optional_counts_refuse_values_under_their_floor_and_take_unset_or_the_floor() {
    let knobs: [(&str, CountSetter, u64); 2] = [
        (
            "multimodal_max_inflight_bytes",
            |config, value| {
                config.multimodal_max_inflight_bytes =
                    value.map(|n| usize::try_from(n).expect("fits"));
            },
            INFLIGHT_UNIT_BYTES as u64,
        ),
        (
            "rdma_slot_ttl_s",
            |config, value| {
                config.rdma_slot_ttl_s = value;
            },
            1,
        ),
    ];
    for (field, set, floor) in knobs {
        let mut config = RouterConfig::default();
        for bad in [0, floor - 1] {
            set(&mut config, Some(bad));
            let (named, value, reason) = refusal(&config);
            assert_eq!(named, field, "{field} = {bad}");
            assert_eq!(value, bad.to_string(), "{field}");
            assert!(
                reason.starts_with(&format!("Must be at least {floor} when set")),
                "{field}: {reason}"
            );
        }
        for good in [None, Some(floor), Some(1 << 30)] {
            set(&mut config, good);
            assert!(validate(&config).is_ok(), "{field} = {good:?}");
        }
    }
}

#[test]
fn a_refused_float_prints_as_written() {
    let config = RouterConfig {
        // Inexact in binary: widened to f64 it would print 1.100000023841858.
        worker_warmup_share: 1.1,
        ..RouterConfig::default()
    };
    assert_eq!(refusal(&config).1, "1.1");
}
