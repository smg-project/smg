use std::{env, ffi::OsString};

use super::*;

#[path = "../../../build_time.rs"]
mod build_time;

#[test]
fn source_date_epoch_zero_formats_unix_epoch_without_calling_clock() {
    let timestamp = build_time::resolve_build_time(Ok("0".to_string()), || {
        panic!("clock fallback must not run when SOURCE_DATE_EPOCH is set")
    })
    .expect("epoch zero is valid");
    assert_eq!(timestamp, "1970-01-01 00:00:00 UTC");
}

#[test]
fn source_date_epoch_absent_uses_clock_fallback() {
    let timestamp =
        build_time::resolve_build_time(Err(env::VarError::NotPresent), || 1_798_269_182)
            .expect("absent SOURCE_DATE_EPOCH uses clock fallback");
    assert_eq!(timestamp, "2026-12-26 07:13:02 UTC");
}

#[test]
fn source_date_epoch_malformed_fails_with_actionable_diagnostic() {
    for raw in [
        "",
        "   ",
        "invalid",
        " 0 ",
        "12.34",
        "99999999999999999999999999",
    ] {
        let err = build_time::resolve_build_time(Ok(raw.to_string()), || {
            panic!("clock fallback must not run for malformed SOURCE_DATE_EPOCH {raw:?}")
        })
        .expect_err("malformed SOURCE_DATE_EPOCH must fail");
        assert!(
            err.contains(build_time::SOURCE_DATE_EPOCH),
            "diagnostic should name SOURCE_DATE_EPOCH: {err}"
        );
        assert!(
            err.contains(&format!("{raw:?}")),
            "diagnostic should include offending value {raw:?}: {err}"
        );
    }

    let err = build_time::resolve_build_time(
        Err(env::VarError::NotUnicode(OsString::from("bad"))),
        || panic!("clock fallback must not run for non-UTF-8 SOURCE_DATE_EPOCH"),
    )
    .expect_err("non-UTF-8 SOURCE_DATE_EPOCH must fail");
    assert!(
        err.contains(build_time::SOURCE_DATE_EPOCH),
        "diagnostic should name SOURCE_DATE_EPOCH: {err}"
    );
}

#[test]
fn source_date_epoch_four_digit_year_bounds() {
    let max_ts =
        build_time::resolve_build_time(Ok(build_time::MAX_SOURCE_DATE_EPOCH.to_string()), || {
            panic!("clock fallback must not run when SOURCE_DATE_EPOCH is set")
        })
        .expect("9999-12-31 23:59:59 UTC is valid");
    assert_eq!(max_ts, "9999-12-31 23:59:59 UTC");
    assert_eq!(max_ts.len(), "YYYY-MM-DD HH:MM:SS UTC".len());

    let overflow_year = (build_time::MAX_SOURCE_DATE_EPOCH + 1).to_string();
    for raw in ["-1", overflow_year.as_str(), "1700000000000"] {
        let err = build_time::resolve_build_time(Ok(raw.to_string()), || {
            panic!("clock fallback must not run for out-of-range SOURCE_DATE_EPOCH {raw:?}")
        })
        .expect_err("out-of-range SOURCE_DATE_EPOCH must fail");
        assert!(
            err.contains(build_time::SOURCE_DATE_EPOCH),
            "diagnostic should name SOURCE_DATE_EPOCH: {err}"
        );
        assert!(
            err.contains(&format!("{raw:?}")),
            "diagnostic should include offending value {raw:?}: {err}"
        );
    }
}

#[test]
fn format_utc_timestamp_handles_calendar_boundaries() {
    let cases = [
        (-86_400, "1969-12-31 00:00:00 UTC"),
        (0, "1970-01-01 00:00:00 UTC"),
        (951_782_400, "2000-02-29 00:00:00 UTC"),
        (1_709_164_800, "2024-02-29 00:00:00 UTC"),
        (4_107_542_400, "2100-03-01 00:00:00 UTC"),
    ];
    for (secs, expected) in cases {
        assert_eq!(build_time::format_utc_timestamp(secs), expected, "{secs}");
    }
}

#[test]
fn baked_version_and_build_time_are_populated() {
    assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
    assert_eq!(BUILD_TIME.len(), "YYYY-MM-DD HH:MM:SS UTC".len());
    assert!(BUILD_TIME.ends_with(" UTC"), "BUILD_TIME={BUILD_TIME:?}");
}
