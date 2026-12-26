use std::env;

/// Environment variable specifying reproducible build timestamps in seconds since the Unix epoch.
pub(crate) const SOURCE_DATE_EPOCH: &str = "SOURCE_DATE_EPOCH";

/// Resolves the build timestamp in `YYYY-MM-DD HH:MM:SS UTC`.
///
/// Uses `now()` only when `SOURCE_DATE_EPOCH` is absent. Returns an actionable error when the
/// variable is present with non-UTF-8 bytes or a value that is not a base-10 integer.
pub(crate) fn resolve_build_time(
    source_date_epoch: Result<String, env::VarError>,
    now: impl FnOnce() -> i64,
) -> Result<String, String> {
    let secs = match source_date_epoch {
        Err(env::VarError::NotPresent) => now(),
        Err(env::VarError::NotUnicode(_)) => {
            return Err(format!(
                "{SOURCE_DATE_EPOCH} must be valid UTF-8 integer seconds since the Unix epoch"
            ));
        }
        Ok(raw) => raw.parse::<i64>().map_err(|err| {
            format!(
                "invalid {SOURCE_DATE_EPOCH} {raw:?}: expected integer seconds since the Unix epoch ({err})"
            )
        })?,
    };
    Ok(format_utc_timestamp(secs))
}

/// Formats a Unix timestamp in seconds as `YYYY-MM-DD HH:MM:SS UTC` using Howard Hinnant's
/// proleptic Gregorian civil-from-days algorithm.
pub(crate) fn format_utc_timestamp(unix_secs: i64) -> String {
    let days = unix_secs.div_euclid(86_400);
    let sod = unix_secs.rem_euclid(86_400);
    let hour = sod / 3_600;
    let minute = (sod % 3_600) / 60;
    let second = sod % 60;

    let z = days.saturating_add(719_468);
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);

    format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02} UTC")
}
