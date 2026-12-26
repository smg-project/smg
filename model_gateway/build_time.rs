use std::env;

/// Environment variable specifying reproducible build timestamps in seconds since the Unix epoch.
pub(crate) const SOURCE_DATE_EPOCH: &str = "SOURCE_DATE_EPOCH";

/// Maximum Unix timestamp (`9999-12-31 23:59:59 UTC`) representable as a four-digit UTC year.
pub(crate) const MAX_SOURCE_DATE_EPOCH: i64 = 253_402_300_799;

/// Resolves the build timestamp in `YYYY-MM-DD HH:MM:SS UTC`.
///
/// Uses `now()` only when `SOURCE_DATE_EPOCH` is absent. Returns an actionable error when the
/// variable is present with non-UTF-8 bytes, a non-integer value, or an epoch outside the
/// four-digit UTC year range (`0..=253_402_300_799`, `1970-01-01` to `9999-12-31 UTC`).
pub(crate) fn resolve_build_time(
    source_date_epoch: Result<String, env::VarError>,
    now: impl FnOnce() -> i64,
) -> Result<String, String> {
    let secs = match source_date_epoch {
        Err(env::VarError::NotPresent) => now().clamp(0, MAX_SOURCE_DATE_EPOCH),
        Err(env::VarError::NotUnicode(_)) => {
            return Err(format!(
                "{SOURCE_DATE_EPOCH} must be valid UTF-8 integer seconds since the Unix epoch"
            ));
        }
        Ok(raw) => {
            let secs = raw.parse::<i64>().map_err(|err| {
                format!(
                    "invalid {SOURCE_DATE_EPOCH} {raw:?}: expected integer seconds since the Unix epoch ({err})"
                )
            })?;
            if !(0..=MAX_SOURCE_DATE_EPOCH).contains(&secs) {
                return Err(format!(
                    "invalid {SOURCE_DATE_EPOCH} {raw:?}: expected seconds in 0..={MAX_SOURCE_DATE_EPOCH} (1970-01-01 to 9999-12-31 UTC)"
                ));
            }
            secs
        }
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
