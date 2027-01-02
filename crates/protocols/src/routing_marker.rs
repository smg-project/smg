//! Shared FNV-1a sampled digest and hex marker writer for `GenerationRequest::routing_text`.

use std::fmt::Write as _;

use serde_json::{Map, Value};

/// A short marker would leave two requests differing only in a non-text part alike under a policy
/// that weighs how much of a key matched.
pub(crate) const PART_MARKER_WIDTH: usize = 256;

/// A part past this limit is left out of the key, so a conversation's key stays a prefix of its
/// next turn's key.
pub(crate) const PART_MARKERS_A_REQUEST: usize = 32;

pub(crate) const PART_DIGEST_BYTES: usize = 1024;

pub(crate) const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// Per-marker byte budget for URL query normalization, shared across nested blocks.
pub(crate) const MAX_NORMALIZED_URL_BYTES: usize = 16 * 1024;

const AWS_V4: u8 = 1 << 0;
const AWS_V2: u8 = 1 << 1;
const GCS_V4: u8 = 1 << 2;
const GCS_V2: u8 = 1 << 3;
const AZURE_SAS: u8 = 1 << 4;
const CLOUDFRONT: u8 = 1 << 5;

#[cold]
pub(crate) fn push_marker(buffer: &mut String, digest: u64) {
    let sep = usize::from(!buffer.is_empty());
    buffer.reserve(sep + PART_MARKER_WIDTH);
    if sep != 0 {
        buffer.push(' ');
    }
    let start = buffer.len();
    let _ = write!(buffer, "{digest:016x}");
    for _ in 1..PART_MARKER_WIDTH / 16 {
        buffer.extend_from_within(start..start + 16);
    }
}

/// FNV-1a over `bytes`, from `state`: the same in every build and on every host, as a key that
/// later processes and other gateways meet again needs, with no dependency of this crate.
pub(crate) fn fnv1a(state: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(state, |state, &byte| {
        (state ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

pub(crate) fn fold_sampled(state: u64, text: &str, budget: &mut usize) -> u64 {
    fold_sampled_segments(state, text.len(), budget, |visit| visit(text.as_bytes()))
}

pub(crate) fn fold_capped(state: u64, text: &str, budget: &mut usize, cap: usize) -> u64 {
    let allowance = (*budget).min(cap);
    let mut own = allowance;
    let state = fold_sampled(state, text, &mut own);
    *budget -= allowance - own;
    state
}

pub(crate) fn fold_value(state: u64, value: &Value, budget: &mut usize) -> u64 {
    if *budget < 8 {
        return state;
    }
    *budget -= 8;
    match value {
        Value::Null => fnv1a(state, &[0]),
        Value::Bool(flag) => fnv1a(state, &[1 + u8::from(*flag)]),
        Value::Number(number) => {
            let (kind, bytes) = match (number.as_u64(), number.as_i64()) {
                (Some(whole), _) => (3, whole.to_le_bytes()),
                (None, Some(whole)) => (4, whole.to_le_bytes()),
                (None, None) => (5, number.as_f64().map_or(0, f64::to_bits).to_le_bytes()),
            };
            fnv1a(fnv1a(state, &[kind]), &bytes)
        }
        Value::String(text) => fold_sampled(fnv1a(state, &[6]), text, budget),
        Value::Array(items) => {
            let length = u64::try_from(items.len()).unwrap_or(u64::MAX);
            let mut state = fnv1a(fnv1a(state, &[7]), &length.to_le_bytes());
            for item in items {
                if *budget < 8 {
                    break;
                }
                state = fold_value(state, item, budget);
            }
            state
        }
        Value::Object(fields) => fold_members(fnv1a(state, &[8]), fields, budget),
    }
}

/// A client that replays a part with its members in another order must keep its marker: hence the
/// equal shares of the budget and the sort.
pub(crate) fn fold_members(state: u64, fields: &Map<String, Value>, budget: &mut usize) -> u64 {
    let share = budget.checked_div(fields.len()).unwrap_or(0);
    let mut members = [0u64; PART_DIGEST_BYTES / 8];
    let mut read = 0;
    if share >= 8 {
        let mut left = 0;
        for ((name, field), member) in fields.iter().zip(&mut members) {
            let mut own = share;
            *member = fold_value(fold_sampled(FNV_OFFSET, name, &mut own), field, &mut own);
            left += own;
        }
        *budget = left;
        read = fields.len();
    }
    let members = members.get_mut(..read).unwrap_or_default();
    members.sort_unstable();
    let count = u64::try_from(fields.len()).unwrap_or(u64::MAX);
    members
        .iter()
        .fold(fnv1a(state, &count.to_le_bytes()), |state, member| {
            fnv1a(state, &member.to_le_bytes())
        })
}

/// Folds a media or document URL like [`fold_sampled`], omitting known presigned query parameters
/// so re-signing keeps the same marker while non-signature parameters remain.
pub(crate) fn fold_url(state: u64, url: &str, budget: &mut usize) -> u64 {
    let mut url_budget = MAX_NORMALIZED_URL_BYTES;
    fold_url_budgeted(state, url, budget, &mut url_budget)
}

/// Like [`fold_url`], sharing a `urls` byte budget across nested URLs in one marker.
pub(crate) fn fold_url_budgeted(
    state: u64,
    url: &str,
    budget: &mut usize,
    urls: &mut usize,
) -> u64 {
    if url.len() > *urls || !is_http_url(url) {
        return fold_sampled(state, url, budget);
    }
    *urls -= url.len();
    let Some((base, query, fragment)) = split_query(url) else {
        return fold_sampled(state, url, budget);
    };
    let providers = detect_signed_providers(query);
    if providers == 0 {
        return fold_sampled(state, url, budget);
    }
    let mut total_len = 0;
    visit_normalized_url(base, query, fragment, providers, |seg| {
        total_len += seg.len();
    });
    fold_sampled_segments(state, total_len, budget, |visit| {
        visit_normalized_url(base, query, fragment, providers, visit);
    })
}

fn strip_prefix_ignore_ascii_case<'a>(text: &'a str, prefix: &[u8]) -> Option<&'a str> {
    text.as_bytes()
        .get(..prefix.len())?
        .eq_ignore_ascii_case(prefix)
        .then(|| text.get(prefix.len()..))?
}

fn is_http_url(url: &str) -> bool {
    strip_prefix_ignore_ascii_case(url, b"http://").is_some()
        || strip_prefix_ignore_ascii_case(url, b"https://").is_some()
}

fn split_query(url: &str) -> Option<(&str, &str, &str)> {
    let bytes = url.as_bytes();
    let q = bytes.iter().position(|&b| b == b'?' || b == b'#')?;
    if bytes[q] == b'#' {
        return None;
    }
    let base = &url[..q];
    let after_q = &url[q + 1..];
    match after_q.find('#') {
        Some(f) => Some((base, &after_q[..f], &after_q[f..])),
        None => Some((base, after_q, "")),
    }
}

fn eq_any_ignore_ascii_case(name: &str, candidates: &[&str]) -> bool {
    candidates.iter().any(|&c| name.eq_ignore_ascii_case(c))
}

fn is_azure_sas_version(value: &str) -> bool {
    let b = value.as_bytes();
    b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b.iter()
            .enumerate()
            .all(|(i, c)| i == 4 || i == 7 || c.is_ascii_digit())
}

fn is_azure_sas_companion(name: &str) -> bool {
    const PARAMS: &[&str] = &[
        "se", "st", "sp", "sr", "si", "ss", "srt", "spr", "sip", "skoid", "sktid", "skt", "ske",
        "sks", "skv", "sdd", "ses", "saoid", "suoid", "scid",
    ];
    name.len() <= 5
        && matches!(name.as_bytes().first(), Some(b's' | b'S'))
        && eq_any_ignore_ascii_case(name, PARAMS)
}

fn detect_signed_providers(query: &str) -> u8 {
    let mut providers = 0;
    let mut has_signature = false;
    let mut has_aws_key = false;
    let mut has_goog_key = false;
    let mut has_cf_key = false;
    let mut has_sig = false;
    let mut has_azure_sv = false;
    let mut has_azure_companion = false;
    for pair in query.split('&') {
        let Some((name, value)) = pair.split_once('=').filter(|(_, v)| !v.is_empty()) else {
            continue;
        };
        if name.eq_ignore_ascii_case("x-amz-signature") {
            providers |= AWS_V4;
        } else if name.eq_ignore_ascii_case("x-goog-signature") {
            providers |= GCS_V4;
        } else if name.eq_ignore_ascii_case("signature") {
            has_signature = true;
        } else if name.eq_ignore_ascii_case("awsaccesskeyid") {
            has_aws_key = true;
        } else if name.eq_ignore_ascii_case("googleaccessid") {
            has_goog_key = true;
        } else if name.eq_ignore_ascii_case("key-pair-id") {
            has_cf_key = true;
        } else if name.eq_ignore_ascii_case("sig") {
            has_sig = true;
        } else if name.eq_ignore_ascii_case("sv") {
            has_azure_sv |= is_azure_sas_version(value);
        } else if is_azure_sas_companion(name) {
            has_azure_companion = true;
        }
    }
    if has_signature {
        if has_aws_key {
            providers |= AWS_V2;
        }
        if has_goog_key {
            providers |= GCS_V2;
        }
        if has_cf_key {
            providers |= CLOUDFRONT;
        }
    }
    if has_sig && has_azure_sv && has_azure_companion {
        providers |= AZURE_SAS;
    }
    providers
}

fn is_v4_suffix(suffix: &str, extra: &[&str]) -> bool {
    const COMMON: &[&str] = &[
        "algorithm",
        "credential",
        "date",
        "expires",
        "signature",
        "signedheaders",
    ];
    eq_any_ignore_ascii_case(suffix, COMMON) || eq_any_ignore_ascii_case(suffix, extra)
}

fn is_signed_param(providers: u8, name: &str) -> bool {
    (providers & AWS_V4 != 0
        && strip_prefix_ignore_ascii_case(name, b"x-amz-").is_some_and(|s| {
            is_v4_suffix(
                s,
                &[
                    "content-sha256",
                    "region-set",
                    "s3session-token",
                    "security-token",
                ],
            )
        }))
        || (providers & GCS_V4 != 0
            && strip_prefix_ignore_ascii_case(name, b"x-goog-")
                .is_some_and(|s| is_v4_suffix(s, &[])))
        || (providers & AWS_V2 != 0
            && eq_any_ignore_ascii_case(
                name,
                &[
                    "awsaccesskeyid",
                    "signature",
                    "expires",
                    "x-amz-security-token",
                ],
            ))
        || (providers & GCS_V2 != 0
            && eq_any_ignore_ascii_case(name, &["googleaccessid", "signature", "expires"]))
        || (providers & CLOUDFRONT != 0
            && eq_any_ignore_ascii_case(name, &["key-pair-id", "signature", "expires", "policy"]))
        || (providers & AZURE_SAS != 0
            && (name.eq_ignore_ascii_case("sig")
                || name.eq_ignore_ascii_case("sv")
                || is_azure_sas_companion(name)))
}

fn visit_normalized_url(
    base: &str,
    query: &str,
    fragment: &str,
    providers: u8,
    mut visit: impl FnMut(&[u8]),
) {
    visit(base.as_bytes());
    let mut first = true;
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let name = pair.split_once('=').map_or(pair, |(key, _)| key);
        if is_signed_param(providers, name) {
            continue;
        }
        visit(if first { b"?" } else { b"&" });
        first = false;
        visit(pair.as_bytes());
    }
    if !fragment.is_empty() {
        visit(fragment.as_bytes());
    }
}

fn fold_sampled_segments(
    state: u64,
    total_len: usize,
    budget: &mut usize,
    visit_all: impl FnOnce(&mut dyn FnMut(&[u8])),
) -> u64 {
    let length = u64::try_from(total_len).unwrap_or(u64::MAX);
    let mut state = fnv1a(state, &length.to_le_bytes());
    if total_len <= *budget {
        *budget -= total_len;
        visit_all(&mut |seg| {
            state = fnv1a(state, seg);
        });
        return state;
    }
    let windows = *budget / 64;
    if windows == 0 {
        let mut left = *budget;
        *budget = 0;
        visit_all(&mut |seg| {
            let take = seg.len().min(left);
            if take > 0 {
                state = fnv1a(state, &seg[..take]);
                left -= take;
            }
        });
        return state;
    }
    *budget -= windows * 64;
    let (last, steps) = (total_len.saturating_sub(64), windows.max(2) - 1);
    let mut pos = 0;
    let mut window = 0;
    visit_all(&mut |seg| {
        if seg.is_empty() {
            return;
        }
        let seg_end = pos + seg.len();
        while window < windows {
            let start = last / steps * window + last % steps * window / steps;
            let end = start + 64;
            if seg_end <= start {
                break;
            }
            if pos < end {
                let lo = start.max(pos) - pos;
                let hi = end.min(seg_end) - pos;
                state = fnv1a(state, &seg[lo..hi]);
            }
            if seg_end < end {
                break;
            }
            window += 1;
        }
        pos = seg_end;
    });
    state
}

#[cfg(test)]
mod tests {
    use super::{
        fold_sampled, fold_url, fold_url_budgeted, FNV_OFFSET, MAX_NORMALIZED_URL_BYTES,
        PART_DIGEST_BYTES,
    };

    #[test]
    fn fold_url_matches_fold_sampled_on_materialized_url_across_lengths_and_budgets() {
        for pad in [0, 1, 31, 63, 64, 65, 127, 128, 255, 1024, 1500] {
            let path = "p".repeat(pad);
            let normalized =
                format!("https://bucket.s3.amazonaws.com/{path}/img.jpg?a=1&versionId=v9#frag");
            let signed = format!(
                "https://bucket.s3.amazonaws.com/{path}/img.jpg?a=1&X-Amz-Expires=3600&versionId=v9&X-Amz-Signature=deadbeef#frag"
            );
            for initial_budget in [
                0,
                1,
                7,
                8,
                63,
                64,
                65,
                127,
                128,
                129,
                256,
                PART_DIGEST_BYTES,
            ] {
                let mut b_ref = initial_budget;
                let expected = fold_sampled(FNV_OFFSET, &normalized, &mut b_ref);
                let mut b_got = initial_budget;
                let got = fold_url(FNV_OFFSET, &signed, &mut b_got);
                assert_eq!(got, expected, "pad={pad} budget={initial_budget}");
                assert_eq!(b_got, b_ref, "pad={pad} budget={initial_budget}");
            }
        }

        let oversized = format!(
            "https://bucket.s3.amazonaws.com/{}/img.jpg?X-Amz-Signature=deadbeef",
            "p".repeat(MAX_NORMALIZED_URL_BYTES)
        );
        let (mut b_ref, mut b_got) = (PART_DIGEST_BYTES, PART_DIGEST_BYTES);
        assert_eq!(
            fold_url(FNV_OFFSET, &oversized, &mut b_got),
            fold_sampled(FNV_OFFSET, &oversized, &mut b_ref)
        );
        assert_eq!(b_got, b_ref);
    }

    #[test]
    fn fold_url_shares_normalization_budget_and_falls_back_when_exhausted() {
        let pad = "p".repeat(6000);
        let url_a = format!("https://b.s3.amazonaws.com/{pad}/0.jpg?X-Amz-Signature=aaa");
        let url_b = format!("https://b.s3.amazonaws.com/{pad}/1.jpg?X-Amz-Signature=bbb");
        let url_c = format!("https://b.s3.amazonaws.com/{pad}/2.jpg?X-Amz-Signature=ccc");
        let norm_a = format!("https://b.s3.amazonaws.com/{pad}/0.jpg");
        let norm_b = format!("https://b.s3.amazonaws.com/{pad}/1.jpg");

        let mut url_budget = MAX_NORMALIZED_URL_BYTES;
        let (mut b_got, mut b_ref) = (PART_DIGEST_BYTES, PART_DIGEST_BYTES);
        assert_eq!(
            fold_url_budgeted(FNV_OFFSET, &url_a, &mut b_got, &mut url_budget),
            fold_sampled(FNV_OFFSET, &norm_a, &mut b_ref)
        );
        let (mut b_got, mut b_ref) = (PART_DIGEST_BYTES, PART_DIGEST_BYTES);
        assert_eq!(
            fold_url_budgeted(FNV_OFFSET, &url_b, &mut b_got, &mut url_budget),
            fold_sampled(FNV_OFFSET, &norm_b, &mut b_ref)
        );
        let remaining = url_budget;
        assert_eq!(
            remaining,
            MAX_NORMALIZED_URL_BYTES - url_a.len() - url_b.len()
        );

        // Third ~6 KiB URL exceeds the remaining ~4 KiB shared budget and falls back verbatim.
        let (mut b_got, mut b_ref) = (PART_DIGEST_BYTES, PART_DIGEST_BYTES);
        assert_eq!(
            fold_url_budgeted(FNV_OFFSET, &url_c, &mut b_got, &mut url_budget),
            fold_sampled(FNV_OFFSET, &url_c, &mut b_ref)
        );
        assert_eq!(url_budget, remaining);

        // A small URL that fits the remaining budget still normalizes.
        let small = "https://b.s3.amazonaws.com/s.jpg?X-Amz-Signature=ddd";
        let (mut b_got, mut b_ref) = (PART_DIGEST_BYTES, PART_DIGEST_BYTES);
        assert_eq!(
            fold_url_budgeted(FNV_OFFSET, small, &mut b_got, &mut url_budget),
            fold_sampled(FNV_OFFSET, "https://b.s3.amazonaws.com/s.jpg", &mut b_ref)
        );
        assert_eq!(url_budget, remaining - small.len());
    }
}
