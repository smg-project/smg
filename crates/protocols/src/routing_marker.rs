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
    let bytes = text.as_bytes();
    let length = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    let state = fnv1a(state, &length.to_le_bytes());
    if bytes.len() <= *budget {
        *budget -= bytes.len();
        return fnv1a(state, bytes);
    }
    let windows = *budget / 64;
    if windows == 0 {
        let head = bytes.get(..*budget).unwrap_or_default();
        *budget = 0;
        return fnv1a(state, head);
    }
    *budget -= windows * 64;
    let (last, steps) = (bytes.len().saturating_sub(64), windows.max(2) - 1);
    (0..windows).fold(state, |state, window| {
        let start = last / steps * window + last % steps * window / steps;
        fnv1a(state, bytes.get(start..start + 64).unwrap_or_default())
    })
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
