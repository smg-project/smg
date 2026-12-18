//! Operator snapshots page workers in registration key order. They redact userinfo from
//! registration and engine addresses and provider keys, leaving the stored values intact.

use std::{borrow::Cow, sync::Arc, time::Instant};

use crate::{
    address::{split, Address, UNPARSABLE},
    store::{membership::blank, Registrant, StoreCheckpoint, WorkerFacts, WorkerRow},
};

pub(crate) const PAGE_BYTES: usize = 2 * 1024 * 1024;

/// The most model ids a snapshot or a watch names.
pub(crate) const MODELS: usize = 128;

#[derive(Debug)]
pub(crate) struct WorkerRowsQuery {
    /// The model ids to include. An empty list includes every model.
    pub(crate) models: Vec<String>,
    /// `usize::MAX` leaves only the byte limit.
    pub(crate) limit: usize,
}

impl WorkerRowsQuery {
    /// Every snapshot host reports this check's errors under `models`. The list is read per
    /// row, so it allows at most [`MODELS`] IDs, each subject to the row's rules ([`unnamed`]).
    #[must_use]
    pub(crate) fn refused(models: &[String]) -> Option<&'static str> {
        if models.len() > MODELS {
            return Some("a snapshot names at most 128 model ids");
        }
        unnamed(models)
    }

    pub(crate) fn serves(&self, row: &WorkerRow) -> bool {
        serves(&self.models, row)
    }
}

/// Match worker row rules. Each ID takes 1–256 bytes and contains no blanks or controls.
pub(crate) fn unnamed(models: &[String]) -> Option<&'static str> {
    if models
        .iter()
        .any(|model| model.len() > WorkerFacts::NAME_BYTES)
    {
        return Some("a model id is at most 256 bytes");
    }
    if models.iter().any(|model| model.is_empty() || blank(model)) {
        return Some("a model id is not empty and holds no blank and no control character");
    }
    None
}

/// Match any requested model, or every row for an empty list. Keep this in sync with the
/// controller's sorted lookup in `rows_serving`.
pub(crate) fn serves(models: &[String], row: &WorkerRow) -> bool {
    serves_models(models, &row.facts.models)
}

/// A watch applies [`serves`] to the model list alone because status entries omit the full row.
pub(crate) fn serves_models(models: &[String], served: &[String]) -> bool {
    models.is_empty() || served.iter().any(|model| models.contains(model))
}

pub(crate) enum Rows {
    /// A shared cut, ordered by registration key, before model filtering.
    Shared(Arc<StoreCheckpoint>),
    /// First matching rows in key order and the total number of matches.
    Told(Vec<WorkerRow>, usize),
}

/// `map` measures each redacted row in bytes as the host returns it. The first row within
/// the row limit passes at any size. The flag indicates truncation.
pub(crate) fn worker_rows_page_with<T>(
    asked: &WorkerRowsQuery,
    read: Rows,
    now: Instant,
    map: impl Fn(Cow<'_, WorkerRow>) -> (T, usize),
) -> (Vec<T>, bool) {
    let told = |row| map(redacted(row, now));
    match read {
        Rows::Shared(cut) => page(
            asked.limit,
            cut.rows
                .iter()
                .filter(|row| asked.serves(row))
                .map(Cow::Borrowed),
            None,
            told,
        ),
        Rows::Told(rows, serving) => page(
            asked.limit,
            rows.into_iter().map(Cow::Owned),
            Some(serving),
            told,
        ),
    }
}

/// Use the total for a preselected prefix. For a shared cut, one extra match proves truncation.
fn page<'a, T>(
    limit: usize,
    mut rows: impl Iterator<Item = Cow<'a, WorkerRow>>,
    serving: Option<usize>,
    told: impl Fn(Cow<'a, WorkerRow>) -> (T, usize),
) -> (Vec<T>, bool) {
    let mut page = Vec::new();
    let mut bytes = 0_usize;
    for row in rows.by_ref().take(limit) {
        let (row, size) = told(row);
        let with = bytes.saturating_add(size);
        if with > PAGE_BYTES && !page.is_empty() {
            return (page, true);
        }
        bytes = with;
        page.push(row);
    }
    let truncated = serving.map_or_else(|| rows.next().is_some(), |count| page.len() < count);
    (page, truncated)
}

/// Copy a shared row only to change an address, provider key or timestamp.
fn redacted(mut row: Cow<'_, WorkerRow>, now: Instant) -> Cow<'_, WorkerRow> {
    let (key, engine) = match rank_suffix(&row.facts) {
        Some(suffix) => match split(&row.facts.engine) {
            Some(Address {
                userinfo: false, ..
            }) => (None, None),
            Some(Address {
                scheme,
                userinfo: true,
                host,
                tail,
            }) => (
                Some(format!("{scheme}{host}{tail}{suffix}")),
                Some(format!("{scheme}{host}{tail}")),
            ),
            None => (Some(UNPARSABLE.to_owned()), Some(UNPARSABLE.to_owned())),
        },
        None => (
            without_userinfo(&row.facts.key),
            without_userinfo(&row.facts.engine),
        ),
    };
    if let Some(key) = key {
        row.to_mut().facts.key = key;
    }
    if let Some(engine) = engine {
        row.to_mut().facts.engine = engine;
    }
    let maker = match &row.maker {
        Registrant::Provider(maker) => {
            key_without_userinfo(maker.key()).map(|key| told_maker(maker.provider(), key))
        }
        Registrant::Control => None,
    };
    if let Some(maker) = maker {
        row.to_mut().maker = maker;
    }
    if row.admitted_at > now {
        row.to_mut().admitted_at = now;
    }
    row
}

/// Trailing `@<rank>` suffix when `facts.key` extends `facts.engine`, matching
/// `WorkerSpec::url_is_ranked` so userinfo before an all-digit host is never split as a rank.
fn rank_suffix(facts: &WorkerFacts) -> Option<&str> {
    if facts.engine.is_empty() {
        return None;
    }
    let suffix = facts.key.strip_prefix(&facts.engine)?;
    let rank = suffix.strip_prefix('@')?;
    (!rank.is_empty() && rank.bytes().all(|digit| digit.is_ascii_digit())).then_some(suffix)
}

/// The redacted key stays nonempty and within [`Registrant::provider`]'s limit,
/// so the fallback is unreachable for a valid maker.
fn told_maker(provider: &str, key: String) -> Registrant {
    Registrant::provider(provider, key).unwrap_or_default()
}

/// Provider keys can be arbitrary text. Trimming a non-URL could invent a key.
/// Leave keys without `@` intact (`None`). Strip userinfo only if [`split`] finds a scheme
/// and an unambiguous authority. Otherwise `@` may hide credentials, so use [`UNPARSABLE`].
fn key_without_userinfo(key: &str) -> Option<String> {
    match split(key) {
        Some(Address {
            userinfo: false, ..
        }) => None,
        Some(Address {
            scheme,
            userinfo: true,
            host,
            tail,
        }) if !scheme.is_empty() => Some(format!("{scheme}{host}{tail}")),
        _ => Some(UNPARSABLE.to_owned()),
    }
}

/// Strip userinfo and preserve all other bytes. Return `None` if absent and [`UNPARSABLE`]
/// if [`split`] cannot separate it, as in logs. An invalid scheme before `://` leaves the
/// authority starting at byte zero. Secrets in paths or queries are not recognized.
pub(crate) fn without_userinfo(address: &str) -> Option<String> {
    let Some(Address {
        scheme,
        userinfo,
        host,
        tail,
    }) = split(address)
    else {
        return Some(UNPARSABLE.to_owned());
    };
    userinfo.then(|| format!("{scheme}{host}{tail}"))
}

#[cfg(test)]
#[path = "../../../tests/unit/document/operator/snapshot/tests.rs"]
mod tests;
