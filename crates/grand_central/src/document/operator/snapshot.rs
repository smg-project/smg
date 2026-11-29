//! The worker rows an operator reads, in registration key order.
//!
//! A caller can ask for the workers serving particular models and cap the
//! row count. A page also has a byte bound. Each row's registration and
//! engine addresses, and its provider's key, are told without their
//! userinfo; the store keeps the originals.

use std::{borrow::Cow, sync::Arc, time::Instant};

use crate::{
    address::{split, Address, UNPARSABLE},
    store::{membership::blank, Registrant, StoreCheckpoint, WorkerFacts, WorkerRow},
};

/// The byte bound for one page of rows.
pub(crate) const PAGE_BYTES: usize = 2 * 1024 * 1024;

/// The most model ids a snapshot or a watch names.
pub(crate) const MODELS: usize = 128;

/// What a snapshot caller asks of the worker rows.
#[derive(Debug)]
pub(crate) struct WorkerRowsQuery {
    /// The model ids to include. An empty list includes every model.
    pub(crate) models: Vec<String>,
    /// The maximum number of rows to return. `usize::MAX` uses only the
    /// byte bound.
    pub(crate) limit: usize,
}

impl WorkerRowsQuery {
    /// Why a snapshot may not name `models`, and `None` where it may. The
    /// list is read at each row, so it keeps a row's own rules: at most 128
    /// ids, each of at most 256 bytes, none empty, none with a blank or a
    /// control character. Every host of a snapshot refuses by this, under
    /// the key `models`.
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

/// Why a list read at each row may not hold one of `models`, by a row's own
/// rules of a model id, and `None` where it may hold each.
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

/// Whether a row serves any named model. An empty list includes every row.
/// A controller's lone read of a few rows matches by the same rule,
/// searched in a sorted list (the `rows_serving` of its worker objects'
/// holder): the two change together.
pub(crate) fn serves(models: &[String], row: &WorkerRow) -> bool {
    serves_models(models, &row.facts.models)
}

/// The rule of [`serves`] over the models a row serves, `served`: the one
/// fact of a row the rule reads. A status entry of the membership log holds
/// that list in its row's place, and a watch reads it by this rule.
pub(crate) fn serves_models(models: &[String], served: &[String]) -> bool {
    models.is_empty() || served.iter().any(|model| models.contains(model))
}

/// The store rows read for a snapshot.
pub(crate) enum Rows {
    /// A shared cut, ordered by registration key, before model filtering.
    Shared(Arc<StoreCheckpoint>),
    /// The first serving rows in key order and the total that serve, as
    /// a host's lone read of a few rows returns them.
    Told(Vec<WorkerRow>, usize),
}

/// The redacted rows `asked` serves out of `read`, paged by `map`'s measure
/// of each row in its host's answer. A first row passes at any size.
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

/// A single pass over the serving rows, stopping at the first bound.
/// The store supplies the serving count when it has already selected a
/// prefix. A shared cut needs just one more matching row to say it was cut.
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

/// Only copy a shared row here if an address or timestamp needs changing.
/// A provider's row tells its maker's key too, the provider's own text,
/// which may hold an address with a credential ([`key_without_userinfo`]).
fn redacted(mut row: Cow<'_, WorkerRow>, now: Instant) -> Cow<'_, WorkerRow> {
    if let Some(key) = without_userinfo(&row.facts.key) {
        row.to_mut().facts.key = key;
    }
    if let Some(engine) = without_userinfo(&row.facts.engine) {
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

/// The maker a row tells in place of one whose key is not told as it
/// stands: the provider's name with the key a snapshot tells
/// ([`key_without_userinfo`]). That key is inside a key's rule
/// ([`Registrant::provider`]), never empty and never past the bound, so the
/// last arm is never told.
fn told_maker(provider: &str, key: String) -> Registrant {
    Registrant::provider(provider, key).unwrap_or_default()
}

/// A provider's key as a snapshot tells it, or `None` where it is told as
/// it stands. The key is the provider's own text and need be no address,
/// so no part is cut off a key that is none: that would tell a key the
/// provider never wrote. A key with a scheme is read as a URL and loses
/// its userinfo. Any other key that holds an `@` may hide a credential
/// before it, and reads as [`UNPARSABLE`], which says so. A key with no
/// `@` holds no userinfo and is told whole.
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

/// `address` without its userinfo, or `None` where it carries none: the
/// userinfo goes, and every other byte stays as registered. The crate's one
/// split tells the userinfo from the address ([`split`]): an address it
/// cannot split is told as [`UNPARSABLE`], the marker a log line writes for
/// it. The scheme is told beside the host, and the split reads one by its
/// form alone: any other text before a `://` is the address's own, read
/// for its userinfo with the rest.
///
/// The userinfo is the one credential a URL carries by its form. A secret a
/// registrant wrote into a path or a query is not known as one here.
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
