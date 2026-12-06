//! Names kept for the life of the process.

#[cfg(feature = "in-process")]
use std::{collections::HashMap, num::NonZeroU16, sync::PoisonError};
use std::{
    collections::HashSet,
    sync::{Mutex, OnceLock},
};

/// `name` as a string that lives as long as the process. A trace, a shed
/// and a metric's label carry `&'static str` names, and a name read from a
/// document is not one: it is kept here, one allocation a distinct name
/// however often it is asked for. A spec that reloads a plugin under the
/// same name reuses the allocation.
pub(crate) fn intern(name: &str) -> &'static str {
    static NAMES: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    // A case's count of calls: only this function sees every call.
    #[cfg(test)]
    tests::ASKED.with(|asked| asked.set(asked.get() + 1));
    let names = NAMES.get_or_init(|| Mutex::new(HashSet::new()));
    let mut guard = names
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(known) = guard.get(name) {
        return known;
    }
    let leaked: &'static str = Box::leak(name.to_owned().into_boxed_str());
    guard.insert(leaked);
    leaked
}

/// The number of `name` among the names numbered in this process, from
/// one: the same number however often the name is asked for, and under
/// whichever spec. A value that outlives the spec it was made under keeps
/// a name by it in two bytes, and finds the name again under the spec in
/// force later, with no lock: a spec holds the numbers of its own names.
///
/// `None` past 65,535 distinct names: the name is then kept nowhere.
#[cfg(feature = "in-process")]
pub(crate) fn numbered(name: &str) -> Option<NonZeroU16> {
    static NUMBERED: OnceLock<Mutex<Numbered>> = OnceLock::new();
    // A case's word that the numbers are spent: only this function sees
    // every call, and no case can spend them beside the others.
    #[cfg(test)]
    if tests::SPENT.with(std::cell::Cell::get) {
        return None;
    }
    let numbered = NUMBERED.get_or_init(Mutex::default);
    let mut numbered = numbered.lock().unwrap_or_else(PoisonError::into_inner);
    number_among(&mut numbered, name)
}

/// The names numbered so far, each with its number.
#[cfg(feature = "in-process")]
type Numbered = HashMap<Box<str>, NonZeroU16>;

/// [`numbered`], among the names of `numbered`.
#[cfg(feature = "in-process")]
fn number_among(numbered: &mut Numbered, name: &str) -> Option<NonZeroU16> {
    if let Some(known) = numbered.get(name) {
        return Some(*known);
    }
    let next = u16::try_from(numbered.len() + 1).ok()?;
    let next = NonZeroU16::new(next)?;
    numbered.insert(name.into(), next);
    Some(next)
}

#[cfg(test)]
#[path = "../tests/unit/names/tests.rs"]
pub(crate) mod tests;
