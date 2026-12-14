//! `--entry place_text`: the one call ([`super::place`]) asked with the
//! request's prompt stated as text, with no token id. What a request of
//! text costs over one of token ids is this entry's count less the `place`
//! entry's: under a document a stage of which reads a request's size, the
//! pass that counts the text's characters is in it.
//!
//! Each request states the text's entry in a tree its host lends
//! ([`Prompt::entry`]): the text itself in a string tree, as a host that
//! holds a request's text names it. Under a cell whose host holds no text
//! ([`names_windows`]) it states an entry in the host's token tree too, a
//! page a window. A cell whose host lends neither tree never has it asked.
//!
//! [`Prompt::entry`]: smg_grand_central::engine::Prompt::entry

use std::{
    borrow::Cow,
    sync::atomic::{AtomicBool, Ordering},
};

use smg_grand_central::{
    engine::{PlaceRequest, PromptEntry, TextKey, TokenKey, WorkerLists},
    policies::consistent_hashing::LentRing,
};

use super::{place, Host, Run, MODEL};

/// The word of `--entry` that asks the one call with a prompt of text.
pub(super) const ENTRY: &str = "place_text";

/// The prompt such a request states: 4,096 one-byte characters, the plain
/// request's 1,024 tokens at four bytes a token.
static TEXT: &str = match std::str::from_utf8(&[b't'; 4_096]) {
    Ok(text) => text,
    Err(_) => panic!("the bytes are text"),
};

/// Whether this run's requests state their prompt as text: what the result
/// line's word says.
static STATED: AtomicBool = AtomicBool::new(false);

/// The page of a token tree whose host names a text by windows: two ids a
/// window, as the crate's controller names a served request by the halves
/// of each window's hash.
pub(super) const PAGE: usize = 2;

/// The text's entry in such a tree: its 64 windows of 64 bytes, a page
/// each.
static WINDOWS: [u32; 64 * PAGE] = [0; 64 * PAGE];

/// Whether the cell's host names a text in its token tree
/// ([`names_windows`]).
static WINDOWED: AtomicBool = AtomicBool::new(false);

/// The cell's host holds no text: it names a request stated as text in its
/// token tree, by windows. Said once, behind the cell's engine.
pub(super) fn names_windows() {
    WINDOWED.store(true, Ordering::Relaxed);
}

/// The text's entry in the tree its host lends for it: the text itself in
/// a string tree, and under a host that holds no text its windows in the
/// token tree, a page standing for a window's 16 tokens.
struct Said;

impl PromptEntry for Said {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        if !WINDOWED.load(Ordering::Relaxed) {
            return None;
        }
        let mut key = TokenKey::of(Cow::Borrowed(&WINDOWS), 0);
        key.page_tokens = 16;
        Some(key)
    }

    fn text_key(&self) -> Option<TextKey<'_>> {
        Some(TextKey::of(Cow::Borrowed(TEXT), 0))
    }
}

/// Whether `run` asks the one call with a prompt of text.
pub(super) fn stated(run: &Run) -> bool {
    let stated = run.entry == ENTRY;
    STATED.store(stated, Ordering::Relaxed);
    stated
}

/// One request by the one call with its prompt stated as text, and the
/// dispatch and the end said of a placement that owes them, as the `place`
/// entry says them ([`place::one`]). It lends `ring` as that entry does
/// ([`place::lent`]).
pub(super) fn one(host: &Host, ring: Option<&'static dyn LentRing>) -> Option<u32> {
    let request = {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
        request.prompt.text = Some(TEXT);
        request.prompt.entry = Some(&Said);
        request.ring = ring;
        request
    };
    let mut answer = host.engine.place(&request);
    let placement = answer.as_mut().ok()?;
    if placement.owes_events() {
        place::said(placement);
    }
    Some(0)
}

/// The result line's word for a run that states its prompt as text.
pub(super) fn word() -> Option<&'static str> {
    STATED
        .load(Ordering::Relaxed)
        .then_some(" entry=place_text")
}
