//! Compare `--entry place_text` with `place` for the cost of text without token IDs.
//! This includes counting characters when a stage reads request size. A host that keeps
//! text supplies a string-tree key. A host that keeps no text also supplies token-tree
//! windows. Without either tree the engine never asks for the entry.

use std::{
    borrow::Cow,
    sync::atomic::{AtomicBool, Ordering},
};

use smg_grand_central::{
    engine::{PlaceRequest, PromptEntry, TextKey, TokenKey, WorkerLists},
    policies::consistent_hashing::LentRing,
};

use super::{place, Host, Run, MODEL};

pub(super) const ENTRY: &str = "place_text";

/// Match the plain prompt's 1,024 tokens at four one-byte characters per token.
static TEXT: &str = match std::str::from_utf8(&[b't'; 4_096]) {
    Ok(text) => text,
    Err(_) => panic!("the bytes are text"),
};

static STATED: AtomicBool = AtomicBool::new(false);

/// Match the controller's two IDs per page, one for each half of a window hash.
pub(super) const PAGE: usize = 2;

/// One page represents a 64-byte window, or 16 tokens.
static WINDOWS: [u32; 64 * PAGE] = [0; 64 * PAGE];

static WINDOWED: AtomicBool = AtomicBool::new(false);

/// Call once after engine setup for a host that keeps no text.
pub(super) fn names_windows() {
    WINDOWED.store(true, Ordering::Relaxed);
}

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

pub(super) fn stated(run: &Run) -> bool {
    let stated = run.entry == ENTRY;
    STATED.store(stated, Ordering::Relaxed);
    stated
}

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

pub(super) fn word() -> Option<&'static str> {
    STATED
        .load(Ordering::Relaxed)
        .then_some(" entry=place_text")
}
