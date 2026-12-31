//! A conversation's turn by its text, over the string tree the host lends. The shared cell's tree
//! also keeps where each prompt ended, as a gateway's does in a mesh.

use std::{
    borrow::Cow,
    fmt::Write as _,
    hint::black_box,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Barrier,
    },
};

use kv_index::StringTree;
use smg_grand_central::engine::{
    CacheIndex, CacheIndexes, InProcess, Phase, PlaceRequest, PromptEntry, TextKey, TokenKey,
    WorkerLists,
};

use super::{conversations, place, stretch, Host, Run, CALLER_WARM, MODEL};

const HEAD: usize = 128;
const BEGINS: usize = 4_096;
const GROWS: usize = 256;
const FULL: usize = 8_192;
const TURNS: u64 = ((FULL - BEGINS) / GROWS + 1) as u64;

/// More than a run's decisions, so no end is left out and each push costs alike.
const KEPT: usize = 1 << 17;

static CARRIED: AtomicU64 = AtomicU64::new(0);
static RETURNED: AtomicU64 = AtomicU64::new(0);

struct Turn<'a>(&'a str);

impl PromptEntry for Turn<'_> {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        None
    }

    fn text_key(&self) -> Option<TextKey<'_>> {
        Some(TextKey::of(Cow::Borrowed(self.0), 0))
    }
}

struct Lends(Arc<StringTree>);

impl CacheIndexes for Lends {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        None
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }

    fn string_tree(&self, _: &str, _: Phase) -> Option<Arc<StringTree>> {
        Some(Arc::clone(&self.0))
    }
}

pub(super) fn lends(engine: &InProcess) {
    let lends = Lends(Arc::new(StringTree::new()));
    engine.affinity().set_indexes(Arc::new(lends));
}

pub(super) fn lends_shared(engine: &InProcess) {
    let tree = StringTree::new();
    tree.keep_ends(KEPT);
    engine
        .affinity()
        .set_indexes(Arc::new(Lends(Arc::new(tree))));
}

pub(super) fn fits(run: &Run) {
    assert!(
        run.entry == "place",
        "a conversation's text takes the entry `place`"
    );
    conversations::fits(run);
}

pub(super) fn fits_shared(run: &Run) {
    fits(run);
    let turns = conversations::prepared_for(run.decisions).saturating_mul(run.callers as u64);
    assert!(
        turns <= KEPT as u64,
        "the callers' turns outgrow the ends the shared tree keeps"
    );
}

fn said(caller: u64, turns: u64) -> Vec<String> {
    let conversations = turns.div_ceil(TURNS);
    let mut word = caller << 24;
    let conversation = |_| {
        let mut text = "h".repeat(HEAD);
        while text.len() < FULL {
            word += 1;
            let _ = write!(text, "{word:08x}");
        }
        text
    };
    (0..conversations).map(conversation).collect()
}

fn one(host: &Host, text: &str) -> Option<u32> {
    let turn = Turn(text);
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
    request.prompt.text = Some(text);
    request.prompt.entry = Some(&turn);
    let mut answer = host.engine.place(&request);
    let placement = answer.as_mut().ok()?;
    let worker = placement.id().0 as u32;
    if placement.owes_events() {
        place::said(placement);
    }
    Some(worker)
}

pub(super) fn caller(host: &Host, start: &Barrier, decisions: u64, caller: u64) -> (u64, u64, u64) {
    let said = said(caller, conversations::prepared_for(decisions));
    let (mut carried, mut returned, mut last) = (0u64, 0u64, None);
    let turn = |turn: u64| {
        let (conversation, step) = ((turn / TURNS) as usize, (turn % TURNS) as usize);
        let text = &said[conversation][..BEGINS + step * GROWS];
        let place = one(host, black_box(text));
        if step > 0 && turn >= CALLER_WARM {
            carried += 1;
            returned += u64::from(place == last);
        }
        last = place;
        place
    };
    let timed = stretch(start, decisions, || {}, turn);
    CARRIED.fetch_add(carried, Ordering::Relaxed);
    RETURNED.fetch_add(returned, Ordering::Relaxed);
    timed
}

pub(super) fn words() -> String {
    let [carried, returned] = [&CARRIED, &RETURNED].map(|count| count.load(Ordering::Relaxed));
    let rate = returned as f64 / carried.max(1) as f64;
    format!(" turns={carried} returned={returned} return_rate={rate:.4}")
}
