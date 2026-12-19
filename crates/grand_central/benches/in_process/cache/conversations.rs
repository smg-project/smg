//! Conversation cells share a prompt head across callers. Set `--decisions` explicitly.
//! Each caller prepares prompts before timing at about half a kilobyte per decision, so setup
//! grows with the run. Count instructions by function in both profiles (the engine entry, guard
//! calls and their callees), or state one `--prepared` in both runs: their setups then cancel.
//!
//! The runner supplies block hashes and token IDs. `place` takes IDs and a prompt entry,
//! and `place_ruled` adds the route rule. The host can lend its sent-prompt tree like the
//! gateway (`lends`). `recorded` lends neither tree nor placement map. Its hash index lets
//! the engine read its sent-prefix record for holders and update it after picking. With a
//! tree index such a turn would do neither. See `indexed` for the cache-event cells.

use std::{
    borrow::Cow,
    hint::black_box,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Barrier,
    },
};

use kv_index::TokenTree;
use smg_grand_central::engine::{
    CacheIndex, CacheIndexes, DecisionEngine, HashSeeds, InProcess, Phase, PromptEntry,
    PromptHashes, TokenKey,
};

use super::{indexed, mix, place, ruled, stretch, Host, Run, CALLER_WARM, MODEL};

/// Token counts for the shared head, first prompt, increment per turn and final prompt.
const HEAD: usize = 32;
const BEGINS: usize = 1_024;
const GROWS: usize = 64;
pub(super) const FULL: usize = 2_048;

const TURNS: u64 = ((FULL - BEGINS) / GROWS + 1) as u64;

static CARRIED: AtomicU64 = AtomicU64::new(0);
static RETURNED: AtomicU64 = AtomicU64::new(0);

/// `--prepared`: the decisions prompts are prepared for; zero prepares for the run's own.
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// The conversations the callers prepared, and those `held` put in the index.
static SAID: AtomicU64 = AtomicU64::new(0);
static INDEXED: AtomicU64 = AtomicU64::new(0);

pub(super) fn prepare(decisions: u64) {
    PREPARED.store(decisions, Ordering::Relaxed);
}

pub(super) fn prepares() -> bool {
    PREPARED.load(Ordering::Relaxed) != 0
}

/// The turns a caller's prompts cover: its untimed ones, then the run's or the prepared.
fn prepared_for(decisions: u64) -> u64 {
    CALLER_WARM.saturating_add(decisions.max(PREPARED.load(Ordering::Relaxed)))
}

/// The switch as stated, then what was built: under one `--prepared`, runs of two lengths
/// report the same conversations.
pub(super) fn word() -> String {
    let prepared = match PREPARED.load(Ordering::Relaxed) {
        0 => String::new(),
        decisions => format!(" prepared={decisions}"),
    };
    let said = SAID.load(Ordering::Relaxed);
    match INDEXED.load(Ordering::Relaxed) {
        0 => format!("{prepared} conversations={said}"),
        indexed => format!("{prepared} conversations={said} indexed={indexed}"),
    }
}

/// Tokens cover the conversation so far. Hashes cover its full prompt.
pub(super) struct Turn<'a> {
    pub(super) tokens: &'a [u32],
    pub(super) hashes: &'a PromptHashes,
}

/// The runner and placement call must use the same token key without a cache partition.
impl PromptEntry for Turn<'_> {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        Some(TokenKey::of(Cow::Borrowed(self.tokens), 0))
    }
}

pub(super) struct Said {
    tokens: Vec<u32>,
    hashes: Vec<PromptHashes>,
}

impl Said {
    /// A caller's prompts for a run of `decisions`, counted for the run's words.
    pub(super) fn prepared(engine: &InProcess, caller: u64, decisions: u64) -> Self {
        let said = Self::by(engine, caller, prepared_for(decisions));
        SAID.fetch_add(said.hashes.len() as u64, Ordering::Relaxed);
        said
    }

    /// After the common head, disjoint ID ranges prevent conversations from sharing blocks.
    /// Check the range with `fits` before starting callers.
    fn by(engine: &InProcess, caller: u64, turns: u64) -> Self {
        let conversations = turns.div_ceil(TURNS);
        let first = HEAD as u64 + caller * ids_of(turns);
        let mut last = first as u32 - 1;
        let (mut tokens, mut hashes) = (Vec::new(), Vec::new());
        for _ in 0..conversations {
            let begins = tokens.len();
            tokens.extend(0..HEAD as u32);
            tokens.extend((HEAD..FULL).map(|_| {
                last += 1;
                last
            }));
            let full = Some(&tokens[begins..]);
            hashes.push(engine.prompt_hashes(MODEL, full, None, HashSeeds::PLAIN));
        }
        Self { tokens, hashes }
    }

    /// The flag excludes the first turn of each conversation from the return rate.
    pub(super) fn turn(&self, at: u64) -> (Turn<'_>, bool) {
        let (conversation, step) = ((at / TURNS) as usize, (at % TURNS) as usize);
        let prompt = Turn {
            tokens: &self.tokens[conversation * FULL..][..BEGINS + step * GROWS],
            hashes: &self.hashes[conversation],
        };
        (prompt, step > 0)
    }
}

fn ids_of(turns: u64) -> u64 {
    turns.div_ceil(TURNS).saturating_mul((FULL - HEAD) as u64)
}

/// Check all callers together. A caller that stops alone strands the others and the runner
/// at the start barrier. Every count saturates: the bench's profile leaves overflow checks
/// off, and a count that wrapped would pass.
pub(super) fn fits(run: &Run) {
    assert!(
        matches!(run.entry.as_str(), "decide_at" | "place" | ruled::ENTRY),
        "the cell's callers ask the engine's entry or the one call"
    );
    let prepared = PREPARED.load(Ordering::Relaxed);
    assert!(
        prepared == 0 || prepared >= run.decisions,
        "--prepared: the run's decisions at the least"
    );
    let ids = (run.callers as u64).saturating_mul(ids_of(prepared_for(run.decisions)));
    assert!(
        ids.saturating_add(HEAD as u64) <= u64::from(u32::MAX),
        "the callers' prompts outgrow the token ids: fewer --callers, --decisions or --prepared"
    );
}

/// The sent-prompt tree uses one spec block per page and has no cache-event index.
struct Lends(Arc<TokenTree>);

impl CacheIndexes for Lends {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        None
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }

    fn token_tree(&self, _: &str, _: Phase) -> Option<Arc<TokenTree>> {
        Some(Arc::clone(&self.0))
    }
}

/// Install once at engine startup.
pub(super) fn lends(engine: &InProcess) {
    let page = engine.spec().block_size().max(1) as usize;
    let tree = TokenTree::with_config(page, Default::default());
    engine
        .affinity()
        .set_indexes(Arc::new(Lends(Arc::new(tree))));
}

/// Before the first request, distribute full conversations round-robin, one worker per
/// conversation, and give all workers the head. For `--holders N` with N positive, store
/// only the head on the first N workers, capped at the list length.
pub(super) fn held(run: &Run, engine: &InProcess) {
    let block = engine.spec().block_size().max(1) as usize;
    assert!(block <= HEAD, "the head the prompts share holds a block");
    let head: Vec<u32> = (0..HEAD as u32).collect();
    if run.holders > 0 {
        for place in 0..run.holders.min(run.workers) {
            indexed::hold(place, &head);
        }
        return;
    }
    let mut place = 0;
    for caller in 0..run.callers as u64 {
        let said = Said::by(engine, caller, prepared_for(run.decisions));
        for full in said.tokens.chunks(FULL) {
            indexed::hold(place, full);
            place += 1;
        }
    }
    INDEXED.store(place as u64, Ordering::Relaxed);
    for place in 0..run.workers {
        indexed::hold(place, &head);
    }
}

pub(super) fn caller(host: &Host, start: &Barrier, decisions: u64, caller: u64) -> (u64, u64, u64) {
    turns::<false>(host, start, decisions, caller)
}

/// Body size requires the placement call (`place::turn_sized`).
pub(super) fn caller_sized(
    host: &Host,
    start: &Barrier,
    decisions: u64,
    caller: u64,
) -> (u64, u64, u64) {
    turns::<true>(host, start, decisions, caller)
}

#[inline(always)]
fn turns<const SIZED: bool>(
    host: &Host,
    start: &Barrier,
    decisions: u64,
    caller: u64,
) -> (u64, u64, u64) {
    let said = Said::prepared(host.engine, caller, decisions);
    let by_call = place::asks();
    let (mut carried, mut returned, mut last) = (0u64, 0u64, None);
    let turn = |turn: u64| {
        let (prompt, carries) = said.turn(turn);
        let seed = mix(caller << 40 | turn);
        let place = match by_call {
            Some(rule) if SIZED => place::turn_sized(host, black_box(&prompt), rule),
            Some(rule) => place::turn(host, black_box(&prompt), rule),
            None => host.place(black_box(seed), Some(&prompt)),
        };
        if carries && turn >= CALLER_WARM {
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

/// `return_rate` is the fraction of timed continuations placed on the previous worker.
pub(super) fn words() -> String {
    let (carried, returned) = (
        CARRIED.load(Ordering::Relaxed),
        RETURNED.load(Ordering::Relaxed),
    );
    let rate = returned as f64 / carried.max(1) as f64;
    format!(
        " turns={carried} returned={returned} return_rate={rate:.4}{}",
        word()
    )
}
