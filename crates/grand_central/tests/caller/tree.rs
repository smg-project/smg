//! At startup the program lends a store of token trees for single requests, one tree per
//! model on demand. A tokenized request supplies both token IDs and a tree entry.
//! When the spec reads sent prefixes, the engine decides inside the match and records the
//! prompt for the chosen worker in the same descent. Without a sent-prefix reader, the
//! engine asks for no tree and the store stays empty.
//!
//! The program owns removal and size limits. The gateway's `CacheAwarePolicy` removes a
//! departing worker from every tree and runs eviction on a timer.

use kv_index::TenantId;
use smg_grand_central::document::PolicySettings;

use crate::{
    pair::{fleet, PLAIN},
    program::{Asked, Program},
    served, under, under_pairs, url, worker, workers, MODEL,
};

/// Tokens per page must match the block size from the gateway settings.
const PAGE: u32 = 16;

/// Use the gateway defaults for the policy name alone.
fn cache_aware() -> PolicySettings {
    PolicySettings::of_label("cache_aware").expect("a policy of that name")
}

/// Space starting IDs far enough apart that conversations share no pages.
fn begun(from: u32, pages: u32) -> Vec<u32> {
    (from..from + pages * PAGE).collect()
}

fn turn(program: &Program, said: &[u32]) -> String {
    let answer = program.serve(&Asked {
        tokens: Some(said),
        ..PLAIN
    });
    assert_eq!((answer.status, answer.sent.len()), (200, 1));
    answer.sent.into_iter().next().expect("one send")
}

/// Only full matches count. A missing tree and a partial match both yield no holders.
fn holders(program: &Program, said: &[u32]) -> Vec<String> {
    let Some(tree) = program.tree(MODEL) else {
        return Vec::new();
    };
    let found = tree.match_prefix_with_counts(said);
    if found.matched_token_count < said.len() {
        return Vec::new();
    }
    let holders = found.matched_tenants.iter();
    let mut holders: Vec<String> = holders.map(ToString::to_string).collect();
    holders.sort_unstable();
    holders
}

/// With a tree index, no lent tree and no cache-event block, no holder guides the next turn.
/// The gateway's `select_worker_with_tokens` uses a tree match above `cache_threshold`.
#[test]
fn a_conversation_goes_back_to_the_worker_it_was_sent_to() {
    let fleet = workers(8);
    let (program, _loads, _task) = under(cache_aware(), &fleet, served);
    let mut said = begun(0, 1_000);
    let first = turn(&program, &said);
    for at in 1..32 {
        said.extend(begun(at * 1_000_000, 1));
        assert_eq!(turn(&program, &said), first, "turn {at}");
    }
}

#[test]
fn the_tree_holds_a_prompt_for_the_worker_it_was_sent_to() {
    let fleet = workers(2);
    let (program, _loads, _task) = under(cache_aware(), &fleet, served);
    for conversation in 0..4 {
        let said = begun(conversation * 1_000_000, 64);
        assert_eq!(holders(&program, &said), Vec::<String>::new());
        let sent = turn(&program, &said);
        assert_eq!(holders(&program, &said), [sent], "{conversation}");
    }
}

/// The registry accepts a bare address. Purge by the full URL used to record prompts.
/// Size limits alone would leave them for a replacement at that address.
#[test]
fn a_worker_that_left_holds_nothing_in_the_tree() {
    let fleet = workers(2);
    let (program, _loads, _task) = under(cache_aware(), &fleet, served);
    let said = begun(0, 64);
    let first = turn(&program, &said);
    assert_eq!(holders(&program, &said), [first.as_str()]);
    let bare = first.trim_start_matches("http://");
    assert!(program.leave(bare), "the registry finds the worker");
    assert_eq!(holders(&program, &said), Vec::<String>::new());
    let tree = program.tree(MODEL).expect("the model's tree");
    assert_eq!(tree.tenant_token_size(&TenantId::from(first.as_str())), 0);
    let at = (0..2).find(|at| url(*at) == first);
    let again = worker(at.expect("a worker of the fleet"));
    assert!(program.join(again), "a free address joins");
    assert_eq!(holders(&program, &said), Vec::<String>::new());
}

#[test]
fn the_programs_pass_holds_its_tree_to_a_size() {
    let fleet = workers(2);
    let (program, _loads, _task) = under(cache_aware(), &fleet, served);
    for conversation in 0..8 {
        turn(&program, &begun(conversation * 1_000_000, 64));
    }
    let tree = program.tree(MODEL).expect("the model's tree");
    let held = tree.total_token_size();
    assert_eq!(held, 8 * 64 * PAGE as usize);
    program.trim(held / 2);
    let left = tree.total_token_size();
    assert!(left > 0 && left <= held / 2, "{left} of {held}");
}

#[test]
fn a_document_that_reads_no_sent_prefix_asks_for_no_tree() {
    let fleet = workers(2);
    let (program, _loads, _task) = under(PolicySettings::RoundRobin, &fleet, served);
    turn(&program, &begun(0, 64));
    assert!(program.tree(MODEL).is_none());
}

/// The gateway lends a separate tree for each side's phase. The example lends neither.
#[test]
fn a_pairs_request_is_lent_no_tree() {
    let fleet = fleet(2, 2);
    let (program, _loads, _task) = under_pairs(cache_aware(), &fleet, served);
    let said = begun(0, 64);
    let answer = program.serve(&Asked {
        tokens: Some(&said),
        ..PLAIN
    });
    assert_eq!((answer.status, answer.sent.len()), (200, 2));
    assert!(program.tree(MODEL).is_none());
}
