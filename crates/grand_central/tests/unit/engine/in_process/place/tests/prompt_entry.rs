//! The cases of a prompt's entry in a tree its caller lends, token tree or
//! string tree ([`Prompt::entry`]). Each places a request by the one call and
//! holds what the entry was asked to what the decisions read, and what the
//! tree holds to the worker sent to.

use std::{
    borrow::Cow,
    cell::{Cell, RefCell},
};

use kv_index::{
    ChainBlockMap, ChainIndex, ContentHash, StoredBlock, TokenTree, Tree as StringTree,
};

use super::*;
use crate::{
    document::spec::{RulePlaced, WarmupSliceParams},
    engine::{
        decision::{Overlap, OverlapSource},
        decision_engine::{TextKey, TokenKey},
        in_process::single::tests::{
            handed_whole_of, keyed_under_sessions, lending, lending_text, lent, lent_with, Also,
        },
        CacheAwareBranch as B, SelectionClass, SelectionOutcome as O,
    },
};

/// What a pick states of a worker the record of sent prefixes holds a
/// prompt of 100 blocks whole for.
const WHOLE: Overlap = Overlap {
    blocks: 100,
    of: 100,
    source: OverlapSource::Predictor,
    ..Overlap::NONE
};

/// A caller's entry for its prompt: the prompt's token ids under no cache
/// partition, and how many times a decision asked for it.
pub(super) struct Entry<'a> {
    tokens: &'a [u32],
    pub(super) asked: Cell<u32>,
}

impl<'a> Entry<'a> {
    pub(super) const fn of(tokens: &'a [u32]) -> Self {
        Self {
            tokens,
            asked: Cell::new(0),
        }
    }
}

impl PromptEntry for Entry<'_> {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        self.asked.set(self.asked.get() + 1);
        Some(TokenKey::of(Cow::Borrowed(self.tokens), 0))
    }
}

/// A caller's entry for a prompt it holds as text (no token ids): the text
/// under no cache partition, and how many times a decision asked for it.
struct Words<'a> {
    text: &'a str,
    asked: Cell<u32>,
}

impl PromptEntry for Words<'_> {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        None
    }

    fn text_key(&self) -> Option<TextKey<'_>> {
        self.asked.set(self.asked.get() + 1);
        Some(TextKey {
            text: Cow::Borrowed(self.text),
            marker: 0,
        })
    }
}

/// A single request over `members` that states `entry` for its prompt and
/// `admits` as its route's rule.
pub(super) fn stating<'a>(
    members: &'a PublishedList,
    entry: &'a Entry<'a>,
    admits: Option<WorkerRule<'a>>,
) -> PlaceRequest<'a> {
    PlaceRequest {
        prompt: Prompt {
            tokens: Some(entry.tokens),
            entry: Some(entry),
            ..Prompt::NONE
        },
        admits,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    }
}

/// A single request over `members` of the text `entry` holds, which states
/// `entry` for it: its caller holds no token ids of the prompt.
fn stating_text<'a>(members: &'a PublishedList, entry: &'a Words<'a>) -> PlaceRequest<'a> {
    PlaceRequest {
        prompt: Prompt {
            text: Some(entry.text),
            entry: Some(entry),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    }
}

/// The `cache_aware` preset under a host that lends its token tree, with
/// [`InOrder`] in its pick's place and no `healthy` filter: a decision names
/// the list's workers in order, ready or not. Also the host's tree, and what
/// the picker heard of each lease.
fn lent_in_order() -> (&'static InProcess, Arc<TokenTree>, Heard) {
    let heard = Heard::default();
    let kept = Arc::clone(&heard);
    let mut stages = StageRegistry::builtin();
    let added = stages.picker("in-order", move || {
        Box::new(InOrder {
            heard: Arc::clone(&kept),
            budgets: Budgets::default(),
            panics: false,
        })
    });
    added.expect("a free name");
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("cache_aware");
    let profile = profile.expect("the preset's profile");
    profile.pick = "in-order".into();
    profile
        .filter
        .retain(|filter| *filter != FilterSpec::Name("healthy".to_owned()));
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let (engine, tree) = lending(spec.expect("the stages hold the picker"));
    (hosted(engine), tree, heard)
}

/// The workers `tree` holds `tokens` whole for, by their ids. A page is
/// sixteen tokens, and every prompt here is whole pages.
pub(super) fn holders(tree: &TokenTree, tokens: &[u32]) -> Vec<WorkerId> {
    let found = tree.match_prefix_with_counts(tokens);
    if found.matched_token_count < tokens.len() {
        return Vec::new();
    }
    let ids = found.matched_tenants.iter();
    let mut ids: Vec<_> = ids.map(|address| WorkerId::from_address(address)).collect();
    ids.sort_unstable_by_key(|id| id.0);
    ids
}

/// A conversation goes back to its worker however long it grows: each turn is
/// decided inside the lent token tree's match, the entry is asked once a turn,
/// and each call's own seed holds no turn to its worker. The classic policy
/// matches the same (`select_worker_with_tokens`,
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_conversation_placed_by_the_one_call_goes_back_to_its_worker() {
    let (engine, _tree) = lent_with("cache_aware", Also::Nothing, |doc| {
        doc.view.max_block_hashes = 256;
    });
    let engine = hosted(engine);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let sent = |tokens: &[u32]| {
        let entry = Entry::of(tokens);
        let request = stating(&members, &entry, None);
        let placement = engine.place(&request).expect("a placement");
        assert_eq!(entry.asked.get(), 1, "the entry is asked for once");
        placement.id()
    };
    let mut said: Vec<u32> = (0..16_000).collect();
    let first = sent(&said);
    for turn in 1..32 {
        said.extend(turn * 1_000_000..turn * 1_000_000 + 16);
        assert_eq!(sent(&said), first, "turn {turn}");
    }
}

/// A conversation of text goes back to its worker however long it grows: each
/// turn is decided inside the lent string tree's match, the entry is asked
/// once a turn, and each call's own seed holds no turn to its worker. The
/// classic policy matches the same (`select_worker_with_text`,
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_conversation_of_text_placed_by_the_one_call_goes_back_to_its_worker() {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    document.view.max_block_hashes = 256;
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let (engine, _tree) = lending_text(spec);
    let engine = hosted(engine);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let sent = |text: &str| {
        let entry = Words {
            text,
            asked: Cell::new(0),
        };
        let request = PlaceRequest {
            prompt: Prompt {
                text: Some(text),
                entry: Some(&entry),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placement = engine.place(&request).expect("a placement");
        assert_eq!(entry.asked.get(), 1, "the entry is asked for once");
        placement.id()
    };
    // A thousand windows of text, past the 256-block cap pinned above.
    let mut said = "a system prompt of some length. ".repeat(2_000);
    let first = sent(&said);
    for turn in 1..32 {
        said.push_str(&format!("turn {turn:059}"));
        assert_eq!(sent(&said), first, "turn {turn}");
    }
}

/// A request of text follows the worker its string tree holds the text for by
/// the tree's own share: chars matched over the text's chars, nothing rounded
/// to a window. The first worker is loaded from then on, so a request that
/// does not follow it goes to another.
///
/// - Under one window: goes back, and the placement states the match: 40 of
///   40.
/// - A match ending inside the second window follows at 100 of 333, not at 100
///   of 334.
/// - One whole window is not followed at 64 of 214: under the threshold, which
///   a size rounded down to four bytes would put over it.
///
/// The classic policy follows a holder where matched over total chars is over
/// `cache_threshold`, every tenant of the match a candidate whatever its
/// blocks (`select_worker_with_text`, `select_matched_candidate` in
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_text_follows_its_holder_by_the_string_trees_share() {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let (engine, _tree) = lending_text(spec);
    let engine = hosted(engine);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let sent = |text: &str| {
        let entry = Words {
            text,
            asked: Cell::new(0),
        };
        let request = PlaceRequest {
            prompt: Prompt {
                text: Some(text),
                entry: Some(&entry),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placement = engine.place(&request).expect("a placement");
        (placement.id(), placement.overlap)
    };
    let first = |text: &str| {
        let (holder, _) = sent(text);
        let at = list
            .iter()
            .position(|worker| worker_id(&**worker) == holder);
        list[at.expect("a worker of the list")].increment_load();
        holder
    };
    let held = |blocks: u16, of: u16| Overlap {
        blocks,
        of,
        source: OverlapSource::Tree,
        ..Overlap::NONE
    };

    let short = "a".repeat(40);
    let holder = first(&short);
    for turn in 0..16 {
        assert_eq!(sent(&short), (holder, held(40, 40)), "turn {turn}");
    }

    let stored = "b".repeat(100);
    let holder = first(&stored);
    let over = format!("{stored}{}", "o".repeat(233));
    assert_eq!(sent(&over), (holder, held(100, 333)));
    let under = format!("{stored}{}", "u".repeat(234));
    let (other, stated) = sent(&under);
    assert_ne!(other, holder, "a hundred of 334 is under the threshold");
    let miss = Overlap {
        of: stated.of,
        ..Overlap::NONE
    };
    assert_eq!(stated, miss, "a miss of the request's blocks");
    assert_ne!(stated.of, 0);

    let stored = "d".repeat(64);
    let holder = first(&stored);
    let sliver = format!("{stored}{}", "s".repeat(150));
    let (other, _) = sent(&sliver);
    assert_ne!(other, holder, "64 of 214 is under the threshold");
}

/// The entry is asked where a decision of the call reads the lent tree, and
/// nowhere else: never by a place one pick decides, never by a whole
/// decision whose profile reads no record of sent prefixes, and never
/// where the caller lends no tree.
#[test]
fn a_call_whose_decision_reads_no_tree_never_asks_the_entry() {
    let tokens: Vec<u32> = (0..256).collect();
    let asked_of = |name: &str, lends: bool| {
        let engine = hosted(if lends {
            lent(name, Also::Nothing).0
        } else {
            preset(name)
        });
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let entry = Entry::of(&tokens);
        let request = stating(&members, &entry, None);
        engine.place(&request).expect("a placement");
        entry.asked.get()
    };
    assert_eq!(asked_of("round_robin", true), 0);
    assert_eq!(asked_of("least_load", true), 0);
    assert_eq!(asked_of("cache_aware", true), 1);
    assert_eq!(asked_of("cache_aware", false), 0);
}

/// A request that states no entry is named no holder though its host lends a
/// tree: the tree is neither read nor written, and under a tree index a
/// decision named its rows reads no record. The prompt's next request states a
/// miss of its blocks again. A request that states an entry beside it is
/// stored in the tree for the worker it was sent to.
#[test]
fn a_request_that_states_no_entry_leaves_the_tree_alone() {
    let (engine, tree) = lent("cache_aware", Also::Nothing);
    let engine = hosted(engine);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..256).collect();
    let plain = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    for turn in 0..4 {
        let placed = engine.place(&plain).expect("a placement");
        let stated = (placed.overlap.blocks, placed.overlap.source);
        assert_eq!(stated, (0, OverlapSource::None), "turn {turn}");
    }
    assert!(tree.get_tenant_token_counts().is_empty());

    let entry = Entry::of(&tokens);
    let placement = engine.place(&stating(&members, &entry, None));
    let sent = placement.expect("a placement").id();
    assert_eq!(holders(&tree, &tokens), [sent]);
}

/// The tree stores a prompt for the worker the call sends to. When a rule
/// refuses the worker a conversation is on, the next turn is placed on another
/// target of the same decision and the tree names that worker, not the refused
/// one; the turn after goes back to it in one decision. The classic router
/// sends to no worker the rule refuses and its policy stores the one it
/// selects among the rest
/// (`model_gateway/src/routers/common/placement.rs:504-509`,
/// `select_worker_with_tokens` in
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_prompt_is_stored_for_the_worker_its_rule_admits() {
    let (engine, tree) = lent("cache_aware", Also::Nothing);
    let engine = hosted(engine);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let mut said: Vec<u32> = (0..4_096).collect();
    let first = {
        let entry = Entry::of(&said);
        let placement = engine.place(&stating(&members, &entry, None));
        placement.expect("a placement").id()
    };
    assert_eq!(holders(&tree, &said), [first]);

    // The rule refuses the conversation's worker from its second turn on.
    let admits = |worker: &dyn Worker| worker_id(worker) != first;
    let turn = |said: &[u32]| {
        let entry = Entry::of(said);
        let placement = engine.place(&stating(&members, &entry, Some(&admits)));
        assert_eq!(entry.asked.get(), 1, "one decision");
        placement.expect("a placement").id()
    };
    said.extend(1_000_000..1_000_016);
    let second = turn(&said);
    assert_ne!(second, first);
    assert_eq!(
        holders(&tree, &said),
        [second],
        "the refused pick is no holder"
    );
    said.extend(2_000_000..2_000_016);
    assert_eq!(turn(&said), second, "back to the worker it was sent to");
    assert_eq!(holders(&tree, &said), [second]);
}

/// A request whose route's rule takes no worker is shed under the rule's name,
/// and no holder is left in the tree. The rule is asked of the list ahead of a
/// decision, since the profile's stages order by their rows: a rule that takes
/// no worker there sheds with no decision made; one that takes every worker
/// there and none at a pick sheds behind one decision, which leaves no holder.
/// The classic router asks its policy for nothing over a list its rule emptied
/// (`model_gateway/src/routers/common/placement.rs:504-509`, `:577-579`), so
/// its tree stores nothing either.
#[test]
fn a_call_shed_under_the_rules_name_leaves_no_holder() {
    let (engine, tree) = lent("cache_aware", Also::Nothing);
    let engine = hosted(engine);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..256).collect();
    let shed = || Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "admits",
        retry_after_secs: 1,
        side: None,
    };
    let entry = Entry::of(&tokens);
    let admits = |_: &dyn Worker| false;
    let request = stating(&members, &entry, Some(&admits));
    assert_eq!(engine.place(&request).err(), Some(shed()));
    assert_eq!(entry.asked.get(), 0, "no decision");
    assert!(tree.get_tenant_token_counts().is_empty());

    // The list's eight answers ahead of the decision pass, and no later one.
    let calls = Cell::new(0);
    let turns = |_: &dyn Worker| {
        calls.set(calls.get() + 1);
        calls.get() <= 8
    };
    let entry = Entry::of(&tokens);
    let request = stating(&members, &entry, Some(&turns));
    assert_eq!(engine.place(&request).err(), Some(shed()));
    assert_eq!(entry.asked.get(), 1, "one decision");
    assert!(tree.get_tenant_token_counts().is_empty());
}

/// A call that decides again asks the entry once per decision, and the tree
/// stores the prompt once, for the worker the call sends to. The rule takes
/// every worker ahead of the first decision, then one worker alone, the one a
/// retry tried: the first decision passes it over and the rule refuses that
/// decision's targets (nothing stored); the second is held to the rule's
/// worker ([`hold_to_rule`]).
#[test]
fn a_call_that_decides_again_asks_the_entry_once_a_decision() {
    let (engine, tree) = lent("cache_aware", Also::Nothing);
    let engine = hosted(engine);
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..256).collect();
    let entry = Entry::of(&tokens);
    let only = worker_id(list[15].as_ref());
    let calls = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        calls.set(calls.get() + 1);
        calls.get() <= 16 || worker_id(worker) == only
    };
    let tried = [only];
    let retry = PlaceRequest {
        attempt: 1,
        tried: &tried,
        ..stating(&members, &entry, Some(&admits))
    };
    let placement = engine.place(&retry).expect("a placement");
    assert_eq!(placement.id(), only);
    assert_eq!(entry.asked.get(), 2, "one ask a decision");
    assert_eq!(holders(&tree, &tokens), [only]);
}

/// A rule that panics inside the tree's lookup passes its panic to the caller,
/// as a rule's panic does where the walk asks it. The rule takes the list's
/// four workers ahead of the decision, panics once inside the lookup and
/// admits every worker after: the first call ends in the panic with no later
/// target asked, nothing stored and nothing left unheard; placed again, the
/// request goes through.
#[test]
fn a_rule_that_panics_inside_the_lookup_passes_its_panic_to_the_caller() {
    let (engine, tree) = lent("cache_aware", Also::Nothing);
    let engine = hosted(engine);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..256).collect();
    let entry = Entry::of(&tokens);
    let calls = Cell::new(0);
    let admits = |_: &dyn Worker| {
        calls.set(calls.get() + 1);
        assert!(calls.get() != 5, "this rule panics once");
        true
    };
    let request = stating(&members, &entry, Some(&admits));
    let placed = catch_unwind(AssertUnwindSafe(|| engine.place(&request).is_ok()));
    assert!(placed.is_err(), "the rule's panic reaches the caller");
    assert_eq!(entry.asked.get(), 1, "one decision");
    assert_eq!(calls.get(), 5, "no target is asked behind the panic");
    assert!(tree.get_tenant_token_counts().is_empty());
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));

    let placement = engine.place(&request).expect("a placement");
    assert_eq!(holders(&tree, &tokens), [placement.id()]);
}

/// A request decided inside a lent tree asks its route's rule of a target
/// once: the lookup's answer is the pick's. The rule is asked of the list's
/// workers ahead of the decision, in list order, since the profile's stages
/// order by their rows. Turn one asks it of its worker only. Turn two's first
/// target is that worker, which the rule refuses at its pick alone: it is
/// asked of that worker and of the target behind it, once each, and the tree
/// names the second. A rule that refuses a worker from the first leaves it out
/// of the decision: turn three is asked of the list and of one target. The
/// classic policy asks the rule of each candidate once, ahead of its policy
/// (`model_gateway/src/routers/common/placement.rs:504-509`).
#[test]
fn a_rule_is_asked_of_a_target_once_a_decision() {
    let (engine, tree) = lent("cache_aware", Also::Nothing);
    let engine = hosted(engine);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let listed: Vec<WorkerId> = list.iter().map(|one| worker_id(one.as_ref())).collect();
    let behind_the_list = |picks: &[WorkerId]| [&listed[..], picks].concat();
    let asked = RefCell::new(Vec::new());
    // The worker the rule refuses, and how many of a call's answers pass
    // ahead of its refusal.
    let refused = Cell::new((None, 0));
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        asked.borrow_mut().push(id);
        let (refused, passed) = refused.get();
        refused != Some(id) || asked.borrow().len() <= passed
    };
    let first: Vec<u32> = (0..256).collect();
    let entry = Entry::of(&first);
    let request = stating(&members, &entry, Some(&admits));
    let placed = engine.place(&request).expect("a placement").id();
    assert_eq!(*asked.borrow(), behind_the_list(&[placed]));

    refused.set((Some(placed), 8));
    asked.borrow_mut().clear();
    let next: Vec<u32> = (0..512).collect();
    let entry = Entry::of(&next);
    let request = stating(&members, &entry, Some(&admits));
    let moved = engine.place(&request).expect("a placement").id();
    assert_eq!(entry.asked.get(), 1, "one decision");
    assert_ne!(moved, placed);
    assert_eq!(*asked.borrow(), behind_the_list(&[placed, moved]));
    assert_eq!(holders(&tree, &next), [moved]);

    // The prompt's holder is refused from the first: the decision is among the
    // other seven and asks the rule of one target.
    refused.set((Some(moved), 0));
    asked.borrow_mut().clear();
    let entry = Entry::of(&next);
    let request = stating(&members, &entry, Some(&admits));
    let among = engine.place(&request).expect("a placement").id();
    assert_eq!(entry.asked.get(), 1, "one decision");
    assert_ne!(among, moved);
    assert_eq!(*asked.borrow(), behind_the_list(&[among]));
    let mut both = [among, moved];
    both.sort_unstable_by_key(|id| id.0);
    assert_eq!(holders(&tree, &next), both);
}

/// A target that cannot be sent to is passed over inside the lookup: the tree
/// stores the prompt for the target behind it, and the call sends there. The
/// document holds no `healthy` filter, so the first target is the worker whose
/// breaker is open. The classic policy picks among the workers that can be
/// sent to and stores the one it selects (`select_worker_scanned`,
/// `select_worker_with_tokens` in
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_target_that_cannot_be_sent_to_is_passed_over_inside_the_lookup() {
    let (engine, tree, _) = lent_in_order();
    let list = pool(4);
    trip(&list[0]);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..256).collect();
    let entry = Entry::of(&tokens);
    let request = stating(&members, &entry, None);
    let placement = engine.place(&request).expect("a placement");
    assert_eq!(entry.asked.get(), 1, "one decision, made inside the tree");
    assert_eq!(placement.id(), worker_id(list[1].as_ref()));
    assert_eq!(holders(&tree, &tokens), [placement.id()]);
}

/// The decision whose lookup the rule panicked in is given up by name before
/// the panic goes on: the stage that heard its lease issued hears it released,
/// and no lease is left behind. The rule takes the list's four workers ahead
/// of the decision, and panics from then on.
#[test]
fn a_rule_that_panics_inside_the_lookup_leaves_no_lease_behind() {
    let (engine, tree, heard) = lent_in_order();
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..256).collect();
    let entry = Entry::of(&tokens);
    let calls = Cell::new(0);
    let admits = |_: &dyn Worker| {
        calls.set(calls.get() + 1);
        assert!(calls.get() <= 4, "this rule panics");
        true
    };
    let request = stating(&members, &entry, Some(&admits));
    let placed = catch_unwind(AssertUnwindSafe(|| engine.place(&request).is_ok()));
    assert!(placed.is_err(), "the rule's panic reaches the caller");
    assert_eq!(entry.asked.get(), 1, "one decision, made inside the tree");
    let first = worker_id(list[0].as_ref());
    assert_eq!(heard.lock().as_slice(), given_up(first));
    assert!(tree.get_tenant_token_counts().is_empty());
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// `holder`'s cache events store the prompt `tokens` whole in `index`, by
/// the hashes `engine` reads a prompt under.
pub(super) fn stores(engine: &InProcess, index: &ChainIndex, holder: &dyn Worker, tokens: &[u32]) {
    let number = index.intern_worker(holder.url()).expect("a worker number");
    let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
    let mut stated = RequestFacts::default();
    hashes.write_to(&mut stated);
    let blocks: Vec<StoredBlock> = stated
        .block_hashes
        .iter()
        .map(|&hash| StoredBlock {
            seq_hash: hash.into(),
            content_hash: ContentHash(hash),
        })
        .collect();
    let mut map = ChainBlockMap::new();
    index
        .apply_stored(number, &blocks, None, &mut map)
        .expect("the stored blocks");
}

/// A model's first block can send the next call to the block's holder. The
/// host lends its token tree and hands its index of cache events whenever
/// asked. While the index holds no block the engine reads it as none, and a
/// prompt's turns are placed inside the tree's match, on one worker. Another
/// worker's events then store the prompt: the next call over the same list
/// finds the index's word moved and is placed on the index's holder, and no
/// call behind the block reads the tree. The classic policy asks its index at
/// a request of token ids (`event_index_for`) and takes the road of cache
/// events once the index holds a block (`select_worker_scanned`,
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_models_first_block_sends_the_next_call_to_its_holder() {
    /// A host that lends its token tree, and hands its index of cache
    /// events with or without a block.
    struct Lends(Arc<TokenTree>, Arc<ChainIndex>);
    impl CacheIndexes for Lends {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            Some(Arc::clone(&self.1) as Arc<dyn CacheIndex>)
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }

        fn token_tree(&self, _: &str, _: Phase) -> Option<Arc<TokenTree>> {
            Some(Arc::clone(&self.0))
        }
    }
    let tree = Arc::new(TokenTree::with_config(16, Default::default()));
    let index = Arc::new(ChainIndex::new());
    let engine = preset("cache_aware");
    let host = Lends(tree, Arc::clone(&index));
    engine.affinity.set_indexes(Arc::new(host));
    let engine = hosted(engine);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..1_600).collect();
    let entry = Entry::of(&tokens);
    let request = stating(&members, &entry, None);
    let first = engine.place(&request).expect("a placement").id();
    for turn in 1..5 {
        let again = engine.place(&request).expect("a placement");
        assert_eq!(again.id(), first, "turn {turn}: inside the tree");
    }
    assert_eq!(entry.asked.get(), 5, "each turn read the tree");
    let other = list
        .iter()
        .find(|worker| worker_id(worker.as_ref()) != first);
    let holder = Arc::clone(other.expect("a second worker"));
    stores(engine, &index, holder.as_ref(), &tokens);
    for turn in 5..10 {
        let next = engine.place(&request).expect("a placement");
        let to = worker_id(holder.as_ref());
        assert_eq!(next.id(), to, "turn {turn}: the index's holder");
    }
    assert_eq!(
        entry.asked.get(),
        5,
        "no call behind the block read the tree"
    );
}

/// A request of token ids that states its entry in a token tree is hashed
/// where a lookup reads its hashes, and nowhere else: it is made with no block
/// hashed, at its size in blocks, since inside a lent tree's match no stage of
/// the preset reads a hash. A request with no entry is hashed at its making.
/// The host lends its tree while the request is made and none after, and keeps
/// an index of cache events that holds the prompt for one worker: the index's
/// lookup names the call's ask, the list is hashed for it there, and the
/// prompt goes to that worker every turn. A list first read while the host
/// lends again, with no index, is decided inside the tree's match with no
/// block hashed. Nor is one hashed where the host lends no tree and no index:
/// under a tree index nobody is asked for a holder.
#[test]
fn a_prompt_is_hashed_where_a_lookup_reads_its_hashes() {
    /// A host that lends its token tree until it is told to stop, and
    /// hands its index of cache events while it is told to.
    struct Lends(
        Arc<TokenTree>,
        atomic::AtomicBool,
        Arc<ChainIndex>,
        atomic::AtomicBool,
    );
    impl CacheIndexes for Lends {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            let hands = self.3.load(atomic::Ordering::Relaxed);
            hands.then(|| Arc::clone(&self.2) as Arc<dyn CacheIndex>)
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }

        fn token_tree(&self, _: &str, _: Phase) -> Option<Arc<TokenTree>> {
            (!self.1.load(atomic::Ordering::Relaxed)).then(|| Arc::clone(&self.0))
        }
    }
    let tree = Arc::new(TokenTree::with_config(16, Default::default()));
    let index = Arc::new(ChainIndex::new());
    let host = Arc::new(Lends(
        tree,
        atomic::AtomicBool::new(false),
        Arc::clone(&index),
        atomic::AtomicBool::new(true),
    ));
    let engine = preset("cache_aware");
    engine
        .affinity
        .set_indexes(Arc::clone(&host) as Arc<dyn CacheIndexes>);
    let engine = hosted(engine);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..1_600).collect();
    let entry = Entry::of(&tokens);
    let request = stating(&members, &entry, None);
    let mut call = Call::default();
    {
        let made = Made::asked(engine.loaded(), &request, &call);
        let facts = made.make(engine.standing_spec()).facts;
        assert!(facts.block_hashes.is_empty(), "no block is hashed there");
        assert_eq!(facts.blocks(1) * facts.block_size, 1_600, "its size stays");
    }
    let holder = Arc::clone(&list[3]);
    stores(engine, &index, holder.as_ref(), &tokens);
    host.1.store(true, atomic::Ordering::Relaxed);
    let asked = single(engine.loaded(), &request, Some(members.lent()), &mut call);
    let first = asked.expect("a placement").id();
    assert_eq!(first, worker_id(holder.as_ref()), "the index's holder");
    let hashed = matches!(call.whole.get(), Some(Some(_)));
    assert!(hashed, "the index's lookup hashed them");
    for turn in 0..16 {
        let again = engine.place(&request).expect("a placement");
        assert_eq!(again.id(), first, "turn {turn}");
    }
    assert_eq!(entry.asked.get(), 0, "no decision read a tree");
    host.1.store(false, atomic::Ordering::Relaxed);
    host.3.store(false, atomic::Ordering::Relaxed);
    let lent = PublishedList::new(pool(8));
    let request = stating(&lent, &entry, None);
    let mut inside = Call::default();
    let asked = single(engine.loaded(), &request, Some(lent.lent()), &mut inside);
    asked.expect("a placement");
    assert!(entry.asked.get() > 0, "that ask read the tree");
    assert!(inside.whole.get().is_none(), "and hashed no block");
    host.1.store(true, atomic::Ordering::Relaxed);
    let bare = PublishedList::new(pool(8));
    let request = stating(&bare, &entry, None);
    let mut unread = Call::default();
    let asked = single(engine.loaded(), &request, Some(bare.lent()), &mut unread);
    asked.expect("a placement");
    let hashed = matches!(unread.whole.get(), Some(Some(_)));
    assert!(!hashed, "nobody reads the hashes there");
}

/// A profile that reads its holders in a tree alone is hashed for no lookup:
/// its prefix stage reads sent prefixes alone, so the index is not looked up.
/// The host hands an index that holds the prompt for a worker and lends no
/// tree: the request stays made with no block hashed, and its pick states a
/// miss of its hundred blocks. Its rows are read in
/// `a_reader_of_a_tree_alone_is_named_no_warming_row`; under the preset, which
/// reads cache events, the call is hashed for the index's lookup
/// (`a_prompt_is_hashed_where_a_lookup_reads_its_hashes`).
#[test]
fn a_reader_of_a_tree_alone_is_hashed_for_no_lookup() {
    use crate::document::spec::{AffinitySource, ScoreSpec};

    /// A host that hands its index of cache events and lends no tree.
    struct Hands(Arc<ChainIndex>);
    impl CacheIndexes for Hands {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            Some(Arc::clone(&self.0) as Arc<dyn CacheIndex>)
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }
    }
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("cache_aware");
    for stage in &mut profile.expect("the preset's profile").score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            prefix.source = Some(AffinitySource::Predictor);
        }
    }
    let index = Arc::new(ChainIndex::new());
    let engine = engine_of(&document);
    engine
        .affinity
        .set_indexes(Arc::new(Hands(Arc::clone(&index))));
    let engine = hosted(engine);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..1_600).collect();
    let entry = Entry::of(&tokens);
    let request = stating(&members, &entry, None);
    stores(engine, &index, list[3].as_ref(), &tokens);
    let mut call = Call::default();
    {
        let made = Made::asked(engine.loaded(), &request, &call);
        let facts = made.make(engine.standing_spec()).facts;
        assert!(facts.block_hashes.is_empty(), "no block is hashed there");
    }
    let asked = single(engine.loaded(), &request, Some(members.lent()), &mut call);
    let placed = asked.expect("a placement");
    let hashed = matches!(call.whole.get(), Some(Some(_)));
    assert!(!hashed, "no lookup reads the hashes");
    let stated = (placed.overlap.blocks, placed.overlap.of);
    assert_eq!(stated, (0, 100), "the pick states a miss of its blocks");
    assert_eq!(placed.overlap.source, OverlapSource::None, "by no source");
    assert_eq!(entry.asked.get(), 0, "no tree is lent");
}

/// A text is hashed where a lookup reads its hashes, as token ids are. A
/// request of text that states its entry in a string tree is made with no
/// window hashed, at its size in windows and with its lengths, since inside a
/// lent tree's match no stage of the preset reads a hash. The host hands no
/// index and lends its tree while the request is made and none after, so under
/// a tree index nobody names it and no window is hashed. Under a profile
/// handed its column whole, the fill reads the record of sent prefixes: the
/// list is hashed there, and the text sent again goes back to the worker that
/// ask picked. A list first read while the host lends again is decided inside
/// the tree's match, with no window hashed. The same text with no entry is
/// hashed at its making. Under a cache partition the list hashed at the lookup
/// is the partition's.
#[test]
fn a_text_is_hashed_where_a_lookup_reads_its_hashes() {
    /// A host that lends its string tree until it is told to stop.
    struct Lends(Arc<StringTree>, atomic::AtomicBool);
    impl CacheIndexes for Lends {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            None
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }

        fn string_tree(&self, _: &str, _: Phase) -> Option<Arc<StringTree>> {
            (!self.1.load(atomic::Ordering::Relaxed)).then(|| Arc::clone(&self.0))
        }
    }
    let tree = Arc::new(StringTree::new());
    let host = Arc::new(Lends(tree, atomic::AtomicBool::new(false)));
    let engine = preset("cache_aware");
    engine
        .affinity
        .set_indexes(Arc::clone(&host) as Arc<dyn CacheIndexes>);
    let engine = hosted(engine);
    // The preset with a second warm-up stage that rules by another window:
    // its profile is named no row, so its decision is handed its column
    // whole, and the column's fill reads the record of sent prefixes.
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let column = AppliedSpec::validate(&handed_whole_of(document));
    let column = hosted(InProcess::new(column.expect("the document validates")));
    let members = PublishedList::new(pool(8));
    // A hundred windows of sixty-four bytes, one byte a character.
    let text = "a system prompt of some length. ".repeat(200);
    let entry = Words {
        text: &text,
        asked: Cell::new(0),
    };
    let request = stating_text(&members, &entry);
    let mut call = Call::default();
    {
        let made = Made::asked(engine.loaded(), &request, &call);
        let facts = made.make(engine.standing_spec()).facts;
        assert!(facts.block_hashes.is_empty(), "no window is hashed there");
        assert_eq!(facts.hash_kind, HashKind::Text);
        assert_eq!(facts.blocks(1) * facts.block_size, 6_400, "its size stays");
        let lengths = (facts.prompt_bytes, facts.prompt_chars);
        assert_eq!(lengths, (6_400, 6_400), "and so do its lengths");
    }
    host.1.store(true, atomic::Ordering::Relaxed);
    let asked = single(engine.loaded(), &request, Some(members.lent()), &mut call);
    let placed = asked.expect("a placement");
    let hashed = matches!(call.whole.get(), Some(Some(_)));
    assert!(!hashed, "nobody reads the hashes there");
    let stated = (placed.overlap.blocks, placed.overlap.of);
    assert_eq!(stated, (0, 100), "the pick states a miss of its windows");
    assert_eq!(placed.overlap.source, OverlapSource::None, "by no source");
    let again = engine.place(&request).expect("a placement");
    let stated = (again.overlap.blocks, again.overlap.of);
    assert_eq!(stated, (0, 100), "and so does the same text sent again");
    assert_eq!(again.overlap.source, OverlapSource::None, "by no source");
    // Handed its column whole: the fill reads the record, and hashes them.
    let filled = PublishedList::new(pool(8));
    let request = stating_text(&filled, &entry);
    let mut call = Call::default();
    let asked = single(column.loaded(), &request, Some(filled.lent()), &mut call);
    let first = asked.expect("a placement").id();
    let hashed = matches!(call.whole.get(), Some(Some(_)));
    assert!(hashed, "the column's fill hashed them");
    // The repeats read the workers' real admission times: the list's eight are
    // admitted in one step and the repeats follow at once, inside the warm-up
    // window of sixty seconds. No run that stalls between them was tried.
    for turn in 0..16 {
        let again = column.place(&request).expect("a placement");
        assert_eq!(again.id(), first, "turn {turn}");
    }
    assert_eq!(entry.asked.get(), 0, "no decision read a tree");
    host.1.store(false, atomic::Ordering::Relaxed);
    let lent = PublishedList::new(pool(8));
    let request = stating_text(&lent, &entry);
    let mut inside = Call::default();
    let asked = single(engine.loaded(), &request, Some(lent.lent()), &mut inside);
    asked.expect("a placement");
    assert!(entry.asked.get() > 0, "that ask read the tree");
    assert!(inside.whole.get().is_none(), "and hashed no window");
    let plain = PlaceRequest {
        prompt: Prompt {
            text: Some(&text),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(lent.lent()))
    };
    let unnamed = Call::default();
    let made = Made::asked(engine.loaded(), &plain, &unnamed);
    let facts = made.make(engine.standing_spec()).facts;
    assert_eq!(facts.block_hashes.len(), 100, "a hash a window");
    // A cache partition under the profile handed its column whole: the fill
    // hashes the list under the partition's seeds.
    let seeds = HashSeeds {
        event: 11,
        partition: 13,
    };
    let apart = PublishedList::new(pool(8));
    let mut request = stating_text(&apart, &entry);
    request.prompt.seeds = seeds;
    let mut call = Call::default();
    let asked = single(column.loaded(), &request, Some(apart.lent()), &mut call);
    asked.expect("a placement");
    let whole = call.whole.get().and_then(Option::as_ref);
    let whole = whole.expect("the column's fill hashed them");
    let mut at_lookup = RequestFacts::default();
    whole.write_to(&mut at_lookup);
    let spec = column.standing_spec();
    let listed = |seeds| PromptHashes::under_document(spec, None, None, Some(&text), seeds);
    let (under, bare) = (listed(seeds), listed(HashSeeds::PLAIN));
    let (mut with_list, mut under_none) = (RequestFacts::default(), RequestFacts::default());
    under.write_to(&mut with_list);
    bare.write_to(&mut under_none);
    assert_eq!(at_lookup.block_hashes, with_list.block_hashes);
    assert_eq!(at_lookup.namespace_seed, seeds.partition);
    assert_ne!(at_lookup.block_hashes, under_none.block_hashes);
}

/// A prompt made with no block hashed is hashed where a column is filled too.
/// A second warm-up stage that rules by another window leaves the profile no
/// row to be named: its decision reads the affinity column whole, the fill
/// reads the prompt's hashes, and the record of sent prefixes takes the whole
/// prompt for the worker picked. Sent again, the prompt goes back to that
/// worker, which holds every block of it.
#[test]
fn a_prompt_is_hashed_where_a_column_is_filled() {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("cache_aware");
    profile.expect("the preset's profile").score.push(
        ScoreStage::WarmupSlice(WarmupSliceParams {
            weight: 1.0,
            secs: Some(7),
            ..WarmupSliceParams::default()
        })
        .into(),
    );
    let applied = AppliedSpec::validate(&document).expect("the document validates");
    let cap = applied.engine().affinity_rows_cap(MODEL, Phase::Single);
    assert_eq!(cap, 0, "the profile reads the column whole");
    let engine = hosted(InProcess::new(applied));
    let members = PublishedList::new(pool(8));
    let tokens: Vec<u32> = (0..1_600).collect();
    let entry = Entry::of(&tokens);
    let request = stating(&members, &entry, None);
    let mut call = Call::default();
    {
        let made = Made::asked(engine.loaded(), &request, &call);
        let facts = made.make(engine.standing_spec()).facts;
        assert!(facts.block_hashes.is_empty(), "no block is hashed there");
    }
    let asked = single(engine.loaded(), &request, Some(members.lent()), &mut call);
    let first = asked.expect("a placement").id();
    let hashed = matches!(call.whole.get(), Some(Some(_)));
    assert!(hashed, "the column's fill hashed them");
    let again = engine.place(&request).expect("a placement");
    assert_eq!((again.id(), again.overlap), (first, WHOLE));
}

/// A prompt made with no block hashed is hashed behind a pin's answer too,
/// where the answer is recorded: under a hash index whose host lends no
/// placement map. Under the `manual` preset's sessions rule, with a new key's
/// placement delegated to the profile's stages, the key's second request goes
/// where the key is pinned and the lookup hands the prompt to the record of
/// sent prefixes: the list is hashed for the write. The same prompt under no
/// key then goes to the pin's worker by the record alone.
#[test]
fn a_prompt_is_hashed_where_a_pins_answer_is_recorded() {
    let engine = hosted(InProcess::new(keyed_under_sessions(RulePlaced::Told)));
    let members = PublishedList::new(pool(8));
    let keyed = [(MANUAL_SESSION_HEADER, "talk-7")];
    let (opening, fresh): (Vec<u32>, Vec<u32>) =
        ((0..1_600).collect(), (100_000..101_600).collect());
    let (opening, fresh) = (Entry::of(&opening), Entry::of(&fresh));
    let first = PlaceRequest {
        headers: &keyed,
        ..stating(&members, &opening, None)
    };
    let pin = engine.place(&first).expect("a placement").id();
    // A prompt nobody was sent, under the pinned key: the pin answers.
    let second = PlaceRequest {
        headers: &keyed,
        ..stating(&members, &fresh, None)
    };
    let mut call = Call::default();
    {
        let made = Made::asked(engine.loaded(), &second, &call);
        let facts = made.make(engine.standing_spec()).facts;
        assert!(facts.block_hashes.is_empty(), "no block is hashed there");
    }
    let asked = single(engine.loaded(), &second, Some(members.lent()), &mut call);
    assert_eq!(asked.expect("a placement").id(), pin, "the pin's worker");
    let hashed = matches!(call.whole.get(), Some(Some(_)));
    assert!(hashed, "the record's write hashed them");
    let unkeyed = stating(&members, &fresh, None);
    let again = engine.place(&unkeyed).expect("a placement");
    assert_eq!((again.id(), again.overlap), (pin, WHOLE));
}

thread_local! {
    /// What [`NestedIssuePicker`] runs once: at the next issue, dispatch and release it hears.
    static NESTED_AT_ISSUE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    static NESTED_AT_DISPATCH: RefCell<Option<Box<dyn FnOnce()>>> =
        const { RefCell::new(None) };
    static NESTED_AT_RELEASE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

/// The class of a prompt nobody holds, under a host that lends its token tree.
const MISS: SelectionClass = SelectionClass::new(B::ExpectedWaitFallback, O::Miss);
/// The class of a prompt whose deepest holder in that tree is picked.
const HIT: SelectionClass = SelectionClass::new(B::TreeMatch, O::DeepestHolder);

/// The class the pick of `placed` states. A placement that holds its lease holds its decision,
/// and every placement asked here holds one: a stage of its document hears a lease's words.
fn class_of(placed: &mut Placement<'_>) -> Option<SelectionClass> {
    let held = placed.lease_mut().expect("the placement holds its lease");
    held.decision().pick().and_then(|pick| pick.selection())
}

/// Picks the first row its filters kept. At a lease's words it runs what a case left for them:
/// a stage that places a request of its own inside another's.
#[derive(Debug)]
struct NestedIssuePicker;

impl Lifecycle for NestedIssuePicker {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_decision_issued(&self, _: &Lease, _: &Decision) {
        if let Some(run) = NESTED_AT_ISSUE.take() {
            run();
        }
    }

    fn on_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {
        if let Some(run) = NESTED_AT_DISPATCH.take() {
            run();
        }
    }

    fn on_released(&self, _: &Lease, _: ReleaseReason) {
        if let Some(run) = NESTED_AT_RELEASE.take() {
            run();
        }
    }
}

impl Picker for NestedIssuePicker {
    fn name(&self) -> &'static str {
        "nested-at-issue"
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        if let Some(&at) = kept.first() {
            let row = &candidates[at as usize];
            out.push(Target {
                id: row.id,
                position: at,
                dp_rank: row.dp_rank,
                pair: None,
            });
        }
    }
}

/// The built-in stages and [`NestedIssuePicker`].
fn nesting_stages() -> StageRegistry {
    let mut stages = StageRegistry::builtin();
    stages
        .picker("nested-at-issue", || Box::new(NestedIssuePicker))
        .expect("a free name");
    stages
}

/// Two engines for a placement made inside another engine's: the `round_robin` preset with
/// [`NestedIssuePicker`] in its pick's place and no `healthy` filter, none of whose profiles reads
/// affinity, and the `cache_aware` preset under a host that lends its token tree. `nested` places
/// a prompt nobody holds on the second: a pick that states a class ([`MISS`]).
fn plain_and_nested() -> (&'static InProcess, impl Fn() + Copy + 'static) {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("round_robin");
    let profile = profile.expect("the preset's profile");
    profile.pick = "nested-at-issue".into();
    profile
        .filter
        .retain(|filter| *filter != FilterSpec::Name("healthy".to_owned()));
    let spec = AppliedSpec::validate_in(&document, &nesting_stages(), &[]);
    let spec = spec.expect("the stages hold the picker");
    assert!(!spec.engine().needs().affinity, "no profile reads affinity");
    let plain = hosted(InProcess::new(spec));
    let (aware, _) = lent("cache_aware", Also::Nothing);
    let aware = hosted(aware);
    let members: &'static PublishedList = Box::leak(Box::new(PublishedList::new(pool(4))));
    let nested = move || {
        let tokens: Vec<u32> = (20_000..20_064).collect();
        let entry = Entry::of(&tokens);
        let inner = aware.place(&stating(members, &entry, None));
        assert_ne!(inner.expect("a nested placement").overlap, Overlap::NONE);
    };
    (plain, nested)
}

/// The `cache_aware` preset under a host that lends its token tree, with [`NestedIssuePicker`] in
/// its pick's place and a `round_robin` profile for `other-model`; it keeps every `sample`th
/// decision a host names. Also its list, and a prompt of four pages placed once: a request that
/// states it again is a hit ([`HIT`]).
fn aware_with_nesting(sample: u32) -> (&'static InProcess, &'static PublishedList, &'static [u32]) {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    document.explain.sample = sample;
    let rr = PolicySpec::preset("round_robin")
        .expect("round_robin preset")
        .profiles
        .remove("round_robin")
        .expect("round_robin profile");
    document.profiles.insert("rr".to_owned(), rr);
    document
        .profiles
        .get_mut("cache_aware")
        .expect("cache_aware profile")
        .pick = "nested-at-issue".into();
    let mut rr_binding = document.bindings[0].clone();
    rr_binding.matcher.model = "other-model".to_owned();
    rr_binding.profile = Some("rr".into());
    document.bindings.insert(0, rr_binding);
    let spec = AppliedSpec::validate_in(&document, &nesting_stages(), &[]).expect("spec validates");
    let (engine, _tree) = lending(spec);
    let engine = hosted(engine);
    let members: &'static PublishedList = Box::leak(Box::new(PublishedList::new(pool(4))));
    let seeded: &'static [u32] = Box::leak((0..64).collect::<Vec<u32>>().into_boxed_slice());
    let seeded_entry = Entry::of(seeded);
    let mut seed = engine
        .place(&stating(members, &seeded_entry, None))
        .expect("seed placement");
    assert_eq!(class_of(&mut seed), Some(MISS));
    (engine, members, seeded)
}

/// The refusal `InProcess::place` returns when `admits` rejects every candidate.
fn shed_under_admits() -> Unplaced {
    Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "admits",
        retry_after_secs: 1,
        side: None,
    }
}

/// Nested placements inside `on_decision_issued` leave the outer pick its class, and a placement
/// that states no overlap states no class.
#[test]
fn nested_placement_at_issue_preserves_outer_selection_class() {
    let (engine, members, seeded) = aware_with_nesting(0);
    let round_robin = || PlaceRequest::of("other-model", WorkerLists::Single(members.lent()));
    let fresh: &'static [u32] =
        Box::leak((10_000..10_064).collect::<Vec<u32>>().into_boxed_slice());
    let seeded_entry = Entry::of(seeded);

    // Case 1: a nested round-robin placement in `on_decision_issued` states nothing.
    let inner_rr: &'static Cell<Option<SelectionClass>> = Box::leak(Box::new(Cell::new(Some(HIT))));
    NESTED_AT_ISSUE.set(Some(Box::new(move || {
        let mut inner = engine.place(&round_robin()).expect("inner rr placement");
        inner_rr.set(class_of(&mut inner));
    })));
    let mut outer = engine
        .place(&stating(members, &seeded_entry, None))
        .expect("outer hit with nested rr");
    assert_eq!(inner_rr.get(), None, "inner rr states no selection class");
    assert_eq!(
        class_of(&mut outer),
        Some(HIT),
        "outer cache-aware class must survive nested round-robin at issue"
    );

    // Case 2: a nested seeded hit read behind a nested fresh miss keeps its hit, and both leave
    // the outer TreeMatch intact.
    let inner_ca: &'static Cell<Option<SelectionClass>> = Box::leak(Box::new(Cell::new(None)));
    let second_ca: &'static Cell<Option<SelectionClass>> = Box::leak(Box::new(Cell::new(None)));
    NESTED_AT_ISSUE.set(Some(Box::new(move || {
        let (read, left) = (Entry::of(seeded), Entry::of(fresh));
        let mut inner = engine
            .place(&stating(members, &read, None))
            .expect("inner ca hit");
        let mut second = engine
            .place(&stating(members, &left, None))
            .expect("inner ca miss");
        assert_ne!(second.overlap, Overlap::NONE);
        inner_ca.set(class_of(&mut inner));
        second_ca.set(class_of(&mut second));
    })));
    let mut outer = engine
        .place(&stating(members, &seeded_entry, None))
        .expect("outer hit with nested ca");
    assert_eq!(
        inner_ca.get(),
        Some(HIT),
        "first nested placement keeps its hit behind a nested miss"
    );
    assert_eq!(
        second_ca.get(),
        Some(MISS),
        "second nested placement states a miss"
    );
    assert_eq!(
        class_of(&mut outer),
        Some(HIT),
        "outer cache-aware class must survive nested cache-aware placements at issue"
    );

    // Case 3: admit the four pre-decision checks so one decision states a class, then reject all.
    // No placement is made of it, and the next one, which states nothing, states no class.
    let calls = Cell::new(0);
    let turns = |_: &dyn Worker| {
        calls.set(calls.get() + 1);
        calls.get() <= 4
    };
    let asked_before = seeded_entry.asked.get();
    assert_eq!(
        engine
            .place(&stating(members, &seeded_entry, Some(&turns)))
            .err(),
        Some(shed_under_admits())
    );
    assert_eq!(
        seeded_entry.asked.get(),
        asked_before + 1,
        "must run one decision before shedding"
    );
    let mut after = engine.place(&round_robin()).expect("rr placement");
    assert_eq!(
        class_of(&mut after),
        None,
        "the class of an unplaced request reaches no placement that states nothing"
    );

    // Case 4: a round-robin placement a stage makes at the dispatch, behind the placing call,
    // states no class, and the outer pick states its own behind it.
    let mut sent = engine
        .place(&stating(members, &seeded_entry, None))
        .expect("outer hit, sent");
    let at_dispatch: &'static Cell<Option<Option<SelectionClass>>> =
        Box::leak(Box::new(Cell::new(None)));
    NESTED_AT_DISPATCH.set(Some(Box::new(move || {
        let mut inner = engine.place(&round_robin()).expect("rr at the dispatch");
        at_dispatch.set(Some(class_of(&mut inner)));
    })));
    sent.sent(Side::Single);
    assert_eq!(
        at_dispatch.get(),
        Some(None),
        "the placement at the dispatch is made, and states no class"
    );
    assert_eq!(
        class_of(&mut sent),
        Some(HIT),
        "a round-robin placement at the dispatch leaves the outer class"
    );
}

/// A placement under an engine none of whose profiles reads affinity states no overlap and no
/// class, whatever a stage's cache-aware placement on another engine stated at its issue.
#[test]
fn a_placement_that_states_nothing_reads_no_class_left_at_its_issue() {
    let (plain, nested) = plain_and_nested();
    let members = PublishedList::new(pool(4));
    let made: &'static Cell<bool> = Box::leak(Box::new(Cell::new(false)));
    NESTED_AT_ISSUE.set(Some(Box::new(move || {
        nested();
        made.set(true);
    })));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let mut placed = plain.place(&request).expect("a placement");
    assert!(made.get(), "the stage placed its request at the issue");
    assert_eq!(placed.overlap, Overlap::NONE);
    assert_eq!(class_of(&mut placed), None);
}

/// A retry whose pick states no overlap states no class, whatever a stage's cache-aware placement
/// stated at the release of the decision the call gave up. The first worker's breaker is open, so
/// the first decision's one target cannot be sent to.
#[test]
fn a_retry_that_states_nothing_reads_no_class_left_at_a_release() {
    let (plain, nested) = plain_and_nested();
    let list = pool(4);
    trip(&list[0]);
    let members = PublishedList::new(Arc::clone(&list));
    let made: &'static Cell<bool> = Box::leak(Box::new(Cell::new(false)));
    NESTED_AT_RELEASE.set(Some(Box::new(move || {
        nested();
        made.set(true);
    })));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let mut placed = plain.place(&request).expect("the retry's placement");
    assert!(made.get(), "the stage placed its request at the release");
    assert_eq!(placed.id(), worker_id(list[1].as_ref()));
    assert_eq!(placed.overlap, Overlap::NONE);
    assert_eq!(class_of(&mut placed), None);
}

/// The header a host names for the id of a decision it keeps.
const ID_HEADER: &str = "x-host-id";

/// A host's headers that run `at_read` once, where the engine reads [`ID_HEADER`]: at the
/// sampling, behind the pick, of a request that states no id.
struct NestingHeaders<'a>(Cell<Option<&'a dyn Fn()>>);

impl HeaderRead for NestingHeaders<'_> {
    fn header(&self, name: &str) -> Option<&[u8]> {
        if name != ID_HEADER {
            return None;
        }
        if let Some(at_read) = self.0.take() {
            at_read();
        }
        Some(b"outer")
    }
}

/// A pick keeps its class whatever its host places inside the call behind it. Here the host's
/// header reader, asked for the request's id at the sampling, places a cache-aware request that
/// is refused behind its own pick: that pick's class reaches no placement.
#[test]
fn a_request_refused_in_the_header_reader_leaves_the_outer_pick_its_class() {
    let (engine, members, seeded) = aware_with_nesting(1);
    let fresh: Vec<u32> = (30_000..30_064).collect();
    let refused = Cell::new(false);
    let nested = || {
        // The rule takes each worker ahead of the decision and none behind it.
        let (calls, miss) = (Cell::new(0), Entry::of(&fresh));
        let turns = |_: &dyn Worker| {
            calls.set(calls.get() + 1);
            calls.get() <= 4
        };
        let inner = engine.place(&stating(members, &miss, Some(&turns)));
        refused.set(inner.err() == Some(shed_under_admits()) && miss.asked.get() == 1);
    };
    let headers = NestingHeaders(Cell::new(Some(&nested)));
    let entry = Entry::of(seeded);
    let request = PlaceRequest {
        headers: &headers,
        explain_id_header: Some(ID_HEADER),
        ..stating(members, &entry, None)
    };
    let mut outer = engine.place(&request).expect("the outer placement");
    assert!(
        refused.get(),
        "the nested request was decided once and refused"
    );
    assert_eq!(class_of(&mut outer), Some(HIT));
}

/// A pick keeps its class behind the placing call too: a stage that places a cache-aware request
/// of its own at the dispatch leaves the outer pick as it was decided.
#[test]
fn a_cache_aware_request_placed_at_the_dispatch_leaves_the_outer_pick_its_class() {
    let (engine, members, seeded) = aware_with_nesting(0);
    let entry = Entry::of(seeded);
    let mut outer = engine
        .place(&stating(members, &entry, None))
        .expect("the outer placement");
    let stated: &'static Cell<bool> = Box::leak(Box::new(Cell::new(false)));
    NESTED_AT_DISPATCH.set(Some(Box::new(move || {
        let fresh: Vec<u32> = (40_000..40_064).collect();
        let miss = Entry::of(&fresh);
        let inner = engine.place(&stating(members, &miss, None));
        stated.set(inner.expect("a placement at the dispatch").overlap != Overlap::NONE);
    })));
    outer.sent(Side::Single);
    assert!(
        stated.get(),
        "the stage's request is placed, and its pick states an overlap"
    );
    assert_eq!(class_of(&mut outer), Some(HIT));
}
