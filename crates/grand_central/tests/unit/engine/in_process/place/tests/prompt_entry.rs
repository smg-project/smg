//! The cases of a prompt's entry in a tree its caller lends, its token tree
//! or its string tree ([`Prompt::entry`]): each places a request by the one
//! call, under a host that lends its tree. They hold what the entry was
//! asked to what the request's decisions read, and what the tree then holds
//! to the worker the call sent to.

use std::{
    borrow::Cow,
    cell::{Cell, RefCell},
};

use kv_index::{TokenTree, Tree as StringTree};

use super::*;
use crate::{
    document::spec::{RulePlaced, WarmupSliceParams},
    engine::{
        decision::{Overlap, OverlapSource},
        decision_engine::{TextKey, TokenKey},
        in_process::single::tests::{default_under_sessions, lending, lending_text, lent, Also},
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
struct Entry<'a> {
    tokens: &'a [u32],
    asked: Cell<u32>,
}

impl<'a> Entry<'a> {
    const fn of(tokens: &'a [u32]) -> Self {
        Self {
            tokens,
            asked: Cell::new(0),
        }
    }
}

impl PromptEntry for Entry<'_> {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        self.asked.set(self.asked.get() + 1);
        Some(TokenKey {
            tokens: Cow::Borrowed(self.tokens),
            marker: 0,
        })
    }
}

/// A caller's entry for a prompt it holds as text: the text under no cache
/// partition, and how many times a decision asked for it. The caller holds
/// no token ids of the prompt.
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
fn stating<'a>(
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
/// [`InOrder`] in its pick's place and without its `healthy` filter: a
/// decision names the list's workers in their order, ready or not. And the
/// host's tree, and what the picker heard of each lease.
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
fn holders(tree: &TokenTree, tokens: &[u32]) -> Vec<WorkerId> {
    let found = tree.match_prefix_with_counts(tokens);
    if found.matched_token_count < tokens.len() {
        return Vec::new();
    }
    let ids = found.matched_tenants.iter();
    let mut ids: Vec<_> = ids.map(|address| WorkerId::from_address(address)).collect();
    ids.sort_unstable_by_key(|id| id.0);
    ids
}

/// A conversation placed by the one call goes back to its worker however
/// long it grows: its caller lends its token tree and states the prompt's
/// entry there, and each turn's decision is made inside the tree's match.
/// The entry is asked once a turn. Each call draws a seed of its own, so
/// no turn is held to its worker by a seed.
///
/// The classic policy answers the same: its tree matches the whole prompt,
/// and the share is over the threshold
/// (`select_worker_with_tokens`, `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_conversation_placed_by_the_one_call_goes_back_to_its_worker() {
    let (engine, _tree) = lent("cache_aware", Also::Nothing);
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

/// A conversation of text placed by the one call goes back to its worker
/// however long it grows: its caller lends its string tree and states the
/// prompt's entry there, and each turn's decision is made inside the tree's
/// match. The entry is asked once a turn. Each call draws a seed of its
/// own, so no turn is held to its worker by a seed.
///
/// The classic policy answers the same in its string tree
/// (`select_worker_with_text` in
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_conversation_of_text_placed_by_the_one_call_goes_back_to_its_worker() {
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
        assert_eq!(entry.asked.get(), 1, "the entry is asked for once");
        placement.id()
    };
    // A thousand windows of text, past what a host hashes of a prompt.
    let mut said = "a system prompt of some length. ".repeat(2_000);
    let first = sent(&said);
    for turn in 1..32 {
        said.push_str(&format!("turn {turn:059}"));
        assert_eq!(sent(&said), first, "turn {turn}");
    }
}

/// A request of text follows the worker its string tree holds the text for
/// by the tree's own share: the chars the tree matched over the text's
/// chars, with nothing rounded to a window. The worker a text was first
/// sent to is loaded from then on and every other stays free, so a request
/// that does not follow it goes to another.
///
/// - A text under one window goes back to its worker, and its placement
///   states the match: forty chars of forty.
/// - A text whose match ends inside its second window follows where the
///   share is just over the threshold: a hundred chars of 333.
/// - It does not where the share is just under: a hundred chars of 334.
/// - A match of one whole window is not followed at 64 chars of 214: a
///   share under the threshold, which a size rounded down to four bytes
///   would put over it.
///
/// The classic policy divides the chars its tree matched by the text's and
/// follows a holder where the share is over `cache_threshold`
/// (`select_worker_with_text` in
/// `model_gateway/src/policies/cache_aware.rs`), every tenant of the match
/// a candidate whatever its blocks (`select_matched_candidate` there).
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
    // The worker a text is first sent to, loaded from then on.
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

/// A request that states no entry is decided as before, by the engine's
/// record of hashed prefixes, though its host lends a tree: the tree is
/// neither read nor written. The record keeps its prompt for the worker it
/// was sent to: a rule that refuses the prompt's worker is asked once a
/// target, and the prompt's next request goes to the worker the rule took.
/// A request that states one beside it is stored in the tree for the
/// worker it was sent to.
#[test]
fn a_request_that_states_no_entry_leaves_the_tree_alone() {
    let (engine, tree) = lent("cache_aware", Also::Nothing);
    let engine = hosted(engine);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..256).collect();
    let mut plain = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let first = engine.place(&plain).expect("a placement").id();
    // The rule now refuses the prompt's worker: a longer prompt goes to the
    // target behind it, and its next request goes there again.
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        worker_id(worker) != first
    };
    let longer: Vec<u32> = (0..512).collect();
    plain.prompt.tokens = Some(&longer);
    plain.admits = Some(&admits);
    let moved = engine.place(&plain).expect("a placement").id();
    assert_eq!(*asked.borrow(), [first, moved]);
    plain.admits = None;
    assert_eq!(engine.place(&plain).expect("a placement").id(), moved);
    assert!(tree.get_tenant_token_counts().is_empty());

    let entry = Entry::of(&tokens);
    let placement = engine.place(&stating(&members, &entry, None));
    let sent = placement.expect("a placement").id();
    assert_eq!(holders(&tree, &tokens), [sent]);
}

/// The tree stores a prompt for the worker the call sends to. A rule that
/// refuses the worker a conversation is on has the next turn placed on
/// another target of the same decision, and the tree names that worker for
/// the turn's prompt and not the refused one. The turn behind it goes back
/// to the worker the request was sent to, in one decision.
///
/// The classic router sends to no worker the rule refuses, and its policy
/// stores the worker it selects among the ones the rule left
/// (`model_gateway/src/routers/common/placement.rs:504-509`, and
/// `select_worker_with_tokens`, `model_gateway/src/policies/cache_aware.rs`).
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

/// A request whose route's rule takes no worker is shed under the rule's
/// name behind one decision, and that decision leaves no holder in the
/// tree: the call could send to none of its targets.
///
/// The classic router asks its policy for nothing over a list its rule
/// emptied (`model_gateway/src/routers/common/placement.rs:504-509`,
/// `:577-579`), so its tree stores nothing either.
#[test]
fn a_call_shed_under_the_rules_name_leaves_no_holder() {
    let (engine, tree) = lent("cache_aware", Also::Nothing);
    let engine = hosted(engine);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..256).collect();
    let entry = Entry::of(&tokens);
    let admits = |_: &dyn Worker| false;
    let request = stating(&members, &entry, Some(&admits));
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "admits",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&request).err(), Some(shed));
    assert_eq!(entry.asked.get(), 1, "one decision");
    assert!(tree.get_tenant_token_counts().is_empty());
}

/// A call that decides again asks the entry once for each of its
/// decisions, and the tree stores the prompt once, for the worker the call
/// sends to. The route's rule takes one worker here, the one a retry
/// tried: the first decision passes it over, the rule refuses that
/// decision's targets, which stores nothing, and the second decision is
/// held to the rule's worker ([`hold_to_rule`]).
#[test]
fn a_call_that_decides_again_asks_the_entry_once_a_decision() {
    let (engine, tree) = lent("cache_aware", Also::Nothing);
    let engine = hosted(engine);
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..256).collect();
    let entry = Entry::of(&tokens);
    let only = worker_id(list[15].as_ref());
    let admits = |worker: &dyn Worker| worker_id(worker) == only;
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

/// A rule that panics inside the tree's lookup passes its panic to the
/// caller, as a rule's panic does where the walk asks it. The rule here
/// panics once and admits every worker behind that: the first call still
/// ends in the panic, with no later target asked, nothing stored in the
/// tree and nothing left unheard. The request placed again goes through.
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
        assert!(calls.get() > 1, "this rule panics once");
        true
    };
    let request = stating(&members, &entry, Some(&admits));
    let placed = catch_unwind(AssertUnwindSafe(|| engine.place(&request).is_ok()));
    assert!(placed.is_err(), "the rule's panic reaches the caller");
    assert_eq!(entry.asked.get(), 1, "one decision");
    assert_eq!(calls.get(), 1, "no target is asked behind the panic");
    assert!(tree.get_tenant_token_counts().is_empty());
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));

    let placement = engine.place(&request).expect("a placement");
    assert_eq!(holders(&tree, &tokens), [placement.id()]);
}

/// A request decided inside a lent tree asks its route's rule of a target
/// once: the answer the lookup was given is the pick's. The first turn asks
/// it of the worker it is placed on, and of no other. The next turn's first
/// target is that worker, which the rule now refuses: the rule is asked of
/// it and of the target behind it, once each, and the tree names the
/// second alone.
///
/// The classic policy asks the rule of each candidate once, ahead of its
/// policy (`model_gateway/src/routers/common/placement.rs:504-509`).
#[test]
fn a_rule_is_asked_of_a_target_once_a_decision() {
    let (engine, tree) = lent("cache_aware", Also::Nothing);
    let engine = hosted(engine);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let asked = RefCell::new(Vec::new());
    let refused = Cell::new(None);
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        asked.borrow_mut().push(id);
        refused.get() != Some(id)
    };
    let first: Vec<u32> = (0..256).collect();
    let entry = Entry::of(&first);
    let request = stating(&members, &entry, Some(&admits));
    let placed = engine.place(&request).expect("a placement").id();
    assert_eq!(*asked.borrow(), [placed]);

    refused.set(Some(placed));
    asked.borrow_mut().clear();
    let next: Vec<u32> = (0..512).collect();
    let entry = Entry::of(&next);
    let request = stating(&members, &entry, Some(&admits));
    let moved = engine.place(&request).expect("a placement").id();
    assert_eq!(entry.asked.get(), 1, "one decision");
    assert_ne!(moved, placed);
    assert_eq!(*asked.borrow(), [placed, moved]);
    assert_eq!(holders(&tree, &next), [moved]);
}

/// A target that cannot be sent to is passed over inside the lookup: the
/// tree stores the prompt for the target behind it, and the call sends
/// there. The document here holds no `healthy` filter and names the list's
/// workers in their order, so the decision's first target is the worker
/// whose breaker is open.
///
/// The classic policy picks among the workers that can be sent to, and
/// stores the one it selects
/// (`select_worker_scanned` and `select_worker_with_tokens`,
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

/// The decision whose lookup the rule panicked in is given up by name
/// before the panic goes on: the stage that heard its lease issued hears
/// it released, and no lease is left behind.
#[test]
fn a_rule_that_panics_inside_the_lookup_leaves_no_lease_behind() {
    let (engine, tree, heard) = lent_in_order();
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..256).collect();
    let entry = Entry::of(&tokens);
    let admits = |_: &dyn Worker| {
        assert!(tokens.is_empty(), "this rule panics");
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

/// A prompt is hashed where a lookup reads its hashes. A call's request of
/// token ids that states its entry in a token tree is made with no block
/// hashed, at its size in blocks: inside a lent tree's match no stage of
/// the preset reads a hash. The host here lends its tree while the request
/// is made and none behind that, so the call's ask is named by the record
/// of sent prefixes: the list is hashed for it there, and the prompt sent
/// again goes back to the worker that ask picked. A list whose lookup is
/// first read while the host lends again is decided inside the tree's
/// match, and no block is hashed for it.
#[test]
fn a_prompt_is_hashed_where_a_lookup_reads_its_hashes() {
    /// A host that lends its token tree until it is told to stop.
    struct Lends(Arc<TokenTree>, atomic::AtomicBool);
    impl CacheIndexes for Lends {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            None
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }

        fn token_tree(&self, _: &str, _: Phase) -> Option<Arc<TokenTree>> {
            (!self.1.load(atomic::Ordering::Relaxed)).then(|| Arc::clone(&self.0))
        }
    }
    let tree = Arc::new(TokenTree::with_config(16, Default::default()));
    let host = Arc::new(Lends(tree, atomic::AtomicBool::new(false)));
    let engine = preset("cache_aware");
    engine
        .affinity
        .set_indexes(Arc::clone(&host) as Arc<dyn CacheIndexes>);
    let engine = hosted(engine);
    let members = PublishedList::new(pool(8));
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
    host.1.store(true, atomic::Ordering::Relaxed);
    let asked = single(engine.loaded(), &request, Some(members.lent()), &mut call);
    let first = asked.expect("a placement").id();
    let hashed = matches!(call.whole.get(), Some(Some(_)));
    assert!(hashed, "the record's lookup hashed them");
    for turn in 0..16 {
        let again = engine.place(&request).expect("a placement");
        assert_eq!(again.id(), first, "turn {turn}");
    }
    assert_eq!(entry.asked.get(), 0, "no decision read a tree");
    host.1.store(false, atomic::Ordering::Relaxed);
    let lent = PublishedList::new(pool(8));
    let request = stating(&lent, &entry, None);
    let mut inside = Call::default();
    let asked = single(engine.loaded(), &request, Some(lent.lent()), &mut inside);
    asked.expect("a placement");
    assert!(entry.asked.get() > 0, "that ask read the tree");
    assert!(inside.whole.get().is_none(), "and hashed no block");
}

/// A text is hashed where a lookup reads its hashes, as token ids are. A
/// call's request of text that states its entry in a string tree is made
/// with no window hashed, at its size in windows and with its lengths:
/// inside a lent tree's match no stage of the preset reads a hash. The host
/// here lends its tree while the request is made and none behind that, so
/// the call's ask is named by the record of sent prefixes: the list is
/// hashed for it there, and the text sent again goes back to the worker
/// that ask picked. A list whose lookup is first read while the host lends
/// again is decided inside the tree's match, and no window is hashed for
/// it. The same text from a caller that states no entry is hashed at its
/// making. Under a cache partition the list hashed at the lookup is the
/// partition's: the one a making with its list holds.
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
    let first = asked.expect("a placement").id();
    let hashed = matches!(call.whole.get(), Some(Some(_)));
    assert!(hashed, "the record's lookup hashed them");
    for turn in 0..16 {
        let again = engine.place(&request).expect("a placement");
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
    // No entry: the record of sent prefixes alone names the request, and
    // its list is made with it.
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
    // A cache partition: the host lends no tree, so the record's lookup
    // hashes the list, under the partition's seeds.
    host.1.store(true, atomic::Ordering::Relaxed);
    let seeds = HashSeeds {
        event: 11,
        partition: 13,
    };
    let apart = PublishedList::new(pool(8));
    let mut request = stating_text(&apart, &entry);
    request.prompt.seeds = seeds;
    let mut call = Call::default();
    let asked = single(engine.loaded(), &request, Some(apart.lent()), &mut call);
    asked.expect("a placement");
    let whole = call.whole.get().and_then(Option::as_ref);
    let whole = whole.expect("the record's lookup hashed them");
    let mut at_lookup = RequestFacts::default();
    whole.write_to(&mut at_lookup);
    let spec = engine.standing_spec();
    let listed = |seeds| PromptHashes::under_document(spec, None, None, Some(&text), seeds);
    let (under, bare) = (listed(seeds), listed(HashSeeds::PLAIN));
    let (mut with_list, mut under_none) = (RequestFacts::default(), RequestFacts::default());
    under.write_to(&mut with_list);
    bare.write_to(&mut under_none);
    assert_eq!(at_lookup.block_hashes, with_list.block_hashes);
    assert_eq!(at_lookup.namespace_seed, seeds.partition);
    // A partition's list is none the plain seeds hash.
    assert_ne!(at_lookup.block_hashes, under_none.block_hashes);
}

/// A prompt made with no block hashed is hashed where a column is filled
/// too. A second warm-up stage that rules by another window leaves the
/// profile no row to be named: its decision reads the affinity column
/// whole, and the fill reads the prompt's hashes. The list is hashed for
/// it there and the record of sent prefixes takes the whole prompt for the
/// worker picked: sent again, the prompt goes back to that worker, which
/// holds every block of it.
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

/// A prompt made with no block hashed is hashed behind a pin's answer too.
/// Under the `manual` preset's sessions rule, with a new key's placement
/// delegated to the profile's stages, a key's second request goes where
/// the key is pinned, and the rule tells the profile's stages of it: the
/// lookup hands the prompt to the record of sent prefixes behind that
/// answer, and the list is hashed for the write. The same prompt under no
/// key then goes to the pin's worker by the record alone, which holds
/// every block of it.
#[test]
fn a_prompt_is_hashed_where_a_pins_answer_is_recorded() {
    let engine = hosted(InProcess::new(default_under_sessions(RulePlaced::Told)));
    let members = PublishedList::new(pool(8));
    let keyed = [(MANUAL_SESSION_HEADER, "talk-7")];
    let (opening, fresh): (Vec<u32>, Vec<u32>) =
        ((0..1_600).collect(), (100_000..101_600).collect());
    let (opening, fresh) = (Entry::of(&opening), Entry::of(&fresh));
    // The key's first request: the profile's stages place it and pin it.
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
    // The same prompt under no key: the record alone names its holder.
    let unkeyed = stating(&members, &fresh, None);
    let again = engine.place(&unkeyed).expect("a placement");
    assert_eq!((again.id(), again.overlap), (pin, WHOLE));
}
