//! The cases of a prompt's entry in a tree its caller lends, its token tree
//! or its string tree ([`Prompt::entry`]): each places a request by the one
//! call, under a host that lends its tree or, where the case says so, lends
//! none. They hold what the entry was
//! asked to what the request's decisions read, and what the tree then holds
//! to the worker the call sent to.

use std::{
    borrow::Cow,
    cell::{Cell, RefCell},
};

use kv_index::{
    ChainBlockMap, ChainIndex, ContentHash, StoredBlock, TokenTree, Tree as StringTree,
};
use serde_json::{json, Value};

use super::*;
use crate::{
    document::spec::{BindingAdmission, RulePlaced, WarmupSliceParams},
    engine::{
        decision::{LimitAmount, Overlap, OverlapSource},
        decision_engine::{TextKey, TokenKey},
        in_process::single::tests::{
            handed_whole_of, keyed_under_sessions, lending, lending_text, lent, Also,
        },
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

/// The cache-aware preset with one rate limit, under a host that lends its tree.
fn limiting(limit: Value) -> (&'static InProcess, Arc<TokenTree>) {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let written = json!({ "rate_limits": [limit] });
    let admission = serde_json::from_value(written).expect("a rate limit");
    document.admissions.insert("batch".into(), admission);
    document.bindings[0].admission = Some(BindingAdmission::Named("batch".into()));
    let applied = AppliedSpec::validate(&document).expect("the document validates");
    let (engine, tree) = lending(applied);
    (hosted(engine), tree)
}

/// A request over its budget is refused before the decision asks for its prompt.
#[test]
fn a_request_that_the_count_of_requests_refuses_is_never_named() {
    let (engine, _) = limiting(json!({ "requests_per_minute": 1 }));
    let members = PublishedList::new(pool(2));
    let (first, second) = (Entry::of(&[7; 64]), Entry::of(&[8; 64]));
    let placed = engine.place(&stating(&members, &first, None));
    let placed = placed.expect("the minute's one request");
    assert!(first.asked.get() > 0);
    let amount = Cell::new(None);
    let request = PlaceRequest {
        refusal_amount_kept: Some(&amount),
        ..stating(&members, &second, None)
    };
    let refused = engine.place(&request).map(drop);
    let refused = refused.expect_err("the request budget is spent");
    let Unplaced::Shed {
        emptied_by,
        retry_after_secs,
        ..
    } = refused
    else {
        panic!("a limit sheds it: {refused:?}");
    };
    assert_eq!(emptied_by, ADMISSION_LIMIT);
    assert_eq!(request.refusal_amount(), Some(LimitAmount::Requests));
    assert!(
        (55..=60).contains(&retry_after_secs),
        "{retry_after_secs} seconds"
    );
    assert_eq!(second.asked.get(), 0);
    drop(placed);
}

/// A request declined on its demands spends its whole body in the limit.
#[test]
fn a_decision_declined_ahead_of_its_rows_charges_the_whole_body() {
    let (engine, tree) = limiting(json!({ "tokens_per_minute": 120 }));
    let members = PublishedList::new(pool(2));
    let tokens = [7; 64];
    let entry = Entry::of(&tokens);
    let request = PlaceRequest {
        body_tokens: 40,
        ..stating(&members, &entry, None)
    };
    let mut warm = engine.place(&request).expect("room");
    warm.sent(Side::Single);
    assert_eq!(holders(&tree, &tokens), [warm.id()]);
    let unmet = PlaceRequest {
        demands: Demands {
            vision: true,
            ..Demands::default()
        },
        ..request
    };
    assert!(engine.place(&unmet).is_err(), "no worker takes images");
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let limit = &admitted.expect("an admission is on").limits_of(0)[0];
    assert_eq!(
        limit.read().results,
        [2, 0, 0],
        "one charge for the decline"
    );
    let spent = limit.spent(0).expect("the shared counter");
    assert!((70.0..=80.0).contains(&spent), "{spent} tokens are spent");
    let placed = engine.place(&request).expect("room for a third body");
    assert_eq!(limit.read().results, [3, 0, 0]);
    let spent = limit.spent(0).expect("the shared counter");
    assert!((110.0..=120.0).contains(&spent), "{spent} tokens are spent");
    drop((warm, placed));
}

/// A tenant pays the whole body even when a worker holds the prompt.
/// An output budget charges nothing for that prompt.
#[test]
fn a_limit_charges_the_whole_body_when_a_worker_holds_the_prompt() {
    let plain = json!({ "tokens_per_minute": 120 });
    let output = json!({ "tokens_per_minute": 120, "output_tokens_per_minute": 10 });
    for (limit, told) in [(plain, None), (output, Some(0))] {
        let (engine, tree) = limiting(limit);
        let members = PublishedList::new(pool(2));
        let tokens = [7; 64];
        let entry = Entry::of(&tokens);
        let request = PlaceRequest {
            body_tokens: 40,
            ..stating(&members, &entry, None)
        };
        let mut first = engine.place(&request).expect("room");
        first.sent(Side::Single);
        assert_eq!(holders(&tree, &tokens), [first.id()]);
        let second = engine.place(&request).expect("room for two whole bodies");
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted();
        let limit = &admitted.expect("an admission is on").limits_of(0)[0];
        let spent = limit.spent(0).expect("the shared counter");
        assert!((70.0..=80.0).contains(&spent), "{spent} tokens are spent");
        assert_eq!(limit.read().told, told);
        drop((first, second));
    }
}

/// A request that states no entry is named no holder, though its host
/// lends a tree: the tree is neither read nor written, and under a tree
/// index a decision that is named its rows reads no record. The
/// prompt's next request states a miss of its blocks again. A request that
/// states an entry beside it is stored in the tree for the worker it was
/// sent to.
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
/// name, and no holder is left in the tree. The profile's stages order by
/// their rows, so the rule is asked of the list ahead of a decision: a
/// rule that takes no worker there is shed with no decision made. One that
/// takes every worker there and none at a pick is shed behind one
/// decision, which leaves no holder: the call could send to none of its
/// targets.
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

/// A call that decides again asks the entry once for each of its
/// decisions, and the tree stores the prompt once, for the worker the call
/// sends to. The route's rule takes every worker while the call asks it
/// of the list ahead of its first decision, and from then on one worker
/// alone, the one a retry tried. The first decision passes that worker
/// over, the rule refuses that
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

/// A rule that panics inside the tree's lookup passes its panic to the
/// caller, as a rule's panic does where the walk asks it. The rule here
/// takes the list's four workers ahead of the decision, panics once
/// inside the lookup and admits every worker behind that: the first call
/// still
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
/// once: the answer the lookup was given is the pick's. The profile's
/// stages order by their rows, so the rule is asked of the list's workers
/// ahead of the decision, in the list's order. The first turn then asks it
/// of the worker it is placed on, and of no other. The next turn's first
/// target is that worker, which the rule refuses at its pick alone: the
/// rule is asked of
/// it and of the target behind it, once each, and the tree names the
/// second alone. A rule that refuses a worker from the first leaves it out
/// of the decision: the third turn's rule refuses the prompt's holder so,
/// and is asked of the list and of one target.
///
/// The classic policy asks the rule of each candidate once, ahead of its
/// policy (`model_gateway/src/routers/common/placement.rs:504-509`).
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

    // The worker that holds the prompt whole is refused from the first:
    // the decision is made among the other seven, and the rule is asked
    // of its one target, which the tree then names beside the holder.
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
/// it released, and no lease is left behind. The rule takes the list's
/// four workers ahead of the decision, and panics from then on.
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
/// it is asked. While the index holds no block the engine reads it as
/// none: a prompt's turns are placed inside the tree's match, on one
/// worker. Another worker's events then store the prompt. The next call
/// over the same list finds the index's word moved and is placed on the
/// index's holder, and no call behind the block reads the tree. Among its
/// cache-aware roads the classic policy asks its index at a request of
/// token ids itself (`event_index_for` in
/// `model_gateway/src/policies/cache_aware.rs`): the request takes the
/// road of cache events once the index holds a block
/// (`select_worker_scanned`).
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
    // The model's first block: another worker's events store the prompt.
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

/// A call's request of token ids that states its entry in a token tree is
/// hashed where a lookup reads its hashes, and nowhere else. It is made
/// with no block hashed, at its size in blocks: inside a lent tree's match
/// no stage of the preset reads a hash. A request that states no entry is
/// hashed at its making, as before. The host here lends its tree
/// while the request is made and none behind that, and keeps an index of
/// cache events that holds the prompt for one worker: the call's ask is
/// named by the index's lookup, the list is hashed for it there, and the
/// prompt goes to that worker at every turn. A list whose table is first
/// read while the host lends again, and hands no index, is decided inside
/// the tree's match, and no block is hashed for it. Nor is one hashed
/// where the host lends no tree and hands no index: under a tree index
/// nobody is asked for a holder there.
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
    // The index holds the whole prompt for the fourth worker of the list.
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
    // The host lends its tree again and hands no index: a new list's
    // table takes the tree.
    host.1.store(false, atomic::Ordering::Relaxed);
    host.3.store(false, atomic::Ordering::Relaxed);
    let lent = PublishedList::new(pool(8));
    let request = stating(&lent, &entry, None);
    let mut inside = Call::default();
    let asked = single(engine.loaded(), &request, Some(lent.lent()), &mut inside);
    asked.expect("a placement");
    assert!(entry.asked.get() > 0, "that ask read the tree");
    assert!(inside.whole.get().is_none(), "and hashed no block");
    // No tree and no index: a third list's request is named nobody, and
    // no block is hashed for it.
    host.1.store(true, atomic::Ordering::Relaxed);
    let bare = PublishedList::new(pool(8));
    let request = stating(&bare, &entry, None);
    let mut unread = Call::default();
    let asked = single(engine.loaded(), &request, Some(bare.lent()), &mut unread);
    asked.expect("a placement");
    let hashed = matches!(unread.whole.get(), Some(Some(_)));
    assert!(!hashed, "nobody reads the hashes there");
}

/// A profile that reads its holders in a tree alone is hashed for no
/// lookup. Its prefix stage reads sent prefixes alone, so the index is not
/// looked up for it. Its host hands an index that holds the prompt for a
/// worker of the list and lends no tree: the request, made with no block
/// hashed, stays so, and its pick states a miss of its hundred blocks.
/// The rows such a table names are read in
/// `a_reader_of_a_tree_alone_is_named_no_warming_row`. Under the preset,
/// which reads cache events, such a call is hashed for the index's lookup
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
    // The index holds the whole prompt for the fourth worker of the list.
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
/// call's request of text that states its entry in a string tree is made
/// with no window hashed, at its size in windows and with its lengths:
/// inside a lent tree's match no stage of the preset reads a hash. The host
/// here hands no index of cache events, and lends its tree while the
/// request is made and none behind that. Under a tree index nobody then
/// names such a request of text, and no window is hashed for it. Under a
/// profile that is handed its column whole the column's fill reads the
/// record of sent prefixes here: the list is hashed for it there, and the
/// text sent again goes back to the worker that ask picked. A list whose
/// lookup is first read while the host lends again is decided inside the
/// tree's match, and no window is hashed for it. The same text from a
/// caller that states no entry is hashed at its making. Under a cache
/// partition the list hashed at the lookup is the partition's: the one a
/// making with its list holds.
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
    // Named its rows under a tree index, with no tree lent: nobody is asked
    // for a holder of the text, and no window is hashed.
    let asked = single(engine.loaded(), &request, Some(members.lent()), &mut call);
    let placed = asked.expect("a placement");
    let hashed = matches!(call.whole.get(), Some(Some(_)));
    assert!(!hashed, "nobody reads the hashes there");
    let stated = (placed.overlap.blocks, placed.overlap.of);
    assert_eq!(stated, (0, 100), "the pick states a miss of its windows");
    assert_eq!(placed.overlap.source, OverlapSource::None, "by no source");
    // Sent again, the text is named nobody still.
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
    // The repeats read the workers' real admission times, as the one
    // call does: the list's eight are admitted in one step and the
    // repeats follow at once, inside the warm-up window of sixty
    // seconds. No run that stalls between them was tried.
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
    // No entry: the request's list is made with it.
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
    // A cache partition, under the profile handed its column whole: the
    // column's fill hashes the list, under the partition's seeds.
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

/// A prompt made with no block hashed is hashed behind a pin's answer too,
/// where the answer is recorded: under a hash index whose host lends no
/// placement map.
/// Under the `manual` preset's sessions rule, with a new key's placement
/// delegated to the profile's stages, a key's second request goes where
/// the key is pinned, and the rule tells the profile's stages of it: the
/// lookup hands the prompt to the record of sent prefixes behind that
/// answer, and the list is hashed for the write. The same prompt under no
/// key then goes to the pin's worker by the record alone, which holds
/// every block of it.
#[test]
fn a_prompt_is_hashed_where_a_pins_answer_is_recorded() {
    let engine = hosted(InProcess::new(keyed_under_sessions(RulePlaced::Told)));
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
