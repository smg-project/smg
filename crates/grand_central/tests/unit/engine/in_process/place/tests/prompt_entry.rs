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

const WHOLE: Overlap = Overlap {
    blocks: 100,
    of: 100,
    source: OverlapSource::Predictor,
    ..Overlap::NONE
};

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

/// A page is sixteen tokens, and every prompt here is whole pages.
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
    let mut said = "a system prompt of some length. ".repeat(2_000);
    let first = sent(&said);
    for turn in 1..32 {
        said.push_str(&format!("turn {turn:059}"));
        assert_eq!(sent(&said), first, "turn {turn}");
    }
}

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

#[test]
fn a_rule_is_asked_of_a_target_once_a_decision() {
    let (engine, tree) = lent("cache_aware", Also::Nothing);
    let engine = hosted(engine);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let listed: Vec<WorkerId> = list.iter().map(|one| worker_id(one.as_ref())).collect();
    let behind_the_list = |picks: &[WorkerId]| [&listed[..], picks].concat();
    let asked = RefCell::new(Vec::new());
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

#[test]
fn a_models_first_block_sends_the_next_call_to_its_holder() {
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

#[test]
fn a_prompt_is_hashed_where_a_lookup_reads_its_hashes() {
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

#[test]
fn a_reader_of_a_tree_alone_is_hashed_for_no_lookup() {
    use crate::document::spec::{AffinitySource, ScoreSpec};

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

#[test]
fn a_text_is_hashed_where_a_lookup_reads_its_hashes() {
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
    let filled = PublishedList::new(pool(8));
    let request = stating_text(&filled, &entry);
    let mut call = Call::default();
    let asked = single(column.loaded(), &request, Some(filled.lent()), &mut call);
    let first = asked.expect("a placement").id();
    let hashed = matches!(call.whole.get(), Some(Some(_)));
    assert!(hashed, "the column's fill hashed them");
    // The repeats read real admission times and follow at once, inside the sixty-second warm-up
    // window. No run that stalls between them was tried.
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

#[test]
fn a_prompt_is_hashed_where_a_column_is_filled() {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let profile = document
        .profiles
        .get_mut("cache_aware")
        .expect("the preset's profile");
    profile.score.insert(0, "warmup-slice".into());
    profile.score.push(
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
    static NESTED_AT_ISSUE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    static NESTED_AT_DISPATCH: RefCell<Option<Box<dyn FnOnce()>>> =
        const { RefCell::new(None) };
    static NESTED_AT_RELEASE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

const MISS: SelectionClass = SelectionClass::new(B::ExpectedWaitFallback, O::Miss);
const HIT: SelectionClass = SelectionClass::new(B::TreeMatch, O::DeepestHolder);

/// Each placement passed here comes from a document with a lease listener and holds a lease.
fn class_of(placed: &mut Placement<'_>) -> Option<SelectionClass> {
    let held = placed.lease_mut().expect("the placement holds its lease");
    held.decision().pick().and_then(|pick| pick.selection())
}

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

fn nesting_stages() -> StageRegistry {
    let mut stages = StageRegistry::builtin();
    stages
        .picker("nested-at-issue", || Box::new(NestedIssuePicker))
        .expect("a free name");
    stages
}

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

fn shed_under_admits() -> Unplaced {
    Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "admits",
        retry_after_secs: 1,
        side: None,
    }
}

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

const ID_HEADER: &str = "x-host-id";

/// Runs `at_read` once when explain sampling reads [`ID_HEADER`] after the pick.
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

#[test]
fn with_selection_reports_miss_hit_and_none_for_non_affinity_alternate_or_shed() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    let (engine, _tree) = lent("cache_aware", Also::Nothing);
    let engine = hosted(engine);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..256).collect();

    let entry = Entry::of(&tokens);
    let first_req = stating(&members, &entry, None);
    let (first, first_selection) = InProcess::with_selection(|| engine.place(&first_req));
    let first = first.expect("first placement");
    assert_eq!(
        first_selection,
        Some(SelectionClass::new(B::ExpectedWaitFallback, O::Miss))
    );

    let second_entry = Entry::of(&tokens);
    let second_req = stating(&members, &second_entry, None);
    let (second, second_selection) = InProcess::with_selection(|| engine.place(&second_req));
    let second = second.expect("second placement");
    assert_eq!(second.id(), first.id());
    assert_eq!(
        second_selection,
        Some(SelectionClass::new(B::TreeMatch, O::DeepestHolder))
    );

    let shed_entry = Entry::of(&tokens);
    let shed_calls = Cell::new(0);
    let denies = |_: &dyn Worker| {
        shed_calls.set(shed_calls.get() + 1);
        shed_calls.get() <= 4
    };
    let shed_req = stating(&members, &shed_entry, Some(&denies));
    let (shed, shed_selection) = InProcess::with_selection(|| engine.place(&shed_req));
    assert!(shed.is_err());
    assert_eq!(shed_entry.asked.get(), 1);
    assert_eq!(shed_selection, None);

    let alt_entry = Entry::of(&tokens);
    let alt_calls = Cell::new(0);
    let holder = first.id();
    let turns = |worker: &dyn Worker| {
        alt_calls.set(alt_calls.get() + 1);
        alt_calls.get() <= 4 || worker_id(worker) != holder
    };
    let alt_req = stating(&members, &alt_entry, Some(&turns));
    let (alt, alt_selection) = InProcess::with_selection(|| engine.place(&alt_req));
    let alt = alt.expect("alternate target placement");
    assert_eq!(alt_entry.asked.get(), 1);
    assert_ne!(alt.id(), holder);
    assert_eq!(alt.overlap, Overlap::NONE);
    assert_eq!(alt_selection, None);

    // An alternate target with Overlap::NONE right after a hit carries no stale class.
    let hit_entry = Entry::of(&tokens);
    let hit_req = stating(&members, &hit_entry, None);
    let (_, hit_selection) = InProcess::with_selection(|| engine.place(&hit_req));
    assert_eq!(
        hit_selection,
        Some(SelectionClass::new(B::TreeMatch, O::DeepestHolder))
    );
    let alt_after_entry = Entry::of(&tokens);
    let alt_after_calls = Cell::new(0);
    let alt_id = alt.id();
    let turns_both = |worker: &dyn Worker| {
        alt_after_calls.set(alt_after_calls.get() + 1);
        alt_after_calls.get() <= 4 || (worker_id(worker) != holder && worker_id(worker) != alt_id)
    };
    let alt_after_req = stating(&members, &alt_after_entry, Some(&turns_both));
    let (alt_after, alt_after_selection) =
        InProcess::with_selection(|| engine.place(&alt_after_req));
    let alt_after = alt_after.expect("alternate placement after hit");
    assert_eq!(alt_after_entry.asked.get(), 1);
    assert_eq!(alt_after.overlap, Overlap::NONE);
    assert_eq!(alt_after_selection, None);

    // A non-affinity fast path right after a hit carries no stale class.
    let (p2_engine, _) = lent("power_of_two", Also::Nothing);
    let p2_engine = hosted(p2_engine);
    let p2_entry = Entry::of(&tokens);
    let p2_req = stating(&members, &p2_entry, None);
    let (p2, p2_selection) = InProcess::with_selection(|| p2_engine.place(&p2_req));
    let _ = p2.expect("power_of_two placement");
    assert_eq!(p2_selection, None);

    // Nested scopes leave an already-classified outer pick its own class on both return and unwind.
    let miss_return_tokens: Vec<u32> = (1_000..1_256).collect();
    let outer_return_entry = Entry::of(&tokens);
    let outer_return_req = stating(&members, &outer_return_entry, None);
    let (outer_return, outer_return_selection) = InProcess::with_selection(|| {
        let outer = engine.place(&outer_return_req);
        let inner_entry = Entry::of(&miss_return_tokens);
        let inner_req = stating(&members, &inner_entry, None);
        let (inner, inner_selection) = InProcess::with_selection(|| engine.place(&inner_req));
        assert!(inner.is_ok());
        assert_eq!(
            inner_selection,
            Some(SelectionClass::new(B::ExpectedWaitFallback, O::Miss))
        );
        outer
    });
    assert!(outer_return.is_ok());
    assert_eq!(outer_return_selection, Some(HIT));

    let miss_panic_tokens: Vec<u32> = (2_000..2_256).collect();
    let outer_panic_entry = Entry::of(&tokens);
    let outer_panic_req = stating(&members, &outer_panic_entry, None);
    let (outer_panic, outer_panic_selection) = InProcess::with_selection(|| {
        let outer = engine.place(&outer_panic_req);
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            let _ = InProcess::with_selection(|| -> Result<Placement<'_>, Unplaced> {
                let inner_entry = Entry::of(&miss_panic_tokens);
                let inner_req = stating(&members, &inner_entry, None);
                let _ = engine.place(&inner_req).expect("placed before panic");
                panic!("simulated rule unwind");
            });
        }));
        assert!(panicked.is_err());
        outer
    });
    assert!(outer_panic.is_ok());
    assert_eq!(outer_panic_selection, Some(HIT));
}
