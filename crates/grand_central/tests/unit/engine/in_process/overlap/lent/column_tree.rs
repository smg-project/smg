//! For these profiles, a single decision reading a whole column of sent prefixes can use the
//! lent token tree if the index holds no block, the token request carries no hashes and the
//! host names an entry at the tree's page size. The same descent can store a sent prompt.
//! The tree and the sent-prefix record do not see each other's sends.

use std::{
    cell::Cell,
    ptr,
    sync::atomic::{AtomicBool, Ordering},
};

use super::*;

/// `names` supplies a token entry, `sends` models the caller accepting targets, and a missing
/// target means a shed.
#[derive(Clone, Copy)]
struct Ask {
    phase: Phase,
    listed: bool,
    names: bool,
    sends: bool,
    target: Option<u32>,
}

impl Ask {
    const SHED: Self = Self {
        phase: Phase::Single,
        listed: false,
        names: true,
        sends: true,
        target: None,
    };

    fn to(row: u32) -> Self {
        Self {
            target: Some(row),
            ..Self::SHED
        }
    }

    fn listed(self) -> Self {
        Self {
            listed: true,
            ..self
        }
    }
}

/// Rows pair indexed and sent blocks. `pages` records requested page sizes and `lists`
/// counts requests for hashes.
#[derive(Debug, PartialEq)]
struct Read {
    column: Vec<(u32, u32)>,
    pages: Vec<usize>,
    lists: usize,
}

fn read(bed: &Bed, asked: &[u32], ask: Ask) -> Read {
    decided(bed, (Some(asked), None), asked, ask).0
}

fn stated(bed: &Bed, asked: &[u32], row: u32) -> Overlap {
    let (_, decision) = decided(bed, (Some(asked), None), asked, Ask::to(row));
    decision.pick().map(Pick::overlap).unwrap_or_default()
}

/// With `listed`, the host already hashed the prompt, so the facts carry the list and the
/// callback returns none. Otherwise the lookup can request hashes, as when a caller supplies
/// an entry and `Made::leaves_hashes` defers hashing.
fn decided(
    bed: &Bed,
    (tokens, text): (Option<&[u32]>, Option<&str>),
    entry: &[u32],
    ask: Ask,
) -> (Read, Decision) {
    let made = if ask.listed {
        PromptHashes::under_document(&bed.spec, Some(BLOCK), tokens, text, HashSeeds::PLAIN)
    } else {
        PromptHashes::unhashed(&bed.spec, Some(BLOCK), tokens, text, HashSeeds::PLAIN)
    };
    let whole = made.whole(&bed.spec, tokens, text, HashSeeds::PLAIN);
    let whole = whole.as_ref().filter(|_| !ask.listed);
    let mut facts = RequestFacts {
        model: MODEL,
        phase: ask.phase,
        seed: 7,
        now_micros: NOW,
        ..RequestFacts::default()
    };
    made.write_to(&mut facts);
    let (mut column, mut pages, lists) = (None, Vec::new(), Cell::new(0));
    let decision = decide_hashed::<Never>(
        &bed.affinity,
        &bed.pool,
        &bed.spec,
        &bed.workers,
        &bed.ids,
        &mut facts,
        None,
        |page| {
            pages.push(page);
            ask.names.then(|| TokenKey::of(Cow::Borrowed(entry), 0))
        },
        || None,
        |_| ask.sends,
        || {
            lists.set(lists.get() + 1);
            whole
        },
        &|_, _, _| None,
        Instant::now,
        |facts, _| {
            column = Some(held(facts.affinity));
            match ask.target {
                Some(row) => picked(row, bed.ids[row as usize]),
                None => shed(),
            }
        },
    );
    assert_eq!(decision.pick().is_some(), ask.target.is_some());
    let read = Read {
        column: column.expect("a decision"),
        pages,
        lists: lists.get(),
    };
    (read, decision)
}

/// The gateway lends a model's single-phase tree through `EngineCaches::token_tree`.
#[test]
fn a_decision_handed_its_column_whole_is_decided_inside_its_hosts_token_tree() {
    let (affinity, tree) = lending(false);
    let bed = Bed::new(affinity, handed_whole(), 4);
    assert!(bed.spec.engine().reads_sent_for(MODEL, Phase::Single));
    let asked = tokens(1_000, 4);
    let nobody = [(0, 0); 4];
    let inside = |column: &[(u32, u32)]| Read {
        column: column.to_vec(),
        pages: vec![BLOCK as usize],
        lists: 0,
    };
    assert_eq!(read(&bed, &asked, Ask::to(1)), inside(&nobody));
    let stored = tree.get_tenant_token_counts();
    assert_eq!(stored.get(&address(1)), Some(&asked.len()));
    assert_eq!(stored.len(), 1);
    let sent = [(0, 0), (0, 4), (0, 0), (0, 0)];
    assert_eq!(read(&bed, &asked, Ask::SHED), inside(&sent));
    assert_eq!(read(&bed, &tokens(1_000, 6), Ask::SHED), inside(&sent));
    assert_eq!(read(&bed, &tokens(5_000, 4), Ask::SHED), inside(&nobody));
    assert_eq!(recorded_blocks(&bed), 0, "the record is not written");
}

/// For these four blocks, the tree and record must report the same overlap for the same sends.
#[test]
fn a_pick_states_its_workers_entry_of_the_column_the_tree_filled() {
    let asked = tokens(1_000, 4);
    let miss = holds(0, 4, OverlapSource::None);
    let sent = holds(4, 4, OverlapSource::Predictor);
    let (affinity, tree) = lending(false);
    let bed = Bed::new(affinity, handed_whole(), 4);
    assert_eq!(stated(&bed, &asked, 1), miss);
    assert_eq!(tree.get_tenant_token_counts().len(), 1);
    assert_eq!(stated(&bed, &asked, 1), sent);
    assert_eq!(stated(&bed, &asked, 2), miss);
    let record = Bed::new(hosted(false).0, handed_whole(), 4);
    assert_eq!(stated(&record, &asked, 1), miss);
    assert_eq!(stated(&record, &asked, 1), sent);
    assert_eq!(stated(&record, &asked, 2), miss);
}

/// The record uses hashes the host already computed, even when a tree is available.
#[test]
fn a_request_that_carries_its_list_keeps_the_records_road() {
    let (affinity, tree) = lending(false);
    let bed = Bed::new(affinity, handed_whole(), 4);
    let asked = tokens(1_000, 4);
    let nobody = [(0, 0); 4];
    let sent = [(0, 0), (0, 4), (0, 0), (0, 0)];
    let on_record = |column: &[(u32, u32)]| Read {
        column: column.to_vec(),
        pages: Vec::new(),
        lists: 1,
    };
    let (first, decision) = decided(&bed, (Some(&asked), None), &asked, Ask::to(1).listed());
    assert_eq!(first, on_record(&nobody));
    let miss = holds(0, 4, OverlapSource::None);
    assert_eq!(decision.pick().map(Pick::overlap), Some(miss));
    assert!(
        recorded_blocks(&bed) > 0,
        "the pick is written to the record"
    );
    assert!(tree.get_tenant_token_counts().is_empty(), "and to no tree");
    let (again, decision) = decided(&bed, (Some(&asked), None), &asked, Ask::to(1).listed());
    assert_eq!(again, on_record(&sent));
    let stated = holds(4, 4, OverlapSource::Predictor);
    assert_eq!(decision.pick().map(Pick::overlap), Some(stated));
    assert_eq!(read(&bed, &asked, Ask::SHED).column, nobody);
}

/// A failed entry lookup falls back to hashes. Text and an absent tree skip the entry lookup.
#[test]
fn every_other_request_of_such_a_profile_keeps_the_records_road() {
    let asked = tokens(1_000, 4);
    let page = BLOCK as usize;
    let nobody = [(0, 0); 4];
    let sent = [(0, 0), (0, 4), (0, 0), (0, 0)];
    let on_record = |column: &[(u32, u32)], pages: &[usize]| Read {
        column: column.to_vec(),
        pages: pages.to_vec(),
        lists: 1,
    };
    let (affinity, tree) = lending(false);
    let bed = Bed::new(affinity, handed_whole(), 4);
    let unnamed = |target| Ask {
        names: false,
        target,
        ..Ask::SHED
    };
    let first = read(&bed, &asked, unnamed(Some(1)));
    assert_eq!(first, on_record(&nobody, &[page]));
    assert!(
        recorded_blocks(&bed) > 0,
        "the pick is written to the record"
    );
    assert!(tree.get_tenant_token_counts().is_empty(), "and to no tree");
    let again = read(&bed, &asked, unnamed(None));
    assert_eq!(again, on_record(&sent, &[page]));
    assert_eq!(read(&bed, &asked, Ask::SHED).column, nobody);
    let (affinity, tree) = lending(false);
    let bed = Bed::new(affinity, handed_whole(), 4);
    let said = text(1_000, 4);
    let of_text = |ask| decided(&bed, (None, Some(&said)), &asked, ask).0;
    assert_eq!(of_text(Ask::to(1)), on_record(&nobody, &[]));
    assert_eq!(of_text(Ask::SHED), on_record(&sent, &[]));
    assert!(tree.get_tenant_token_counts().is_empty());
    // With a block in the index, the index alone decides this token request.
    let (affinity, tree) = lending(true);
    let bed = Bed::new(affinity, handed_whole(), 4);
    assert_eq!(read(&bed, &asked, Ask::to(1)), on_record(&nobody, &[]));
    assert_eq!(read(&bed, &asked, Ask::SHED), on_record(&nobody, &[]));
    assert!(tree.get_tenant_token_counts().is_empty());
    let bed = Bed::new(hosted(false).0, handed_whole(), 4);
    assert_eq!(read(&bed, &asked, Ask::to(1)), on_record(&nobody, &[]));
    assert_eq!(read(&bed, &asked, Ask::SHED), on_record(&sent, &[]));
}

/// The record stops at 4,096 hashes here. The tree matches the full prompt as the gateway does.
#[test]
fn a_prompt_longer_than_its_hashes_is_handed_whole_inside_the_tree() {
    let long = tokens(1_000, 5_000);
    let whole = [(0, 0), (0, 5_000), (0, 0), (0, 0)];
    let capped = [(0, 0), (0, 4_096), (0, 0), (0, 0)];
    let (affinity, _tree) = lending(false);
    let bed = Bed::new(affinity, handed_whole(), 4);
    read(&bed, &long, Ask::to(1));
    assert_eq!(read(&bed, &long, Ask::SHED).column, whole);
    let bed = Bed::new(hosted(false).0, handed_whole(), 4);
    read(&bed, &long, Ask::to(1));
    assert_eq!(read(&bed, &long, Ask::SHED).column, capped);
}

/// A nonempty prompt under one block yields one hash when listed, but neither path records it.
#[test]
fn a_prompt_under_one_block_names_nobody_on_either_road() {
    let short: Vec<u32> = (1_000..1_000 + BLOCK - 4).collect();
    let nobody = vec![(0, 0); 4];
    let (affinity, tree) = lending(false);
    let bed = Bed::new(affinity, handed_whole(), 4);
    let inside = || Read {
        column: nobody.clone(),
        pages: vec![BLOCK as usize],
        lists: 0,
    };
    for ask in [Ask::to(1), Ask::SHED] {
        assert_eq!(read(&bed, &short, ask), inside());
    }
    for ask in [Ask::to(1).listed(), Ask::SHED.listed()] {
        let on_record = Read {
            column: nobody.clone(),
            pages: Vec::new(),
            lists: 1,
        };
        assert_eq!(read(&bed, &short, ask), on_record);
    }
    // No token: a list of no hash either way, so the tree's road.
    for ask in [Ask::to(1), Ask::SHED] {
        assert_eq!(read(&bed, &[], ask), inside());
        assert_eq!(read(&bed, &[], ask.listed()), inside());
    }
    assert!(tree.get_tenant_token_counts().is_empty());
    assert_eq!(recorded_blocks(&bed), 0);
}

#[test]
fn a_decision_that_sends_to_nobody_stores_nothing_in_the_tree() {
    let (affinity, tree) = lending(false);
    let bed = Bed::new(affinity, handed_whole(), 4);
    let asked = tokens(1_000, 4);
    let unsent = Ask {
        sends: false,
        ..Ask::to(1)
    };
    for ask in [Ask::SHED, unsent] {
        let seen = read(&bed, &asked, ask);
        assert_eq!(seen.pages, [BLOCK as usize]);
        assert_eq!(seen.lists, 0);
        assert!(tree.get_tenant_token_counts().is_empty());
    }
    assert_eq!(read(&bed, &asked, Ask::SHED).column, [(0, 0); 4]);
    assert_eq!(recorded_blocks(&bed), 0);
}

struct LendsLater {
    tree: Arc<TokenTree>,
    lends: AtomicBool,
}

impl CacheIndexes for LendsLater {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        None
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        Some(BLOCK)
    }

    fn token_tree(&self, _: &str, phase: Phase) -> Option<Arc<TokenTree>> {
        let lends = phase == Phase::Single && self.lends.load(Ordering::Relaxed);
        lends.then(|| Arc::clone(&self.tree))
    }
}

/// A list made during lookup leaves the call's original unhashed input intact for later asks.
#[test]
fn a_calls_later_ask_is_decided_by_the_table_that_stands_at_it() {
    let tree = Arc::new(TokenTree::with_config(BLOCK as usize, Default::default()));
    let host = Arc::new(LendsLater {
        tree: Arc::clone(&tree),
        lends: AtomicBool::new(false),
    });
    let affinity = Affinity::default();
    affinity.set_indexes(Arc::clone(&host) as Arc<dyn CacheIndexes>);
    let mut bed = Bed::new(affinity, handed_whole(), 4);
    let asked = tokens(1_000, 4);
    let nobody = vec![(0, 0); 4];
    let first = Read {
        column: nobody.clone(),
        pages: Vec::new(),
        lists: 1,
    };
    assert_eq!(read(&bed, &asked, Ask::to(1)), first);
    assert!(recorded_blocks(&bed) > 0);
    host.lends.store(true, Ordering::Relaxed);
    bed.pool = PoolAffinity::default();
    let later = Read {
        column: nobody,
        pages: vec![BLOCK as usize],
        lists: 0,
    };
    assert_eq!(read(&bed, &asked, Ask::to(2)), later);
    let stored = tree.get_tenant_token_counts();
    assert_eq!(stored.get(&address(2)), Some(&asked.len()));
    assert_eq!(stored.len(), 1);
}

struct LendsAt {
    tree: Arc<TokenTree>,
    phase: Phase,
}

impl CacheIndexes for LendsAt {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        None
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        Some(BLOCK)
    }

    fn token_tree(&self, _: &str, phase: Phase) -> Option<Arc<TokenTree>> {
        (phase == self.phase).then(|| Arc::clone(&self.tree))
    }
}

fn decodes(spec: AppliedSpec) -> (Bed, Arc<TokenTree>) {
    let tree = Arc::new(TokenTree::with_config(BLOCK as usize, Default::default()));
    let host = LendsAt {
        tree: Arc::clone(&tree),
        phase: Phase::Decode,
    };
    let affinity = Affinity::default();
    affinity.set_indexes(Arc::new(host) as Arc<dyn CacheIndexes>);
    (Bed::new(affinity, spec, 4), tree)
}

/// Here a standalone decode resolves to the pair's whole-column profile and shares its table.
#[test]
fn a_request_asked_alone_at_a_sides_phase_walks_the_tree_the_pairs_side_walks() {
    let spec = paired_as(|mut document| {
        let decode = document.profiles.get_mut("decode");
        ruled_twice(decode.expect("the decodes' profile"));
        document
    });
    let engine = spec.engine();
    assert_eq!(engine.affinity_rows_cap(MODEL, Phase::Decode), 0);
    assert!(engine.reads_sent_for(MODEL, Phase::Decode));
    assert!(engine.side_reads_sent(MODEL, Phase::Decode));
    let (bed, tree) = decodes(spec);
    let asked = tokens(1_000, 4);
    let alone = |target| Ask {
        phase: Phase::Decode,
        target,
        ..Ask::SHED
    };
    let first = read(&bed, &asked, alone(Some(1)));
    assert_eq!(first.pages, [BLOCK as usize]);
    assert_eq!(first.lists, 0);
    let stored = tree.get_tenant_token_counts();
    assert_eq!(stored.get(&address(1)), Some(&asked.len()));
    let hashes = hashed(&asked);
    let paired = request(&hashes, 7, NOW);
    let list = Asked {
        affinity: &bed.affinity,
        spec: &bed.spec,
        workers: &bed.workers,
        ids: &bed.ids,
        model: MODEL,
        phase: Phase::Decode,
        now: NOW,
    };
    let side = bed.pool.with_table(&list, |table| {
        let mut entry = Entry {
            ask: Some(|_: usize| Some(TokenKey::of(Cow::Borrowed(&asked[..]), 0))),
            named: None,
        };
        let walks = table.side_walks(&mut entry);
        let walks = walks.expect("the side walks a tree");
        assert!(ptr::eq(walks.1, &*tree), "the tree lent for the phase");
        let whole = table.column_tree().expect("the tree of a column");
        assert!(ptr::eq(whole, walks.1), "one tree of the place");
        let key = entry.named.as_ref().map(|(_, key)| key);
        let (mut column, mut decided, mut seen) = (Column::default(), None, Vec::new());
        walk_side(
            Some(walks).zip(key),
            &bed.workers,
            &paired,
            &mut column,
            &mut decided,
            |decision| decision.pick().map(|_| bed.workers[2].url()),
            |rows, decided| {
                seen = held(rows);
                *decided = Some(picked(2, bed.ids[2]));
            },
        );
        seen
    });
    assert_eq!(side, [(0, 0), (0, 4), (0, 0), (0, 0)]);
    let both = [(0, 0), (0, 4), (0, 4), (0, 0)];
    assert_eq!(read(&bed, &asked, alone(None)).column, both);
}
