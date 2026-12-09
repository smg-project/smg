//! A single decision that is handed its column whole, inside the token
//! tree its host lends the place: what its column reads there and what the
//! descent stores, the pick's stated share, the request that carries its
//! list of hashes and every other that keeps the record's road, a prompt
//! longer than its hashes and one under a block, the decisions that store
//! nothing, a call's later ask, and the one tree such a request shares
//! with a pair's side at a side's phase.

use std::{
    cell::Cell,
    ptr,
    sync::atomic::{AtomicBool, Ordering},
};

use super::*;

/// How a case's request is made, asked and answered: its phase, whether it
/// carries its list of hashes, whether its host names the prompt's token
/// ids as its entry, whether its caller sends to the pick's targets, and
/// the row the decision picks, a shed where none.
#[derive(Clone, Copy)]
struct Ask {
    phase: Phase,
    listed: bool,
    names: bool,
    sends: bool,
    target: Option<u32>,
}

impl Ask {
    /// A single request that carries no list, names its entry and is shed.
    const SHED: Self = Self {
        phase: Phase::Single,
        listed: false,
        names: true,
        sends: true,
        target: None,
    };

    /// [`Self::SHED`], decided by a pick of the worker at `row`, which its
    /// caller sends to.
    fn to(row: u32) -> Self {
        Self {
            target: Some(row),
            ..Self::SHED
        }
    }

    /// `self` for a request that carries its list of hashes, as a host
    /// that hashed its prompt ahead hands it.
    fn listed(self) -> Self {
        Self {
            listed: true,
            ..self
        }
    }
}

/// What one decision read: each row of the column it was handed, by the
/// index and then by sent prefixes, the pages its request was asked its
/// entry by, and how often it was asked for its list of hashes.
#[derive(Debug, PartialEq)]
struct Read {
    column: Vec<(u32, u32)>,
    pages: Vec<usize>,
    lists: usize,
}

/// Decides a request of the token ids `asked` over `bed`, as `ask` says.
fn read(bed: &Bed, asked: &[u32], ask: Ask) -> Read {
    decided(bed, (Some(asked), None), asked, ask).0
}

/// What the lookup states of the pick of the worker at `row`, for a
/// request of `asked` that carries no list and names its entry.
fn stated(bed: &Bed, asked: &[u32], row: u32) -> Overlap {
    let (_, decision) = decided(bed, (Some(asked), None), asked, Ask::to(row));
    decision.pick().map(Pick::overlap).unwrap_or_default()
}

/// One decision of a prompt its caller holds as token ids or as text,
/// whose host would name `entry` in its token tree: what it read, and the
/// decision. A request that carries no list is made with no block hashed,
/// as the engine's own call makes a request whose caller states an entry
/// (`Made::leaves_hashes`): the lookup asks for the list on the roads that
/// read it. One that carries its list is hashed at its making, and a
/// lookup that asks for the list is answered none: the facts hold it.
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

/// A decision that is handed its column whole and reads sent prefixes is
/// decided inside the token tree its host lends the place, where the
/// model's index holds no block and its request carries no list of hashes
/// and names its entry at the tree's page. The tree's match fills the
/// column: nothing of a prompt sent nowhere, then the prompt's blocks for
/// the worker its pick was sent to, and for a longer prompt the whole
/// blocks the two share. The same descent stores the request for that
/// worker in the host's tree. The entry is asked for once a decision, the
/// request's list of hashes never, and the engine's record of sent
/// prefixes is not written. The crate's own owner of lent trees lends a
/// model's tree at the single phase (`EngineCaches::token_tree` in
/// `crates/grand_central/src/engine/in_process/lent_trees.rs`): a gateway
/// lends through it.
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
    // Sent nowhere yet. The pick of the worker at 1 is stored in the tree.
    assert_eq!(read(&bed, &asked, Ask::to(1)), inside(&nobody));
    let stored = tree.get_tenant_token_counts();
    assert_eq!(stored.get(&address(1)), Some(&asked.len()));
    assert_eq!(stored.len(), 1);
    // The next decision is handed it: four blocks sent to that worker.
    let sent = [(0, 0), (0, 4), (0, 0), (0, 0)];
    assert_eq!(read(&bed, &asked, Ask::SHED), inside(&sent));
    // A longer prompt that begins with it holds the blocks the two share,
    // and a prompt sent nowhere holds nothing.
    assert_eq!(read(&bed, &tokens(1_000, 6), Ask::SHED), inside(&sent));
    assert_eq!(read(&bed, &tokens(5_000, 4), Ask::SHED), inside(&nobody));
    assert_eq!(recorded_blocks(&bed), 0, "the record is not written");
}

/// The pick of such a decision states its worker's entry of the column the
/// tree filled: a miss of the request's blocks for a worker the tree holds
/// nothing for, and the blocks sent for the worker it holds the prompt
/// for, read as sent prefixes. The record's road states the same words of
/// the same sends, under a host that lends no tree.
#[test]
fn a_pick_states_its_workers_entry_of_the_column_the_tree_filled() {
    let asked = tokens(1_000, 4);
    let miss = holds(0, 4, OverlapSource::None);
    let sent = holds(4, 4, OverlapSource::Predictor);
    let (affinity, tree) = lending(false);
    let bed = Bed::new(affinity, handed_whole(), 4);
    assert_eq!(stated(&bed, &asked, 1), miss);
    // That pick stored the prompt for its worker, in the tree.
    assert_eq!(tree.get_tenant_token_counts().len(), 1);
    assert_eq!(stated(&bed, &asked, 1), sent);
    assert_eq!(stated(&bed, &asked, 2), miss);
    // The record's road, under a host that lends no tree.
    let record = Bed::new(hosted(false).0, handed_whole(), 4);
    assert_eq!(stated(&record, &asked, 1), miss);
    assert_eq!(stated(&record, &asked, 1), sent);
    assert_eq!(stated(&record, &asked, 2), miss);
}

/// The road follows what the request carries. A request that carries its
/// list of hashes keeps the record's road whole, though its host lends the
/// place a tree and names its entry there: its host paid for the hashes,
/// and the record reads by them. It is asked for no entry, its column is
/// filled from the record, its pick states that column and is written to
/// the record, and the tree stores nothing of it. The two roads do not see
/// each other's sends: the same prompt handed with no list reads the tree,
/// which holds nothing of it.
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
    // Handed with no list, the same prompt reads the tree.
    assert_eq!(read(&bed, &asked, Ask::SHED).column, nobody);
}

/// Every other request of such a profile keeps the record's road whole:
/// its list of hashes is asked for once, its column is filled by the index
/// and the record, and its pick is written to the record where that road
/// writes one, and to no tree. That is a request whose host names no entry
/// at the tree's page, which is asked for one, and three that are asked
/// for none: a request of text, a request beside an index that holds a
/// block, which the index names alone, and a request whose host lends no
/// tree. What a request on the record's road sent is not in the tree, so
/// the same prompt asked with its entry is handed nothing of it.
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
    // No entry named at the tree's page.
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
    // With its entry the same prompt reads the tree, which holds nothing.
    assert_eq!(read(&bed, &asked, Ask::SHED).column, nobody);
    // A request of text.
    let (affinity, tree) = lending(false);
    let bed = Bed::new(affinity, handed_whole(), 4);
    let said = text(1_000, 4);
    let of_text = |ask| decided(&bed, (None, Some(&said)), &asked, ask).0;
    assert_eq!(of_text(Ask::to(1)), on_record(&nobody, &[]));
    assert_eq!(of_text(Ask::SHED), on_record(&sent, &[]));
    assert!(tree.get_tenant_token_counts().is_empty());
    // Beside an index that holds a block the index names a request of
    // token ids alone, and nothing is written for it.
    let (affinity, tree) = lending(true);
    let bed = Bed::new(affinity, handed_whole(), 4);
    assert_eq!(read(&bed, &asked, Ask::to(1)), on_record(&nobody, &[]));
    assert_eq!(read(&bed, &asked, Ask::SHED), on_record(&nobody, &[]));
    assert!(tree.get_tenant_token_counts().is_empty());
    // Under a host that lends no tree.
    let bed = Bed::new(hosted(false).0, handed_whole(), 4);
    assert_eq!(read(&bed, &asked, Ask::to(1)), on_record(&nobody, &[]));
    assert_eq!(read(&bed, &asked, Ask::SHED), on_record(&sent, &[]));
}

/// A prompt longer than a request's hashes reach is handed whole inside
/// the tree. A request carries its first 256 block hashes, so the record's
/// road knows a prompt of 1,024 blocks by a quarter of it: the column of
/// its repeat holds 256 blocks for the worker it was sent to. The tree
/// holds the prompt's every token, and the column of its repeat holds all
/// 1,024 blocks, as the gateway's own selection matches a prompt whole
/// (`select_worker_with_tokens`,
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_prompt_longer_than_its_hashes_is_handed_whole_inside_the_tree() {
    let long = tokens(1_000, 1_024);
    let whole = [(0, 0), (0, 1_024), (0, 0), (0, 0)];
    let quarter = [(0, 0), (0, 256), (0, 0), (0, 0)];
    // Inside the tree its host lends.
    let (affinity, _tree) = lending(false);
    let bed = Bed::new(affinity, handed_whole(), 4);
    read(&bed, &long, Ask::to(1));
    assert_eq!(read(&bed, &long, Ask::SHED).column, whole);
    // On the record's road, under a host that lends no tree.
    let bed = Bed::new(hosted(false).0, handed_whole(), 4);
    read(&bed, &long, Ask::to(1));
    assert_eq!(read(&bed, &long, Ask::SHED).column, quarter);
}

/// A prompt under one block names nobody on either road. A list that is
/// made holds one hash of such a prompt, of what it has, so the facts tell
/// the two makings apart here too: handed with no list it takes the tree's
/// road, and with its list the record's. Inside the tree a match under one
/// block names nobody, and a prompt under one page is stored for nobody.
/// The record keys nothing of such a prompt, and nothing is written there.
/// A prompt of no token is the one whose list is empty made or not: both
/// makings take the tree's road, to the same end.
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
    // Handed with no list: the tree's road.
    for ask in [Ask::to(1), Ask::SHED] {
        assert_eq!(read(&bed, &short, ask), inside());
    }
    // Handed with its list of one hash: the record's road.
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

/// A decision that answers nobody stores nothing in the tree, and neither
/// does one whose caller sends to none of its targets: the next decision
/// of the prompt is handed nothing. The record is not written either.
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

/// A host that lends its token tree at the single phase from the moment it
/// is told to, and hands no index of cache events.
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

/// A call's later ask carries what its first carried: the call's one value
/// of the prompt's blocks stands as its first making left it, with no
/// list. So each ask is decided by the table that stands at it. Where the
/// first ask read the record, since its host lent no tree yet, and the
/// table read since holds one, the later ask is decided inside the tree:
/// it reads nothing of the record, and its pick is stored in the tree, as
/// any request of the place is from then on.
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
    // The first ask reads the record, and its list is made there.
    let first = Read {
        column: nobody.clone(),
        pages: Vec::new(),
        lists: 1,
    };
    assert_eq!(read(&bed, &asked, Ask::to(1)), first);
    assert!(recorded_blocks(&bed) > 0);
    // The host lends its tree, and the list's table is read anew.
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

/// A host that lends its token tree for one phase alone, and hands no
/// index of cache events.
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

/// A list of four decodes under `spec` whose host lends them a token tree
/// for the decode phase alone, and that tree.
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

/// At a side's phase a list has one table, and its host lends the place
/// one tree. A request asked alone there whose profile is handed its
/// column whole and the pair's side over the list walk that one tree: each
/// is handed what the other sent. Here the pair's decode profile is named
/// no row, and a decode request asked alone resolves to it.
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
    // The request asked alone is stored for the decode at 1.
    let first = read(&bed, &asked, alone(Some(1)));
    assert_eq!(first.pages, [BLOCK as usize]);
    assert_eq!(first.lists, 0);
    let stored = tree.get_tenant_token_counts();
    assert_eq!(stored.get(&address(1)), Some(&asked.len()));
    // The pair's decode side walks the same tree: it is handed that send,
    // and its own goes to the decode at 2.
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

/// A decode request asked alone at a pool whose record is kept for the
/// pair's side alone keeps the record's road, though it is handed its
/// column whole and its host lends the place a tree: its own profile reads
/// no sent prefix, so the table holds no tree for a column. A binding of
/// the decode phase alone whose prefix stage reads cache events alone
/// (`source: index`) and whose two warm-up stages rule by different
/// windows is listed ahead of a pair whose decode profile reads sent
/// prefixes. The request is asked for no entry and for its list of hashes,
/// and the tree stores nothing of it. The pair's side over the same list
/// keeps its tree.
#[test]
fn a_decode_asked_alone_beside_a_record_kept_for_the_pairs_side_keeps_the_records_road() {
    use crate::document::spec::{AffinitySource, ScoreSpec};

    let pair = PolicySpec::pair_presets("round_robin", "cache_aware");
    let mut document = pair.expect("the pair presets");
    document.generation = 1;
    let stock = PolicySpec::preset("cache_aware").expect("the preset");
    let mut ahead = stock.bindings[0].clone();
    ahead.matcher.phase = vec![Phase::Decode];
    ahead.profile = Some("ahead".into());
    document.bindings.insert(0, ahead);
    let by_index = stock.profiles.into_values().next();
    let mut by_index = by_index.expect("the preset's profile");
    for stage in &mut by_index.score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            prefix.source = Some(AffinitySource::Index);
        }
    }
    ruled_twice(&mut by_index);
    document.profiles.insert("ahead".into(), by_index);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let engine = spec.engine();
    assert_eq!(engine.affinity_rows_cap(MODEL, Phase::Decode), 0);
    assert!(!engine.reads_sent_for(MODEL, Phase::Decode));
    assert_eq!(engine.pool_record_for(MODEL, Phase::Decode), Some(false));
    assert!(engine.side_reads_sent(MODEL, Phase::Decode));
    let (bed, tree) = decodes(spec);
    let asked = tokens(1_000, 4);
    let alone = Ask {
        phase: Phase::Decode,
        ..Ask::to(1)
    };
    let first = read(&bed, &asked, alone);
    assert!(first.pages.is_empty(), "asked for no entry");
    assert_eq!(first.lists, 1, "asked for its list of hashes");
    assert!(tree.get_tenant_token_counts().is_empty());
    let standing = bed.pool.table.load();
    let table = standing.as_deref().expect("the list's table");
    assert!(table.column_tree().is_none(), "no tree for a column");
    assert!(table.side_tree().is_some(), "the side's tree stands");
}
