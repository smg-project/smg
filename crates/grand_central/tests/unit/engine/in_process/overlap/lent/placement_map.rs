//! Under a hash index, only the single phase can use a lent placement map. The profile must
//! read sent prefixes and take named rows. A lent map replaces the cache-event index even
//! when that index holds a block. A missing entry does not fall back to the record.
//! Like Classic's `select_worker_hash`, search heads deepest first. For a valid entry, record
//! the first target the caller sends to at every boundary reached, including an exact fit.

use super::*;

/// Pair sides fill columns from the sent-prefix record here, even if the host offers a map.
#[test]
fn a_side_of_a_pair_is_asked_for_no_placement_map() {
    use crate::document::spec::{IndexKind, IndexSpec};
    for phase in [Phase::Prefill, Phase::Decode] {
        let (affinity, host, _) = lending_everywhere();
        let mut document =
            PolicySpec::pair_presets("cache_aware", "cache_aware").expect("the pair presets");
        document.generation = 1;
        document.view.boundaries = vec![2 * BLOCK, 4 * BLOCK];
        let hash = IndexSpec {
            kind: IndexKind::Hash,
            ..IndexSpec::default()
        };
        document.index.insert("*".into(), hash);
        let spec = AppliedSpec::validate(&document).expect("the pair document validates");
        let side = Bed::new(affinity, spec, 4);
        let asked = prompt(1_000, 5);
        let facts = request(&asked, 7, NOW);
        let (column_of, read) = side.column(&facts, phase);
        let read = read.expect("the record speaks for the side");
        record_by_column(&side.pool, phase, &facts, read, &column_of, side.ids[1]);
        let (column_of, _) = side.column(&facts, phase);
        let held = held(&column_of);
        assert_eq!(held, [(0, 0), (0, 4), (0, 0), (0, 0)], "{phase:?}");
        let asks = host.maps.load(Ordering::Relaxed);
        assert_eq!(asks, 0, "{phase:?}: no map is asked for");
    }
}

/// A standalone prefill or decode shares the side's table regardless of its binding.
#[test]
fn a_request_alone_at_a_sides_phase_is_asked_for_no_placement_map() {
    for phase in [Phase::Prefill, Phase::Decode, Phase::Encode] {
        let (affinity, host, placed) = lending_everywhere();
        let bed = Bed::new(affinity, hashed_at(&[BLOCK], 60), 4);
        let (asked, now) = (tokens(1_000, 2), Instant::now());
        let named = bed.placed_in(phase, &asked, Some(2), now);
        assert!(named.holders.is_empty(), "{phase:?}: nobody held the head");
        let named = bed.placed_in(phase, &asked, Some(2), now);
        assert_eq!(named.holders, [(2, 0, 1)], "{phase:?}: by the record");
        assert!(placed.is_empty(), "{phase:?}: the lent map holds nothing");
        let asks = host.maps.load(Ordering::Relaxed);
        assert_eq!(asks, 0, "{phase:?}: no map is asked for");
    }
}

#[test]
fn a_request_is_decided_inside_the_placement_map_its_host_lends() {
    let (affinity, host, placed) = lending_placed(true);
    let bed = Bed::new(affinity, hashed_at(&[BLOCK, 3 * BLOCK], 60), 4);
    let (asked, now) = (tokens(1_000, 4), Instant::now());
    let nobody: &[(u32, u32, u32)] = &[];
    let first = bed.placed_at(&asked, 0, Some(1), now);
    assert_eq!(
        (first.holders.as_slice(), first.tree),
        (nobody, Some(TreeMatch::head(0, 64)))
    );
    assert_eq!(placed.len(), 2);
    let again = bed.placed_at(&asked, 0, None, now);
    assert_eq!(again.holders, [(1, 0, 3)]);
    assert_eq!(again.tree, Some(TreeMatch::head(48, 64)));
    let mut other = asked.clone();
    other[20] += 9_000;
    let shared = bed.placed_at(&other, 0, None, now);
    assert_eq!(shared.holders, [(1, 0, 1)]);
    assert_eq!(shared.tree, Some(TreeMatch::head(16, 64)));
    assert_eq!(placed.len(), 2, "a shed writes nothing");
    bed.placed_at(&asked, 0, Some(2), now);
    let both = bed.placed_at(&asked, 0, None, now);
    assert_eq!(both.holders, [(1, 0, 3), (2, 0, 3)]);
    let short = bed.placed_at(&asked[..8], 0, Some(3), now);
    assert_eq!((short.holders.as_slice(), short.tree), (nobody, None));
    assert_eq!(placed.len(), 2);
    let whole = bed.placed_at(&asked[..16], 0, None, now);
    assert_eq!(whole.holders, [(1, 0, 1), (2, 0, 1)]);
    assert_eq!(whole.tree, Some(TreeMatch::head(16, 16)));
    assert_eq!(host.asked.load(Ordering::Relaxed), 0);
    // Every decision above stands at one instant, so on one table.
    assert_eq!(host.maps.load(Ordering::Relaxed), 1, "one ask a table");
}

/// One passing holder keeps both rows here. Even if every head fails, a send is recorded.
#[test]
fn a_head_whose_holders_the_pass_refuses_is_passed_for_the_next() {
    let (affinity, _, placed) = lending_placed(false);
    let bed = Bed::new(affinity, hashed_at(&[BLOCK, 3 * BLOCK], 60), 4);
    let (asked, now) = (tokens(1_000, 4), Instant::now());
    let mut other = asked.clone();
    other[20] += 9_000;
    bed.placed_at(&asked, 0, Some(1), now);
    bed.placed_at(&other, 0, Some(2), now);
    let but_one = |holders: &[AffinityHolder]| Some(holders.iter().any(|holder| holder.row != 1));
    let named = bed.placed_kept(&asked, 0, None, now, but_one);
    assert_eq!(named.holders, [(1, 0, 1), (2, 0, 1)]);
    assert_eq!(named.tree, Some(TreeMatch::head(16, 64)));

    let nobody: &[(u32, u32, u32)] = &[];
    let named = bed.placed_kept(&asked, 0, Some(3), now, |_| Some(false));
    assert_eq!(
        (named.holders.as_slice(), named.tree),
        (nobody, Some(TreeMatch::head(0, 64)))
    );
    let written = bed.placed_at(&asked, 0, None, now);
    assert_eq!(written.holders, [(1, 0, 3), (3, 0, 3)]);
    assert_eq!(placed.len(), 3);
}

/// Price the head in tokens as Classic does. Only the holder's block count rounds down.
#[test]
fn a_head_that_is_no_whole_number_of_blocks_is_stated_by_its_tokens() {
    let (affinity, _, _) = lending_placed(false);
    let bed = Bed::new(affinity, hashed_at(&[20], 60), 4);
    let (asked, now) = (tokens(1_000, 4), Instant::now());
    bed.placed_at(&asked, 0, Some(1), now);
    let named = bed.placed_at(&asked, 0, None, now);
    assert_eq!(named.holders, [(1, 0, 1)]);
    assert_eq!(named.tree, Some(TreeMatch::head(20, 64)));
}

/// As in Classic, no match ratio is reported. This profile also gives no uncached credit.
#[test]
fn a_pick_made_inside_a_lent_placement_map_states_no_share() {
    let (affinity, _, placed) = lending_placed(false);
    let bed = Bed::new(affinity, hashed_at(&[BLOCK], 60), 4);
    let (asked, now) = (tokens(1_000, 2), Instant::now());
    assert_eq!(bed.stated_in_map(&asked, 1, now), Overlap::NONE, "a miss");
    assert_eq!(placed.len(), 1, "the miss is written");
    assert_eq!(bed.stated_in_map(&asked, 1, now), Overlap::NONE, "a hit");
    assert_eq!(bed.stated_in_map(&asked, 2, now), Overlap::NONE, "a spill");
}

/// As in Classic, a hit credits the head's tokens against the prompt for send accounting alone.
#[test]
fn under_the_uncached_credit_a_pick_of_a_heads_holder_states_the_head() {
    let (affinity, _, placed) = lending_placed(false);
    let spec = hashed_under(&[BLOCK, 3 * BLOCK], 60, true);
    let bed = Bed::new(affinity, spec, 4);
    let (asked, now) = (tokens(1_000, 4), Instant::now());
    let head = |tokens: u16, of: u16| Overlap {
        blocks: tokens,
        of,
        source: OverlapSource::Map,
        margin_held: false,
    };
    assert_eq!(bed.stated_in_map(&asked, 1, now), Overlap::NONE, "a miss");
    assert_eq!(placed.len(), 2, "the miss is written at both boundaries");
    assert_eq!(bed.stated_in_map(&asked, 1, now), head(48, 64), "a hit");
    // Classic charges the whole prompt for a miss or spill. Neither earns credit here.
    assert_eq!(bed.stated_in_map(&asked, 2, now), Overlap::NONE, "a spill");
    assert_eq!(bed.stated_in_map(&asked, 2, now), head(48, 64), "its next");
    let mut other = asked.clone();
    other[20] += 9_000;
    assert_eq!(bed.stated_in_map(&other, 3, now), Overlap::NONE);
    assert_eq!(bed.stated_in_map(&asked[..40], 1, now), head(16, 40));

    let keyed: Vec<u32> = [7_000_001, 7_000_002]
        .iter()
        .chain(&asked)
        .copied()
        .collect();
    let stated_keyed = |target: u32| {
        let (_, decision) = bed.placed_decided(MODEL, &keyed, 2, Some(target), now, |_| None);
        decision.pick().expect("a pick").overlap()
    };
    assert_eq!(stated_keyed(3), Overlap::NONE, "nobody under the partition");
    assert_eq!(stated_keyed(3), head(48, 64));

    // Only row 3 holds the deeper head of `other`. Without it, row 1 can claim the first head.
    let stated_kept = |target: u32, kept: &dyn Fn(&[AffinityHolder]) -> Option<bool>| {
        let (_, decision) = bed.placed_decided(MODEL, &other, 0, Some(target), now, kept);
        decision.pick().expect("a pick").overlap()
    };
    let but_first = |holders: &[AffinityHolder]| Some(holders.iter().any(|holder| holder.row != 1));
    assert_eq!(stated_kept(3, &but_first), head(48, 64));
    let but_last = |holders: &[AffinityHolder]| Some(holders.iter().any(|holder| holder.row != 3));
    assert_eq!(stated_kept(1, &but_last), head(16, 64));
}

/// Holders remain live at the time limit. Classic reads the clock once for lookup and write.
/// The engine passes the decision instant to both.
#[test]
fn a_placement_holder_lives_by_the_decisions_instant() {
    let (affinity, _, _) = lending_placed(false);
    let bed = Bed::new(affinity, hashed_at(&[BLOCK], 60), 4);
    let (asked, sent) = (tokens(1_000, 2), Instant::now());
    bed.placed_at(&asked, 0, Some(1), sent);
    let at = |seconds: u64| bed.placed_at(&asked, 0, None, sent + Duration::from_secs(seconds));
    assert_eq!(at(60).holders, [(1, 0, 1)]);
    assert!(at(61).holders.is_empty());
}

/// Hash a partition's two marker ids before the head. Exclude them from head and prompt lengths.
#[test]
fn a_placement_is_keyed_as_the_classic_policy_keys_it() {
    let (affinity, _, placed) = lending_placed(false);
    let bed = Bed::new(affinity, hashed_at(&[BLOCK, 3 * BLOCK], 60), 4);
    let (ids, now) = (tokens(1_000, 4), Instant::now());
    let marker = [7_000_001, 7_000_002];
    let keyed: Vec<u32> = marker.iter().chain(&ids).copied().collect();
    bed.placed_at(&ids, 0, Some(1), now);
    bed.placed_at(&keyed, 2, Some(2), now);
    let holders_at = |marker: Option<[u32; 2]>, end: usize| {
        let key = (end, hash_token_head(marker, &ids[..end]));
        let holders = placed.get(&key).expect("a placement at the boundary");
        let addresses = holders.iter().map(|holder| holder.worker_url.clone());
        addresses.collect::<Vec<_>>()
    };
    let address = |row: usize| vec![bed.workers[row].url().to_string()];
    for end in [16, 48] {
        assert_eq!(holders_at(None, end), address(1));
        assert_eq!(holders_at(Some(marker), end), address(2));
    }
    assert_eq!(placed.len(), 4);
    assert_eq!(bed.placed_at(&ids, 0, None, now).holders, [(1, 0, 3)]);
    let named = bed.placed_at(&keyed, 2, None, now);
    assert_eq!(named.holders, [(2, 0, 3)]);
    assert_eq!(named.tree, Some(TreeMatch::head(48, 64)));
    let nobody: &[(u32, u32, u32)] = &[];
    let odd: [&[u32]; 2] = [&[9], &[1, 2, 3]];
    for ahead in odd {
        let entry: Vec<u32> = ahead.iter().chain(&ids).copied().collect();
        let named = bed.placed_at(&entry, ahead.len(), Some(3), now);
        assert_eq!((named.holders.as_slice(), named.tree), (nobody, None));
        assert_eq!(placed.len(), 4);
        assert_eq!(holders_at(None, 16), address(1));
    }
}

/// Check targets best first. Classic records the selected worker among sendable candidates.
#[test]
fn a_placement_map_is_written_for_the_first_target_its_caller_sends_to() {
    let (affinity, _, placed) = lending_placed(false);
    let bed = Bed::new(affinity, hashed_at(&[BLOCK], 60), 4);
    let three = || {
        let mut targets = Targets::new();
        for position in 1..4 {
            targets.push(Target {
                position,
                id: bed.ids[position as usize],
                ..Target::default()
            });
        }
        Decision::Pick(Pick {
            targets,
            trace: Trace::default(),
            session_verdict: SessionVerdict::None,
        })
    };
    let place = |key: &[u32], marker: usize, sent: &[u32]| {
        let hashes = hashed(key.get(marker..).unwrap_or_default());
        let asked = RefCell::new(Vec::new());
        let entry = TokenKey::of(Cow::Borrowed(key), marker);
        decide(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut request(&hashes, 7, NOW),
            None,
            |_| Some(entry),
            || None,
            |target| {
                asked.borrow_mut().push(target.position);
                sent.contains(&target.position)
            },
            |_| three(),
        );
        asked.into_inner()
    };
    let holders = |key: &[u32]| {
        let end = BLOCK as usize;
        let held = placed.get(&(end, hash_token_head(None::<[u32; 2]>, &key[..end])));
        let holders = held.iter().flat_map(|held| held.iter());
        holders
            .map(|holder| holder.worker_url.clone())
            .collect::<Vec<_>>()
    };
    let (first, second, none) = (tokens(1_000, 2), tokens(2_000, 2), tokens(3_000, 2));
    assert_eq!(place(&first, 0, &[1, 2, 3]), [1]);
    assert_eq!(holders(&first), [address(1)]);
    assert_eq!(place(&second, 0, &[2, 3]), [1, 2]);
    assert_eq!(holders(&second), [address(2)]);
    assert_eq!(place(&none, 0, &[]), [1, 2, 3]);
    assert!(holders(&none).is_empty());
    assert_eq!(placed.len(), 2);
    // A marker past the entry's ids: no entry of the map.
    assert!(place(&[7], 2, &[1, 2, 3]).is_empty());
    assert_eq!(placed.len(), 2);
}

#[test]
fn a_request_that_names_no_entry_in_a_lent_placement_map_is_named_nobody() {
    let asked = tokens(1_000, 4);
    let nobody: &[(u32, u32, u32)] = &[];
    let (affinity, _, placed) = lending_placed(false);
    let bed = Bed::new(affinity, hashed_at(&[BLOCK], 60), 4);
    for _ in 0..2 {
        let named = bed.decide(&request(&hashed(&asked), 7, NOW), Some(1));
        let named = named.expect("rows named");
        assert_eq!((named.holders.as_slice(), named.tree), (nobody, None));
    }
    assert!(placed.is_empty());
}

/// Map boundaries count token ids, so an entry with a page unit cannot create a placement.
#[test]
fn an_entry_that_states_a_unit_names_nobody_in_a_lent_placement_map() {
    let asked = tokens(1_000, 4);
    let (affinity, _, placed) = lending_placed(false);
    let bed = Bed::new(affinity, hashed_at(&[BLOCK], 60), 4);
    let named = |unit: u32, target: Option<u32>| {
        let mut key = TokenKey::of(Cow::Borrowed(&asked[..]), 0);
        key.page_tokens = unit;
        let named = bed.decide_keyed(&request(&hashed(&asked), 7, NOW), Some(key), target);
        named.expect("rows named")
    };
    for _ in 0..2 {
        let paged = named(BLOCK, Some(1));
        assert!(paged.holders.is_empty());
        assert_eq!(paged.tree, None);
    }
    assert!(placed.is_empty());
    assert!(named(0, Some(1)).holders.is_empty());
    assert_eq!(named(0, None).holders, [(1, 0, 1)]);
    assert_eq!(placed.len(), 1);
}

#[test]
fn a_profile_that_reads_no_sent_prefix_is_lent_no_map() {
    use crate::document::spec::{AffinitySource, IndexSpec, ScoreSpec};

    let mut document = PolicySpec::preset("cache_aware").expect("the preset");
    document.generation = 1;
    document.view.boundaries = vec![BLOCK];
    let index = IndexSpec {
        kind: IndexKind::Hash,
        ttl_s: 60,
        ..IndexSpec::default()
    };
    document.index.insert("*".into(), index);
    let profile = document.profiles.get_mut("cache_aware");
    for stage in &mut profile.expect("the preset's profile").score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            prefix.source = Some(AffinitySource::Index);
        }
    }
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    assert_eq!(spec.engine().pool_record_for(MODEL, Phase::Single), None);
    let (affinity, _, placed) = lending_placed(false);
    let bed = Bed::new(affinity, spec, 4);
    let (asked, now) = (tokens(1_000, 2), Instant::now());
    let nobody: &[(u32, u32, u32)] = &[];
    for _ in 0..2 {
        let named = bed.placed_at(&asked, 0, Some(1), now);
        assert_eq!((named.holders.as_slice(), named.tree), (nobody, None));
    }
    assert!(placed.is_empty());
}

/// Only the shared model has a hash index here. The workers' first models use trees.
#[test]
fn a_shared_model_of_its_workers_is_decided_inside_the_map_lent_for_it() {
    use smg_worker::{
        identity::builder::BasicWorkerBuilder, model_card::ModelCard, test_support::no_health_check,
    };

    use crate::document::spec::IndexSpec;

    const SHARED: &str = "model-s";
    struct Lender(Arc<PlacementMap>);
    impl CacheIndexes for Lender {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            None
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            Some(BLOCK)
        }

        fn placement_map(&self, model: &str, phase: Phase) -> Option<Arc<PlacementMap>> {
            (model == SHARED && phase == Phase::Single).then(|| Arc::clone(&self.0))
        }
    }
    let placed = Arc::new(PlacementMap::default());
    let host = Lender(Arc::clone(&placed));
    let affinity = Affinity::default();
    affinity.set_indexes(Arc::new(host) as Arc<dyn CacheIndexes>);
    let mut document = PolicySpec::preset("cache_aware").expect("the preset");
    document.generation = 1;
    document.view.boundaries = vec![BLOCK];
    let index = IndexSpec {
        kind: IndexKind::Hash,
        ..IndexSpec::default()
    };
    document.index.insert(SHARED.into(), index);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let mut bed = Bed::new(affinity, spec, 2);
    for (at, first) in [MODEL, "model-b"].into_iter().enumerate() {
        let cards = vec![ModelCard::new(first), ModelCard::new(SHARED)];
        let built = <BasicWorkerBuilder>::new(address(at)).models(cards);
        bed.workers[at] = Arc::new(built.health_config(no_health_check()).build());
    }
    let (asked, now) = (tokens(1_000, 4), Instant::now());
    bed.placed_for(SHARED, &asked, Some(1), now);
    assert_eq!(placed.len(), 1);
    let named = bed.placed_for(SHARED, &asked, None, now);
    assert_eq!(named.holders, [(1, 0, 1)]);
}
