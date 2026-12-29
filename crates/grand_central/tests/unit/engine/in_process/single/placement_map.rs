use super::*;

struct LendsMap(Arc<PlacementMap>);

impl overlap::CacheIndexes for LendsMap {
    fn index(&self, _: &str) -> Option<Arc<dyn overlap::CacheIndex>> {
        None
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }

    fn placement_map(&self, _: &str, _: Phase) -> Option<Arc<PlacementMap>> {
        Some(Arc::clone(&self.0))
    }
}

fn lending_map(kv: Option<(f32, f32)>) -> (InProcess, Arc<PlacementMap>) {
    lending_under(&hashed_document(kv))
}

pub(crate) fn hashed_document(kv: Option<(f32, f32)>) -> PolicySpec {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    document.view.boundaries = vec![64, 256];
    let index = IndexSpec {
        kind: IndexKind::Hash,
        ..IndexSpec::default()
    };
    document.index.insert("*".into(), index);
    let profile = document.profiles.get_mut("cache_aware");
    let profile = profile.expect("the preset's profile");
    profile.score.retain(|stage| stage.name() != "warmup-slice");
    for stage in &mut profile.score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(params)) = stage {
            params.threshold = Some(0.0);
        }
        // The preset names its KV stage bare: a case's two values stand in
        // the stage's own parameters.
        if let (true, Some((spread, ceiling))) = (stage.name() == "kv-pressure", kv) {
            let mut params = KvPressureParams::default();
            (params.spread, params.ceiling) = (Some(spread), Some(ceiling));
            *stage = ScoreStage::KvPressure(params).into();
        }
    }
    document
}

pub(crate) fn lending_under(document: &PolicySpec) -> (InProcess, Arc<PlacementMap>) {
    lending_map_of(AppliedSpec::validate(document).expect("the document validates"))
}

pub(crate) fn lending_map_of(spec: AppliedSpec) -> (InProcess, Arc<PlacementMap>) {
    let engine = InProcess::new(spec);
    let map = Arc::new(PlacementMap::default());
    engine
        .affinity()
        .set_indexes(Arc::new(LendsMap(Arc::clone(&map))));
    (engine, map)
}

fn sent_by_map(
    engine: &InProcess,
    members: &PublishedList,
    tokens: &[u32],
    seed: u64,
    loads: Option<Arc<LoadSnapshot>>,
) -> u32 {
    sent_by_map_at(engine, members, tokens, seed, loads, Instant::now())
}

fn sent_by_map_at(
    engine: &InProcess,
    members: &PublishedList,
    tokens: &[u32],
    seed: u64,
    loads: Option<Arc<LoadSnapshot>>,
    now: Instant,
) -> u32 {
    tried_by_map(engine, members, tokens, seed, loads, now, &[])
}

fn tried_by_map(
    engine: &InProcess,
    members: &PublishedList,
    tokens: &[u32],
    seed: u64,
    loads: Option<Arc<LoadSnapshot>>,
    now: Instant,
    tried: &[WorkerId],
) -> u32 {
    let mut asked = request();
    asked.facts.seed = seed;
    asked.facts.tried = tried;
    asked_by_map(engine, members, tokens, asked, loads, now)
}

fn asked_by_map(
    engine: &InProcess,
    members: &PublishedList,
    tokens: &[u32],
    asked: Request<'_>,
    loads: Option<Arc<LoadSnapshot>>,
    now: Instant,
) -> u32 {
    let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
    let mut asked = asked;
    hashes.write_to(&mut asked.facts);
    let asks = Asks {
        key: Some(tokens),
        loads,
        ..Asks::of(asked, Some(members))
    };
    let answered = engine.decide_under(GatewayId::LOCAL, &asks, now);
    let decided = answered.expect("an answer").whole();
    let decided = decided.expect("a whole decision").0;
    assert_eq!(asks.keyed.get(), 1, "the entry is asked for once");
    let pick = decided.decision.pick().expect("a pick");
    pick.targets.first().expect("a target").position
}

fn holders_of(map: &PlacementMap, tokens: &[u32], end: usize) -> Vec<String> {
    let key = (end, hash_token_head(None::<[u32; 2]>, &tokens[..end]));
    let held = map.get(&key);
    let mut names: Vec<String> = held.map_or_else(Vec::new, |held| {
        held.iter()
            .map(|holder| holder.worker_url.clone())
            .collect()
    });
    names.sort();
    names
}

fn sharing_the_first_head() -> Vec<u32> {
    let mut other: Vec<u32> = (0..64).collect();
    other.extend(9_000_000..9_000_400);
    other
}

fn roomed_document() -> PolicySpec {
    let mut document = hashed_document(None);
    let profile = document.profiles.get_mut("cache_aware");
    let room = HasRoomParams {
        used: BTreeMap::from([("candidate.in_flight".to_owned(), 1.0)]),
        capacity_per_worker: Some(Capacity::Fixed(100.0)),
        headroom: 0.0,
        capacity: None,
    };
    let filters = &mut profile.expect("the preset's profile").filter;
    filters.push(FilterStage::HasRoom(room).into());
    document
}

fn ids_of(list: &[Arc<dyn Worker>]) -> Vec<WorkerId> {
    list.iter()
        .map(|worker| worker_id(worker.as_ref()))
        .collect()
}

fn two_holders_of_the_first_head(
    engine: &InProcess,
    map: &PlacementMap,
    list: &Arc<[Arc<dyn Worker>]>,
    now: Instant,
) -> (Vec<u32>, u32, u32) {
    let members = PublishedList::new(Arc::clone(list));
    let said: Vec<u32> = (0..256).collect();
    let deep = sent_by_map_at(engine, &members, &said, 0, None, now);
    let tried = [ids_of(list)[deep as usize]];
    let other = sharing_the_first_head();
    let shallow = tried_by_map(engine, &members, &other, 1, None, now, &tried);
    assert_ne!(shallow, deep, "a retry leaves the worker it tried");
    let address = |at: u32| list[at as usize].url().to_owned();
    let mut both = [address(deep), address(shallow)];
    both.sort();
    assert_eq!(holders_of(map, &said, 64), both);
    assert_eq!(holders_of(map, &said, 256), [address(deep)]);
    (said, deep, shallow)
}

fn holders_of_one_head(
    engine: &InProcess,
    list: &Arc<[Arc<dyn Worker>]>,
    count: u64,
    now: Instant,
) -> (Vec<u32>, Vec<u32>) {
    let members = PublishedList::new(Arc::clone(list));
    let said: Vec<u32> = (0..256).collect();
    let every = ids_of(list);
    let mut holders: Vec<u32> = Vec::new();
    for seed in 0..count {
        let tried: Vec<WorkerId> = holders.iter().map(|&at| every[at as usize]).collect();
        let went = tried_by_map(engine, &members, &said, seed, None, now, &tried);
        assert!(!holders.contains(&went), "a retry leaves what it tried");
        holders.push(went);
    }
    (said, holders)
}

#[test]
fn a_conversation_goes_back_to_its_worker_by_the_placement_map() {
    let (engine, map) = lending_map(None);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let mut said: Vec<u32> = (0..256).collect();
    let first = sent_by_map(&engine, &members, &said, 0, None);
    for turn in 1..16_u32 {
        said.extend(turn * 1_000_000..turn * 1_000_000 + 16);
        let went = sent_by_map(&engine, &members, &said, u64::from(turn), None);
        assert_eq!(went, first, "turn {turn}");
    }
    let other = sharing_the_first_head();
    let went = sent_by_map(&engine, &members, &other, 99, None);
    assert_eq!(went, first, "the head of 64 tokens");
    let address = vec![list[first as usize].url().to_owned()];
    for (prompt, end) in [(&said, 64), (&said, 256), (&other, 256)] {
        assert_eq!(holders_of(&map, prompt, end), address, "the head of {end}");
    }
    assert_eq!(map.len(), 3, "a key for each head written");
}

#[test]
fn a_head_whose_holders_are_not_ready_is_passed_for_the_next() {
    for seed in 0..16 {
        let (engine, map) = lending_map(None);
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let said: Vec<u32> = (0..256).collect();
        let deep = sent_by_map(&engine, &members, &said, 0, None);
        list[deep as usize].set_status(WorkerStatus::NotReady);
        let other = sharing_the_first_head();
        let shallow = sent_by_map(&engine, &members, &other, 1, None);
        assert_ne!(shallow, deep, "seed {seed}");
        let both = {
            let mut both = [deep, shallow].map(|at| list[at as usize].url().to_owned());
            both.sort();
            both
        };
        assert_eq!(holders_of(&map, &said, 64), both, "seed {seed}");
        let went = sent_by_map(&engine, &members, &said, seed, None);
        assert_eq!(went, shallow, "seed {seed}: the holder of the first head");

        let fresh: Vec<u32> = (0..64).chain(5_000_000..5_000_400).collect();
        list[shallow as usize].set_status(WorkerStatus::NotReady);
        let third = sent_by_map(&engine, &members, &fresh, seed, None);
        assert!(![deep, shallow].contains(&third), "seed {seed}");
    }
}

#[test]
fn a_heads_holders_are_asked_the_test_of_the_requests_own_binding() {
    let mut document = hashed_document(None);
    document.bindings[0].matcher.model = MODEL.to_owned();
    for seed in 0..16 {
        let (engine, _) = lending_under(&document);
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        // Every send is decided at one instant: a holder's lifetime is
        // counted from it, whatever the pace of the test's run.
        let now = Instant::now();
        let said: Vec<u32> = (0..256).collect();
        let deep = sent_by_map_at(&engine, &members, &said, 0, None, now);
        list[deep as usize].set_status(WorkerStatus::NotReady);
        let other = sharing_the_first_head();
        let shallow = sent_by_map_at(&engine, &members, &other, 1, None, now);
        assert_ne!(shallow, deep, "seed {seed}");
        (0..2).for_each(|_| list[shallow as usize].increment_load());
        let went = sent_by_map_at(&engine, &members, &said, seed, None, now);
        assert_eq!(went, shallow, "seed {seed}: the holder of the first head");
    }
}

#[test]
fn a_heads_holders_are_asked_the_test_of_the_profile_whose_rows_they_are() {
    let mut document = roomed_document();
    let stock = hashed_document(None).profiles["cache_aware"].clone();
    let roomed = document.profiles.insert("cache_aware".to_owned(), stock);
    let roomed = roomed.expect("the profile with the room rule");
    document.profiles.insert("roomed".to_owned(), roomed);
    let rest = document.bindings[0].clone();
    document.bindings[0].matcher.prompt_tokens = serde_json::from_str(r#"{"min":4096}"#).ok();
    assert!(document.bindings[0].matcher.prompt_tokens.is_some());
    document.bindings.push(rest);
    document.bindings[1].profile = Some("roomed".into());
    let sum = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &sum, &[]).expect("the sum takes it");
    assert_eq!(spec.engine().most_rows(), 2, "the later profile's rows");
    let (engine, _) = lending_map_of(spec);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let said: Vec<u32> = (0..256).collect();
    let deep = sent_by_map(&engine, &members, &said, 0, None);
    (0..200).for_each(|_| list[deep as usize].increment_load());
    let other = sharing_the_first_head();
    let shallow = sent_by_map(&engine, &members, &other, 2, None);
    assert_ne!(shallow, deep);
    (0..5).for_each(|_| list[shallow as usize].increment_load());
    for seed in 0..8 {
        let went = sent_by_map(&engine, &members, &said, seed, None);
        assert_eq!(went, shallow, "seed {seed}: the holder that has room");
    }
}

#[test]
fn a_heads_holders_are_asked_that_profiles_test_beside_a_shadow_too() {
    let mut document = roomed_document();
    let stock = hashed_document(None).profiles["cache_aware"].clone();
    let roomed = document.profiles.insert("cache_aware".to_owned(), stock);
    let roomed = roomed.expect("the profile with the room rule");
    document.profiles.insert("roomed".to_owned(), roomed);
    let plain = r#"{"filter":["healthy"],"pick":"round-robin"}"#;
    let plain = serde_json::from_str(plain).expect("a profile");
    document.profiles.insert("plain".to_owned(), plain);
    let rest = document.bindings[0].clone();
    document.bindings[0].matcher.prompt_tokens = serde_json::from_str(r#"{"min":4096}"#).ok();
    assert!(document.bindings[0].matcher.prompt_tokens.is_some());
    document.bindings.push(rest);
    document.bindings[1].profile = Some("roomed".into());
    document.bindings[1].compare = Some(ShadowSpec::Profile("plain".to_owned()));
    let sum = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &sum, &[]).expect("the sum takes it");
    assert_eq!(spec.engine().most_rows(), 2, "the later profile's rows");
    let (engine, _) = lending_map_of(spec);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let said: Vec<u32> = (0..256).collect();
    let deep = sent_by_map(&engine, &members, &said, 0, None);
    (0..200).for_each(|_| list[deep as usize].increment_load());
    let other = sharing_the_first_head();
    let shallow = sent_by_map(&engine, &members, &other, 2, None);
    assert_ne!(shallow, deep);
    (0..5).for_each(|_| list[shallow as usize].increment_load());
    for seed in 0..8 {
        let went = sent_by_map(&engine, &members, &said, seed, None);
        assert_eq!(went, shallow, "seed {seed}: the holder that has room");
    }
}

#[test]
fn a_head_a_soft_filter_alone_refuses_stands_where_the_filter_steps_aside() {
    let (engine, _) = lending_under(&roomed_document());
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let said: Vec<u32> = (0..256).collect();
    let lone: Vec<u32> = (2_000_000..2_000_256).collect();
    let deep = sent_by_map(&engine, &members, &said, 0, None);
    let kept = sent_by_map(&engine, &members, &lone, 1, None);
    let fill = |at: u32| (0..200).for_each(|_| list[at as usize].increment_load());

    fill(deep);
    let other = sharing_the_first_head();
    let shallow = sent_by_map(&engine, &members, &other, 2, None);
    assert_ne!(shallow, deep);
    (0..5).for_each(|_| list[shallow as usize].increment_load());
    for seed in 0..8 {
        let went = sent_by_map(&engine, &members, &said, seed, None);
        assert_eq!(went, shallow, "seed {seed}: the holder that has room");
    }

    (0..4).filter(|&at| at != deep).for_each(fill);
    for seed in 0..16 {
        let went = sent_by_map(&engine, &members, &lone, seed, None);
        assert_eq!(
            went, kept,
            "seed {seed}: the holder, over the rule as all are"
        );
    }
}

#[test]
fn a_retry_that_tried_every_worker_follows_its_holder_by_the_map() {
    let (engine, map) = lending_map(None);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let said: Vec<u32> = (0..256).collect();
    let now = Instant::now();
    let holder = sent_by_map_at(&engine, &members, &said, 0, None, now);
    let address = |at: u32| list[at as usize].url().to_owned();
    assert_eq!(holders_of(&map, &said, 256), [address(holder)]);

    let every = ids_of(&list);
    for seed in 0..16 {
        let went = tried_by_map(&engine, &members, &said, seed, None, now, &every);
        assert_eq!(went, holder, "seed {seed}: every worker tried");
    }
    assert_eq!(holders_of(&map, &said, 256), [address(holder)]);

    let one = [every[holder as usize]];
    let went = tried_by_map(&engine, &members, &said, 0, None, now, &one);
    assert_ne!(went, holder, "the tried holder steps aside");
    let mut both = [address(holder), address(went)];
    both.sort();
    assert_eq!(holders_of(&map, &said, 256), both);
}

#[test]
fn a_head_the_hard_filters_refuse_is_passed_where_no_worker_passes_every_filter() {
    for seed in 0..8 {
        let (engine, map) = lending_map(None);
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let now = Instant::now();
        let (said, deep, shallow) = two_holders_of_the_first_head(&engine, &map, &list, now);
        list[deep as usize].set_status(WorkerStatus::NotReady);
        (0..5).for_each(|_| list[shallow as usize].increment_load());
        let every = ids_of(&list);
        let went = tried_by_map(&engine, &members, &said, seed, None, now, &every);
        assert_eq!(went, shallow, "seed {seed}: the first head's ready holder");
    }
}

#[test]
fn a_worker_outside_a_requests_places_passes_no_head_for_it() {
    let (engine, _) = lending_map(None);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let said: Vec<u32> = (0..256).collect();
    let now = Instant::now();
    let holder = sent_by_map_at(&engine, &members, &said, 0, None, now);
    let beside = (holder + 1) % 4;
    let every = ids_of(&list);
    let tried = [every[holder as usize], every[beside as usize]];
    let mut places = [holder, beside];
    places.sort_unstable();
    (0..5).for_each(|_| list[holder as usize].increment_load());
    for seed in 0..8 {
        let mut asked = request();
        asked.facts.seed = seed;
        asked.facts.tried = &tried;
        asked.constraints.places = Some(&places);
        let went = asked_by_map(&engine, &members, &said, asked, None, now);
        assert_eq!(went, holder, "seed {seed}: the holder, tried as both are");
    }
}

#[test]
fn a_worker_among_a_requests_places_passes_a_head_for_it() {
    for seed in 0..8 {
        let (engine, map) = lending_map(None);
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let now = Instant::now();
        let (said, deep, shallow) = two_holders_of_the_first_head(&engine, &map, &list, now);
        (0..5).for_each(|_| list[shallow as usize].increment_load());
        let third = (0..4).find(|at| ![deep, shallow].contains(at));
        let mut places = [deep, shallow, third.expect("a third worker")];
        places.sort_unstable();
        let tried = [ids_of(&list)[deep as usize]];
        let mut asked = request();
        asked.facts.seed = seed;
        asked.facts.tried = &tried;
        asked.constraints.places = Some(&places);
        let went = asked_by_map(&engine, &members, &said, asked, None, now);
        assert_eq!(went, shallow, "seed {seed}: the first head's holder");
    }
}

#[test]
fn a_head_stands_by_its_third_holder_as_by_its_first() {
    for seed in 0..8 {
        for all_tried in [false, true] {
            // One boundary: a head that is passed leaves no other to stand.
            let mut document = hashed_document(None);
            document.view.boundaries = vec![256];
            let (engine, _) = lending_under(&document);
            let list = pool(4);
            let members = PublishedList::new(Arc::clone(&list));
            let now = Instant::now();
            let (said, holders) = holders_of_one_head(&engine, &list, 3, now);
            // A head's holders are read in the order of their places.
            let third = *holders.iter().max().expect("three holders");
            for &at in holders.iter().filter(|&&at| at != third) {
                list[at as usize].set_status(WorkerStatus::NotReady);
            }
            (0..5).for_each(|_| list[third as usize].increment_load());
            let every = ids_of(&list);
            let tried: &[WorkerId] = if all_tried { &every } else { &[] };
            let went = tried_by_map(&engine, &members, &said, seed, None, now, tried);
            assert_eq!(went, third, "seed {seed}: every worker tried ({all_tried})");
        }
    }
}

#[test]
fn a_head_stands_by_the_fourth_row_of_its_address() {
    let shared = "http://worker-0:8000";
    for seed in 0..8 {
        for all_tried in [false, true] {
            let mut document = hashed_document(None);
            document.view.boundaries = vec![256];
            let (engine, map) = lending_under(&document);
            let mut list: Vec<Arc<dyn Worker>> =
                (0..4).map(|_| ready_worker(shared, MODEL)).collect();
            list.push(ready_worker("http://worker-1:8000", MODEL));
            let list: Arc<[Arc<dyn Worker>]> = Arc::from(list);
            let members = PublishedList::new(Arc::clone(&list));
            let now = Instant::now();
            let said: Vec<u32> = (0..256).collect();
            list[4].set_status(WorkerStatus::NotReady);
            let first = sent_by_map_at(&engine, &members, &said, seed, None, now);
            assert!(first < 4, "seed {seed}: a worker at the shared address");
            assert_eq!(holders_of(&map, &said, 256), [shared.to_owned()]);
            list[4].set_status(WorkerStatus::Ready);
            for worker in &list[..3] {
                worker.set_status(WorkerStatus::NotReady);
            }
            (0..5).for_each(|_| list[3].increment_load());
            let every = ids_of(&list);
            let tried: &[WorkerId] = if all_tried { &every } else { &[] };
            let went = tried_by_map(&engine, &members, &said, seed, None, now, tried);
            assert_eq!(went, 3, "seed {seed}: every worker tried ({all_tried})");
        }
    }
}

#[test]
fn a_holder_that_passes_at_a_second_read_passes_no_head_of_its_own() {
    use std::sync::atomic::{AtomicU32, Ordering};

    use crate::engine::framework::Filter;
    #[derive(Debug)]
    struct Moved {
        list: Arc<[Arc<dyn Worker>]>,
        armed: AtomicU32,
        said: AtomicU32,
    }
    #[derive(Debug)]
    struct Moves(Arc<Moved>);
    impl Filter for Moves {
        fn name(&self) -> &'static str {
            "moves"
        }

        fn soft(&self) -> bool {
            true
        }

        fn row_wise(&self) -> bool {
            true
        }

        fn keep(&self, _: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
            let Moved { list, armed, said } = &*self.0;
            if row.position == armed.load(Ordering::Relaxed) {
                let worker = &list[row.position as usize];
                match said.fetch_add(1, Ordering::Relaxed) {
                    0 => (0..200).for_each(|_| worker.decrement_load()),
                    1 => (0..400).for_each(|_| worker.increment_load()),
                    _ => {}
                }
            }
            row.in_flight < 100
        }
    }
    /// One boundary: a head that is passed leaves no other to stand.
    fn moving(list: &Arc<[Arc<dyn Worker>]>) -> (InProcess, Arc<Moved>) {
        let moved = Arc::new(Moved {
            list: Arc::clone(list),
            armed: AtomicU32::new(u32::MAX),
            said: AtomicU32::new(0),
        });
        let mut catalog = StageRegistry::builtin();
        let state = Arc::clone(&moved);
        let added = catalog.filter("moves", move || Box::new(Moves(Arc::clone(&state))));
        added.expect("a free name");
        let mut document = hashed_document(None);
        document.view.boundaries = vec![256];
        let profile = document.profiles.get_mut("cache_aware");
        let filters = &mut profile.expect("the preset's profile").filter;
        filters.push("moves".into());
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
        let engine = InProcess::new(spec.expect("the document validates"));
        let map = Arc::new(PlacementMap::default());
        engine.affinity().set_indexes(Arc::new(LendsMap(map)));
        (engine, moved)
    }
    fn of_two(later: bool, placed: bool, seed: u64) -> (u32, u32) {
        let list = pool(4);
        let (engine, moved) = moving(&list);
        let now = Instant::now();
        let (said, holders) = holders_of_one_head(&engine, &list, 2, now);
        for worker in list.iter() {
            (0..200).for_each(|_| worker.increment_load());
        }
        let mover = holders[usize::from(later)];
        moved.armed.store(mover, Ordering::Relaxed);
        let every = [0, 1, 2, 3];
        let mut asked = request();
        asked.facts.seed = seed;
        asked.constraints.places = placed.then_some(&every[..]);
        let members = PublishedList::new(Arc::clone(&list));
        let went = asked_by_map(&engine, &members, &said, asked, None, now);
        (went, mover)
    }
    fn of_three(seed: u64) -> (u32, u32) {
        let list = pool(4);
        let (engine, moved) = moving(&list);
        let now = Instant::now();
        let (said, holders) = holders_of_one_head(&engine, &list, 3, now);
        let mover = *holders.iter().max().expect("three holders");
        for at in 0..4_u32 {
            let worker = &list[at as usize];
            match (at == mover, holders.contains(&at)) {
                (true, _) => (0..200).for_each(|_| worker.increment_load()),
                (false, true) => worker.set_status(WorkerStatus::NotReady),
                (false, false) => (0..100).for_each(|_| worker.increment_load()),
            }
        }
        moved.armed.store(mover, Ordering::Relaxed);
        let members = PublishedList::new(Arc::clone(&list));
        let went = sent_by_map_at(&engine, &members, &said, seed, None, now);
        (went, mover)
    }
    for seed in 0..4 {
        for (later, placed) in [(false, false), (false, true), (true, false), (true, true)] {
            let (went, mover) = of_two(later, placed, seed);
            assert_eq!(
                went, mover,
                "seed {seed}: the holder written second moves ({later}), places stated ({placed})"
            );
        }
        let (went, mover) = of_three(seed);
        assert_eq!(went, mover, "seed {seed}: the third of three holders");
    }
}

#[test]
fn two_soft_filters_no_worker_passes_can_leave_a_retry_nobody_named() {
    for seed in 0..8 {
        let (engine, map) = lending_under(&roomed_document());
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let now = Instant::now();
        let (said, deep, shallow) = two_holders_of_the_first_head(&engine, &map, &list, now);
        let fill = |at: u32, by: u32| (0..by).for_each(|_| list[at as usize].increment_load());
        (0..4).filter(|&at| at != deep).for_each(|at| fill(at, 200));
        fill(shallow, 50);
        let tried = [ids_of(&list)[deep as usize]];
        let went = tried_by_map(&engine, &members, &said, seed, None, now, &tried);
        assert!(
            ![deep, shallow].contains(&went),
            "seed {seed}: nobody is named, and the less loaded worker takes it"
        );
    }
}

#[test]
fn a_lent_map_is_read_and_written_at_the_decisions_instant() {
    let (engine, map) = lending_map(None);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let hash = IndexSpec {
        kind: IndexKind::Hash,
        ..IndexSpec::default()
    };
    assert_eq!(hash.ttl_seconds(), 180);
    let life = Duration::from_secs(180);
    let (began, second) = (Instant::now(), Duration::from_secs(1));
    let said: Vec<u32> = (0..256).collect();
    let first = sent_by_map_at(&engine, &members, &said, 0, None, began);
    list[first as usize].set_status(WorkerStatus::NotReady);
    let shares = sharing_the_first_head();
    let other = sent_by_map_at(&engine, &members, &shares, 1, None, began + life - second);
    assert_ne!(other, first);
    list[first as usize].set_status(WorkerStatus::Ready);

    let past = began + life + second;
    let went = sent_by_map_at(&engine, &members, &said, 2, None, past);
    assert_eq!(went, other, "the first holder is past its lifetime");
    let key = (256, hash_token_head(None::<[u32; 2]>, &said[..256]));
    let held = map.get(&key).expect("the deepest head");
    let touched: Vec<(&str, Instant)> = held
        .iter()
        .map(|holder| (holder.worker_url.as_str(), holder.last_touch))
        .collect();
    assert_eq!(touched, [(list[other as usize].url(), past)]);
}

#[test]
fn under_kv_pressure_a_hash_request_goes_by_load_and_is_still_written() {
    let (engine, map) = lending_map(Some((0.3, 0.9)));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let said: Vec<u32> = (0..256).collect();
    let holder = sent_by_map(&engine, &members, &said, 0, None);
    let light = (holder + 1) % 4;
    let reports = |pressed: bool| {
        let reports = (0..4_u32).map(|at| {
            let queued = if at == light { 0 } else { 90_000 };
            let used = if pressed && at == holder { 0.95 } else { 0.1 };
            let url = format!("http://worker-{at}:8000");
            (url, one_rank_load(queued, used, 1_000.0))
        });
        LoadSnapshot::from_loads_for_test(reports.collect())
    };
    for seed in 0..8 {
        let went = sent_by_map(&engine, &members, &said, seed, Some(reports(false)));
        assert_eq!(went, holder, "seed {seed}: no pressure");
    }
    let address = |at: u32| list[at as usize].url().to_owned();
    assert_eq!(holders_of(&map, &said, 256), [address(holder)]);

    let went = sent_by_map(&engine, &members, &said, 8, Some(reports(true)));
    assert_eq!(went, light, "the shortest queue, ahead of the holder");
    let mut both = [address(holder), address(light)];
    both.sort();
    for end in [64, 256] {
        assert_eq!(holders_of(&map, &said, end), both, "the head of {end}");
    }
}

#[test]
fn two_holders_of_a_head_under_a_hash_index_are_told_apart_by_wait_under_any_decay() {
    use crate::document::routing_settings::{PolicySettings, RoutingSettings};
    for decay in [0.0, 0.01, 1.0] {
        let mut policy = PolicySettings::of_label("cache_aware").expect("a policy of that name");
        if let PolicySettings::CacheAware {
            overlap_decay,
            cache_index,
            cache_boundaries,
            ..
        } = &mut policy
        {
            *overlap_decay = decay;
            *cache_index = IndexKind::Hash;
            *cache_boundaries = vec![256];
        }
        let settings = RoutingSettings {
            policy,
            ..RoutingSettings::default()
        };
        let mut document = settings.policy_document().expect("the settings translate");
        document.generation = 1;
        let (engine, _map) = lending_under(&document);
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let now = Instant::now();
        let (said, holders) = holders_of_one_head(&engine, &list, 2, now);
        let (quick, slow) = (holders[0], holders[1]);
        // The slow holder's queue is shorter, but its KV pressure makes its expected wait longer.
        let reports = || {
            let reports = (0..4_u32).map(|at| {
                let (queued, kv) = if at == quick {
                    (10_000, 0.1)
                } else if at == slow {
                    (2_000, 0.99)
                } else {
                    (50_000, 0.5)
                };
                let url = format!("http://worker-{at}:8000");
                (url, one_rank_load(queued, kv, 2_000.0))
            });
            LoadSnapshot::from_loads_for_test(reports.collect())
        };
        for seed in 0..8 {
            let went = sent_by_map_at(&engine, &members, &said, seed, Some(reports()), now);
            assert_eq!(went, quick, "a decay of {decay}, seed {seed}");
        }
    }
}
