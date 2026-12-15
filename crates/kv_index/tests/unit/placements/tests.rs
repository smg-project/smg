use super::*;

const TTL: Duration = Duration::from_secs(180);
/// A request with no partition.
const NONE: Option<[u32; 2]> = None;

/// The live holders of the 16-token head of `tokens` under "m", by name.
fn live(store: &ModelPlacements, tokens: &[u32], now: Instant) -> Option<Vec<String>> {
    let key = (16, hash_token_head(NONE, &tokens[..16]));
    store.live_holders("m", key, now, TTL, |holders| {
        holders.iter().map(|h| h.worker_url.clone()).collect()
    })
}

#[test]
fn a_models_map_is_made_at_its_first_record_and_a_read_makes_none() {
    let store = ModelPlacements::new();
    let tokens: Vec<u32> = (0..32).collect();
    let now = Instant::now();
    assert_eq!(live(&store, &tokens, now), None);
    assert!(store.is_empty() && store.get("m").is_none());

    store.record("m", NONE, &tokens, &[16, 32], "w1", now, TTL);
    let map = store.get("m").unwrap();
    // One key a boundary, and no key of a head that was not recorded.
    assert_eq!(map.len(), 2);
    assert_eq!(live(&store, &tokens, now), Some(vec!["w1".to_string()]));
    let other: Vec<u32> = (100..132).collect();
    assert_eq!(live(&store, &other, now), None);
    assert!(store.get("n").is_none());
    // A write of no boundary makes its model's map too, with no key.
    store.record("n", NONE, &tokens, &[], "w1", now, TTL);
    assert!(store.get("n").unwrap().is_empty());
}

#[test]
fn a_map_asked_for_to_lend_is_the_models_map_from_then_on() {
    let store = ModelPlacements::new();
    let tokens: Vec<u32> = (0..16).collect();
    let now = Instant::now();
    let lent = store.get_or_new("m");
    assert!(lent.is_empty() && !store.is_empty());
    // A write through the lent map is read through the store, and a
    // write through the store through the lent map.
    record_in(&lent, NONE, &tokens, &[16], "w1", now, TTL);
    assert_eq!(live(&store, &tokens, now), Some(vec!["w1".to_string()]));
    store.record("m", NONE, &tokens, &[16], "w2", now, TTL);
    let key = (16, hash_token_head(NONE, &tokens));
    let count = |holders: &[PlacementHolder]| holders.len();
    assert_eq!(live_holders_in(&lent, key, now, TTL, count), Some(2));
    assert!(Arc::ptr_eq(&lent, &store.get_or_new("m")));
}

#[test]
fn a_head_keeps_three_holders_and_the_stalest_leaves_for_a_fourth() {
    let store = ModelPlacements::new();
    let tokens: Vec<u32> = (0..16).collect();
    let start = Instant::now();
    let at = |secs: u64| start + Duration::from_secs(secs);
    for (secs, worker) in [(0, "w1"), (1, "w2"), (2, "w3")] {
        store.record("m", NONE, &tokens, &[16], worker, at(secs), TTL);
    }
    // A worker recorded again is touched, and held once.
    store.record("m", NONE, &tokens, &[16], "w1", at(3), TTL);
    let mut held = live(&store, &tokens, at(3)).unwrap();
    held.sort();
    assert_eq!(held, ["w1", "w2", "w3"]);

    store.record("m", NONE, &tokens, &[16], "w4", at(4), TTL);
    let mut held = live(&store, &tokens, at(4)).unwrap();
    held.sort();
    assert_eq!(held.len(), PLACEMENT_HOLDER_CAP);
    assert_eq!(held, ["w1", "w3", "w4"]);
}

/// A worker recorded again under the cap is touched where it stands:
/// the head holds it once, at the later instant.
#[test]
fn a_worker_recorded_again_under_the_cap_is_held_once() {
    let store = ModelPlacements::new();
    let tokens: Vec<u32> = (0..16).collect();
    let start = Instant::now();
    let at = |secs: u64| start + Duration::from_secs(secs);
    store.record("m", NONE, &tokens, &[16], "w1", at(0), TTL);
    store.record("m", NONE, &tokens, &[16], "w2", at(1), TTL);
    store.record("m", NONE, &tokens, &[16], "w1", at(2), TTL);
    let key = (16, hash_token_head(NONE, &tokens));
    let touches = |holders: &[PlacementHolder]| -> Vec<(String, Instant)> {
        let touch = |h: &PlacementHolder| (h.worker_url.clone(), h.last_touch);
        holders.iter().map(touch).collect()
    };
    let held = store.live_holders("m", key, at(2), TTL, touches);
    let both = vec![("w1".to_string(), at(2)), ("w2".to_string(), at(1))];
    assert_eq!(held, Some(both));
}

#[test]
fn a_holder_past_its_lifetime_leaves_at_a_read_and_its_key_at_a_sweep() {
    let store = ModelPlacements::new();
    let tokens: Vec<u32> = (0..16).collect();
    let start = Instant::now();
    store.record("m", NONE, &tokens, &[16], "w1", start, TTL);
    assert_eq!(live(&store, &tokens, start + TTL).unwrap(), ["w1"]);

    let late = start + TTL + Duration::from_secs(1);
    // The read prunes the holder and keeps the key.
    assert_eq!(live(&store, &tokens, late), Some(Vec::new()));
    assert_eq!(store.get("m").unwrap().len(), 1);

    let mut counts = Vec::new();
    let kept = store.sweep(TTL, late, |model, keys| {
        counts.push((model.to_string(), keys));
    });
    assert_eq!((kept, counts), (0, vec![("m".to_string(), 0)]));
    assert!(store.get("m").unwrap().is_empty());
}

#[test]
fn a_removal_takes_a_worker_from_every_model_or_from_the_named_one() {
    let store = ModelPlacements::new();
    let tokens: Vec<u32> = (0..16).collect();
    let now = Instant::now();
    let key = (16, hash_token_head(NONE, &tokens));
    for model in ["m", "n"] {
        for worker in ["w1", "w2", "w3"] {
            store.record(model, NONE, &tokens, &[16], worker, now, TTL);
        }
    }
    let held = |model: &str| {
        let read = |holders: &[PlacementHolder]| {
            let mut names: Vec<String> = holders.iter().map(|h| h.worker_url.clone()).collect();
            names.sort();
            names
        };
        store.live_holders(model, key, now, TTL, read)
    };

    store.remove_worker("w1");
    store.remove_workers_from_model("m", &HashSet::from(["w2".to_string()]));
    // A model with no map is left without one.
    store.remove_workers_from_model("o", &HashSet::from(["w3".to_string()]));
    assert!(store.get("o").is_none());
    assert_eq!(held("m").unwrap(), ["w3"]);
    assert_eq!(held("n").unwrap(), ["w2", "w3"]);

    // A key that loses its last holder leaves with it.
    store.remove_worker("w3");
    assert_eq!(held("m"), None);
    assert!(store.get("m").unwrap().is_empty());
}

/// A write drops the holders past their lifetime at its own key, with
/// no read between. A holder at its whole lifetime stays beside the
/// writer, and one past it by a nanosecond leaves.
#[test]
fn a_write_drops_the_holders_past_their_lifetime() {
    let store = ModelPlacements::new();
    let tokens: Vec<u32> = (0..16).collect();
    let start = Instant::now();
    store.record("m", NONE, &tokens, &[16], "w1", start, TTL);
    // The map itself, which no read pruned.
    let held = || {
        let map = store.get("m").unwrap();
        let holders = map.get(&(16, hash_token_head(NONE, &tokens))).unwrap();
        let names = holders.iter().map(|h| h.worker_url.clone());
        names.collect::<Vec<_>>()
    };
    store.record("m", NONE, &tokens, &[16], "w2", start + TTL, TTL);
    assert_eq!(held(), ["w1", "w2"]);
    let late = start + TTL + Duration::from_nanos(1);
    store.record("m", NONE, &tokens, &[16], "w3", late, TTL);
    assert_eq!(held(), ["w2", "w3"]);
}

/// A sweep keeps a holder at its whole lifetime and drops it past it,
/// with no read between the write and either sweep. It hands its caller
/// every model with the keys its map keeps, and returns their sum.
#[test]
fn a_sweep_keeps_a_holder_at_its_whole_lifetime_and_counts_the_keys() {
    let store = ModelPlacements::new();
    let tokens: Vec<u32> = (0..32).collect();
    let start = Instant::now();
    store.record("m", NONE, &tokens, &[16, 32], "w1", start, TTL);
    store.record("n", NONE, &tokens, &[16], "w1", start, TTL);
    let swept = |at: Instant| {
        let mut counts = Vec::new();
        let kept = store.sweep(TTL, at, |model, keys| {
            counts.push((model.to_string(), keys));
        });
        counts.sort();
        (kept, counts)
    };
    let both = |m: usize, n: usize| vec![("m".to_string(), m), ("n".to_string(), n)];
    assert_eq!(swept(start + TTL), (3, both(2, 1)));
    let past = start + TTL + Duration::from_nanos(1);
    assert_eq!(swept(past), (0, both(0, 0)));
}

/// A batch removal takes every worker of the batch out of the model's
/// map.
#[test]
fn a_batch_removal_takes_every_worker_of_the_batch() {
    let store = ModelPlacements::new();
    let tokens: Vec<u32> = (0..16).collect();
    let now = Instant::now();
    for worker in ["w1", "w2", "w3"] {
        store.record("m", NONE, &tokens, &[16], worker, now, TTL);
    }
    let batch = HashSet::from(["w1".to_string(), "w2".to_string()]);
    store.remove_workers_from_model("m", &batch);
    assert_eq!(live(&store, &tokens, now).unwrap(), ["w3"]);
}

/// Three holders written in turn at one instant, and no eviction before:
/// a fourth evicts the first of them.
#[test]
fn a_fourth_holder_of_one_instant_evicts_the_first_written() {
    let store = ModelPlacements::new();
    let tokens: Vec<u32> = (0..16).collect();
    let now = Instant::now();
    for worker in ["w1", "w2", "w3", "w4"] {
        store.record("m", NONE, &tokens, &[16], worker, now, TTL);
    }
    let mut held = live(&store, &tokens, now).unwrap();
    held.sort();
    assert_eq!(held, ["w2", "w3", "w4"]);
}

#[test]
fn a_head_hashes_under_its_partitions_marker() {
    let head: Vec<u32> = (0..16).collect();
    let plain = hash_token_head(NONE, &head);
    assert_eq!(
        plain,
        xxhash_rust::xxh3::xxh3_64(bytemuck::cast_slice(&head))
    );
    let (one, other) = ([0x8000_0001, 0x8000_0002], [0x8000_0001, 0x8000_0003]);
    // A partitioned head hashes as one run: its marker's two ids, then
    // the head.
    let run: Vec<u32> = one.iter().chain(&head).copied().collect();
    assert_eq!(
        hash_token_head(Some(one), &head),
        xxhash_rust::xxh3::xxh3_64(bytemuck::cast_slice(&run))
    );
    assert_ne!(hash_token_head(Some(one), &head), plain);
    assert_ne!(
        hash_token_head(Some(one), &head),
        hash_token_head(Some(other), &head)
    );
}
