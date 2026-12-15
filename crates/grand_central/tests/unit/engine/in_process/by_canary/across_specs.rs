//! The cases of a canary's share across a change of spec: on one engine
//! that takes a new generation while it decides, and on two engines that
//! stand for two gateways holding different generations.

use super::*;

/// The `generation`th document of [`document`], put in force on `engine`.
fn put(engine: &InProcess, percent: u8, rest: &str, generation: u64) {
    let mut next = document(percent, rest);
    next.generation = generation;
    let next = AppliedSpec::validate(&next).expect("the document validates");
    engine.apply(next).expect("a number above the standing one");
}

/// The profile that decides each of `keys` on `engine`.
fn sides(engine: &InProcess, members: &PublishedList, keys: &[String]) -> Vec<Option<u16>> {
    let under = |(seed, key): (u64, &String)| {
        let request = stated(seed, Some(key.as_str()));
        whole(engine, members, request).trace().made_under()
    };
    (0..).zip(keys).map(under).collect()
}

fn keys() -> Vec<String> {
    (0..500).map(|at| format!("session-{at}")).collect()
}

/// A share lowered on a running engine only moves keys back: no key the
/// live profile decided under thirty is the canary's under ten.
#[test]
fn a_lowered_share_on_a_running_engine_only_moves_keys_back() {
    let engine = engine(30, "");
    let members = PublishedList::new(list());
    let keys = keys();
    let before = sides(&engine, &members, &keys);
    put(&engine, 10, "", 2);
    let after = sides(&engine, &members, &keys);
    for (at, (was, is)) in before.iter().zip(&after).enumerate() {
        assert!(*is != Some(NEXT) || *was == Some(NEXT), "key {at}");
    }
    let moved = before.iter().zip(&after).filter(|(was, is)| was != is);
    assert!(moved.count() > 0, "a lowered share moves some key back");
}

/// Under one share a key is decided by one profile whatever generation
/// runs: on the engine that took the next generation, and on a second
/// engine that started under it.
#[test]
fn a_key_keeps_its_side_on_every_gateway_across_generations_of_one_share() {
    let (running, started) = (engine(20, ""), engine(20, ""));
    let members = PublishedList::new(list());
    let keys = keys();
    let before = sides(&running, &members, &keys);
    put(&running, 20, "", 2);
    put(&started, 20, "", 5);
    assert_eq!(sides(&running, &members, &keys), before);
    assert_eq!(sides(&started, &members, &keys), before);
    assert!(before.contains(&Some(NEXT)) && before.contains(&Some(LIVE)));
}

/// A key the canary pinned follows its pin once a lowered share hands it
/// to the binding's own profile: the session table outlives the spec.
#[test]
fn a_pinned_key_follows_its_pin_once_a_lowered_share_hands_it_back() {
    let rule = r#", "sessions": "sticky""#;
    let engine = engine(100, rule);
    let list = list();
    let members = PublishedList::new(Arc::clone(&list));
    let key = (0..)
        .map(|at| format!("session-{at}"))
        .find(|key| !drawn(Identity::plain(key).hash, 1))
        .expect("a key the live profile takes at one in a hundred");
    let sent = |seed: u64| served(&engine, &members, stated(seed, Some(&key)));
    assert_eq!(sent(1), (Some(NEXT), IDLE));
    put(&engine, 1, rule, 2);
    (0..50).for_each(|_| list[IDLE as usize].increment_load());
    for seed in 2..8 {
        assert_eq!(sent(seed), (Some(LIVE), IDLE), "seed {seed}");
    }
}
