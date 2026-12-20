use super::*;

fn at_generation(percent: u8, rest: &str, generation: u64) -> AppliedSpec {
    let mut next = document(percent, rest);
    next.generation = generation;
    AppliedSpec::validate(&next).expect("the document validates")
}

fn put(engine: &InProcess, percent: u8, rest: &str, generation: u64) {
    let next = at_generation(percent, rest, generation);
    engine.apply(next).expect("a number above the standing one");
}

fn sides(
    engine: &InProcess,
    members: &PublishedList,
    keys: &[String],
    first_seed: u64,
) -> Vec<Option<u16>> {
    let under = |(seed, key): (u64, &String)| {
        let decision = whole(engine, members, stated(seed, Some(key.as_str())));
        decision.pick().expect("a pick");
        decision.trace().made_under()
    };
    (first_seed..).zip(keys).map(under).collect()
}

fn standing(engine: &InProcess, members: &PublishedList) -> u64 {
    whole(engine, members, stated(0, None)).trace().generation
}

fn keys() -> Vec<String> {
    (0..500).map(|at| format!("session-{at}")).collect()
}

#[test]
fn a_lowered_share_on_a_running_engine_only_moves_keys_back() {
    let engine = engine(30, "");
    let members = PublishedList::new(list());
    let keys = keys();
    let before = sides(&engine, &members, &keys, 0);
    put(&engine, 10, "", 2);
    let after = sides(&engine, &members, &keys, 0);
    for (key, (was, is)) in keys.iter().zip(before.iter().zip(&after)) {
        let side = |share| {
            Some(if drawn(Identity::plain(key).hash, share) {
                NEXT
            } else {
                LIVE
            })
        };
        assert_eq!(*was, side(30), "{key} under thirty");
        assert_eq!(*is, side(10), "{key} under ten");
    }
    let moved = before.iter().zip(&after).filter(|(was, is)| was != is);
    assert!(moved.count() > 0, "a lowered share moves some key back");
    assert!(after.contains(&Some(NEXT)), "the canary keeps some keys");
}

#[test]
fn a_key_keeps_its_side_on_every_gateway_across_generations_of_one_share() {
    let running = engine(20, "");
    let started = InProcess::new(at_generation(20, "", 5));
    let members = PublishedList::new(list());
    let keys = keys();
    let before = sides(&running, &members, &keys, 0);
    put(&running, 20, "", 2);
    assert_eq!(standing(&running, &members), 2);
    assert_eq!(standing(&started, &members), 5);
    assert_eq!(sides(&running, &members, &keys, 0), before);
    assert_eq!(sides(&started, &members, &keys, 10_000), before);
    assert!(before.contains(&Some(NEXT)) && before.contains(&Some(LIVE)));
}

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
