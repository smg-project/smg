//! If a stage or send count consumes even one kind of lease event, every pair needs a lease.
//! A later decode also requires a lease so the guard can hold the first decision.

use super::*;

/// Picks like `hearing` with no lease listener, send count or session table.
fn deaf() -> (AppliedSpec, Arc<Mutex<Vec<Word>>>) {
    let mut document =
        PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets");
    document.generation = 3;
    let decode = document.profiles.get_mut("decode");
    decode.expect("the decode profile").pick = "best".into();
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    (spec, Arc::default())
}

#[test]
fn a_pair_of_which_nothing_is_owed_holds_no_lease_and_takes_no_id() {
    let (hears, deaf) = (Host::of(2, 2), Host::under(deaf(), 2, 2));
    let ids = |host: &Host| host.engine.leases.0.load(Ordering::Relaxed);
    let before = (ids(&hears), ids(&deaf));
    let classes = every(2, 2);
    let now = Instant::now();
    for _ in 0..4 {
        let owed = leased(&hears, &hears.asks(&classes, false), now);
        let plain = leased(&deaf, &deaf.asks(&classes, false), now);
        let same = hears.picked(&owed.decision);
        assert_eq!(same, deaf.picked(&plain.decision), "no pick changes");
        assert!(owed.lease.is_some(), "a stage takes its words");
        assert!(plain.lease.is_none(), "nobody takes a word of it");
        assert_eq!(plain.decode_session, Session::NONE);
    }
    assert_eq!((ids(&hears) - before.0, ids(&deaf) - before.1), (4, 0));
    assert_eq!(hears.words().len(), 8, "each side's issue");
    assert_eq!((deaf.engine.faults(), deaf.engine.unheard()), (0, 0));

    for kind in [
        EventKind::Issued,
        EventKind::Dispatched,
        EventKind::Completed,
        EventKind::Released,
    ] {
        let host = Host::under(hearing_only(kind), 1, 1);
        let classes = every(1, 1);
        let kept = leased(&host, &host.asks(&classes, false), now);
        assert!(kept.lease.is_some(), "a stage takes {kind:?}");
    }
}

#[test]
fn a_pair_that_states_a_later_decode_keeps_its_lease_where_no_word_is_taken() {
    let host = Host::under(deaf(), 1, 2);
    let classes = every(1, 2);
    let (asks, now) = (host.asks(&classes, true), Instant::now());
    let before = host.engine.leases.0.load(Ordering::Relaxed);
    let mut guard = DecisionGuard::decide_under(&host.engine, GatewayId::LOCAL, &asks, now)
        .expect("a decision");
    assert!(guard.lease().is_some(), "held for the decode decided later");
    assert!(guard.decode_chosen());
    assert_eq!(host.engine.leases.0.load(Ordering::Relaxed) - before, 1);
    let chosen = host.picked(guard.decision()).1;
    guard.dispatched(now);
    host.decodes[chosen].set_status(WorkerStatus::NotReady);
    let call = now + Duration::from_millis(1);
    let again = *guard.decide_decode_under(&asks, call).expect("a decision");
    assert_eq!(host.picked(&again), (0, 1 - chosen));
    assert!(!guard.decode_chosen(), "the call's pick issued the side");
    drop(guard);
    assert_eq!((host.engine.faults(), host.engine.unheard()), (0, 0));
}

/// With `manual` and the stock rule, only the session table listens, and only for keyed pairs.
#[test]
fn a_pair_the_session_table_is_told_nothing_of_holds_no_lease() {
    let pair = PolicySpec::pair_presets("manual", "manual");
    let mut document = pair.expect("the pair presets");
    let stock = PolicySpec::preset("manual").expect("a built-in preset");
    document.set_rule(0, stock.rule(0).cloned());
    let host = host_of(document, 2, 2);
    let ids = || host.engine.leases.0.load(Ordering::Relaxed);
    let classes = every(2, 2);
    let (now, before) = (Instant::now(), ids());
    for seed in 0..4 {
        let asks = host.asks_by(&classes, (seed, false), None);
        let plain = leased(&host, &asks, now);
        assert!(plain.decision.pick().is_some(), "a pair is picked");
        assert!(plain.lease.is_none(), "the table has no word for it");
        assert_eq!(plain.decode_session, Session::NONE);
    }
    assert_eq!(ids() - before, 0, "no id is taken");
    let keyed = leased(&host, &host.asks(&classes, false), now);
    assert!(keyed.lease.is_some(), "the table claimed its key");
    let later = leased(&host, &host.asks_by(&classes, (4, true), None), now);
    assert!(later.lease.is_some(), "held for the decode decided later");
    assert_eq!(ids() - before, 2, "an id a lease");
    assert_eq!((host.engine.faults(), host.engine.unheard()), (0, 0));
}

/// When a stage or count needs the lease, the engine skips the session table's lease check.
#[test]
fn a_keyless_pair_keeps_its_lease_where_a_stage_or_a_count_takes_its_word() {
    let counting = PolicySpec::pair_presets("least_load", "least_load");
    let counting = host_of(counting.expect("the pair presets"), 2, 2);
    for (host, hears) in [(Host::of(2, 2), "a stage"), (counting, "a count")] {
        let ids = || host.engine.leases.0.load(Ordering::Relaxed);
        let (classes, now, before) = (every(2, 2), Instant::now(), ids());
        let asks = host.asks_by(&classes, (1, false), None);
        let plain = leased(&host, &asks, now);
        assert!(plain.decision.pick().is_some(), "{hears}: a pair is picked");
        assert!(plain.lease.is_some(), "{hears}: it hears of every pair");
        assert_eq!(ids() - before, 1, "{hears}: an id a lease");
    }
}

/// The table claims only the covered side's key, which suffices for the pair.
#[test]
fn a_keyed_pair_keeps_its_lease_whichever_side_its_rule_covers() {
    use crate::document::spec::Assignment;

    for covered in ["prefill", "decode"] {
        let pair = PolicySpec::pair_presets("random", "random");
        let mut document = pair.expect("the pair presets");
        let manual = PolicySpec::preset("manual").expect("a built-in preset");
        document.view.headers.clone_from(&manual.view.headers);
        let mut rule = manual.rule(0).cloned().expect("its rule");
        (rule.assignment, rule.inflight_cap) = (Assignment::Delegate, u16::MAX);
        rule.sides = Some(vec![covered.to_owned()]);
        document.set_rule(0, Some(rule));
        let (host, classes) = (host_of(document, 2, 2), every(2, 2));
        let now = Instant::now();
        let keyed = leased(&host, &host.asks(&classes, false), now);
        let pick = keyed.decision.pick().expect("a pair is picked");
        let decode = pick.targets.first().and_then(|first| first.pair);
        let decode = decode.expect("a pair").decode_verdict;
        let told = (
            pick.session_verdict != SessionVerdict::None,
            decode != DecodeVerdict::NONE,
        );
        let covers = (covered == "prefill", covered == "decode");
        assert_eq!(told, covers, "{covered}: the side the rule covers");
        assert!(keyed.lease.is_some(), "{covered}: a key, a lease");
        let asks = host.asks_by(&classes, (1, false), None);
        let plain = leased(&host, &asks, now);
        assert!(plain.lease.is_none(), "{covered}: no key, no lease");
    }
}
