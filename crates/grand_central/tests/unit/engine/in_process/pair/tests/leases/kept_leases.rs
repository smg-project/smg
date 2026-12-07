//! Which pair holds a lease: one of which nothing is owed holds none, one
//! that states a later decode keeps its own, one the session table is told
//! nothing of holds none, a keyless pair keeps its own where a stage or a
//! count takes its word, and a keyed pair whichever side its rule covers.

use super::*;

/// [`hearing`]'s document with its decode side picking through the
/// built-in stage that stage picks as, which takes no word. No stage of
/// the document takes a word of a lease, it counts no send and it keeps
/// no table of sessions.
fn deaf() -> (AppliedSpec, Arc<Mutex<Vec<Word>>>) {
    let mut document =
        PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets");
    document.generation = 3;
    let decode = document.profiles.get_mut("decode");
    decode.expect("the decode profile").pick = "best".into();
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    (spec, Arc::default())
}

/// A pair's first pick takes a lease only where a word of it reaches
/// somebody. Two engines pick alike, one through a stage that takes
/// every word of a lease and one under a document that takes none: call
/// by call both name the same two workers. The first issues a lease a
/// call. The second issues none, takes no id, states no decode session
/// and tells nobody. A document one of whose stages takes one word of a
/// lease, whichever it is, keeps the pair's lease. Before, every pair's
/// first pick took an id and a lease.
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

/// A pair that states a later decode keeps its lease under a document
/// that takes no word of one: its decode stands chosen in its guard, and
/// the engine decides it again under the held decision.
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
    // The decode the first pick named stops being ready behind it.
    host.decodes[chosen].set_status(WorkerStatus::NotReady);
    let call = now + Duration::from_millis(1);
    let again = *guard.decide_decode_under(&asks, call).expect("a decision");
    assert_eq!(host.picked(&again), (0, 1 - chosen));
    assert!(!guard.decode_chosen(), "the call's pick issued the side");
    drop(guard);
    assert_eq!((host.engine.faults(), host.engine.unheard()), (0, 0));
}

/// Under the `manual` presets and the stock sessions rule the session
/// table alone takes a word of a lease. A pair that states no session key
/// is one the table has no word for: it holds no lease, takes no id and
/// states no decode session, as a single request with no key holds none.
/// A pair that states a key is claimed by the table and keeps its lease,
/// and so does a pair with no key whose decode is decided later.
#[test]
fn a_pair_the_session_table_is_told_nothing_of_holds_no_lease() {
    let pair = PolicySpec::pair_presets("manual", "manual");
    let mut document = pair.expect("the pair presets");
    let stock = PolicySpec::preset("manual").expect("a built-in preset");
    document.bindings[0]
        .sessions
        .clone_from(&stock.bindings[0].sessions);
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

/// A stage or a count of sends that takes a word of a lease takes it of
/// every pair, keyed or not. Under such a document a pair that states no
/// session key holds its lease and takes its id, as it did: the session
/// table's word is asked of no pair there.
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

/// A pair that states a session key keeps its lease whichever side its
/// sessions rule covers. Under a rule that covers the decode side alone
/// the table claims the decode's key and has no word for the prefill.
/// Under one that covers the prefill side alone it is the other way
/// round. The same pair with no key holds no lease under either rule.
#[test]
fn a_keyed_pair_keeps_its_lease_whichever_side_its_rule_covers() {
    use crate::document::spec::Assignment;

    for covered in ["prefill", "decode"] {
        let pair = PolicySpec::pair_presets("random", "random");
        let mut document = pair.expect("the pair presets");
        let manual = PolicySpec::preset("manual").expect("a built-in preset");
        document.view.headers.clone_from(&manual.view.headers);
        let mut rule = manual.bindings[0].sessions.clone().expect("its rule");
        (rule.assignment, rule.inflight_cap) = (Assignment::Delegate, u16::MAX);
        rule.sides = Some(vec![covered.to_owned()]);
        document.bindings[0].sessions = Some(rule);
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
