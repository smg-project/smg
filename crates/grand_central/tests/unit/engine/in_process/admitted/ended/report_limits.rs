use std::sync::atomic::Ordering;

use super::*;
use crate::document::spec::{Override, ShadowSpec};

fn unqueued(document: PolicySpec, load_limits: Value) -> PolicySpec {
    let mut document = admitting(document, 1, load_limits);
    let admission = document.admissions.get_mut("batch");
    admission.expect("the admission").scheduler = None;
    document
}

fn reports_alone() -> Value {
    json!({ "single": [{ "limit": 100, "metrics": [{ "name": "load.queued" }] }] })
}

/// `document` with the profiles and the bindings of `other`, which are asked first.
fn behind(other: PolicySpec, mut document: PolicySpec) -> PolicySpec {
    document.profiles.extend(other.profiles);
    document.bindings.splice(0..0, other.bindings);
    document
}

/// `document` with one more profile, of the preset `name`, which no binding names yet.
fn with_profile(name: &str, mut document: PolicySpec) -> PolicySpec {
    document.profiles.extend(stock(name).profiles);
    document
}

fn charging_tokens(mut document: PolicySpec) -> PolicySpec {
    let tokens = json!([{ "by": "admission", "tokens_per_minute": 600 }]);
    let admission = document.admissions.get_mut("batch");
    admission.expect("the admission").rate_limits =
        serde_json::from_value(tokens).expect("a rate limit");
    document
}

#[test]
fn a_draw_of_two_under_report_limits_alone_takes_no_lease_and_ends_no_send() {
    let two = || stock("power_of_two");
    let drawn = || unqueued(two(), reports_alone());
    let mut least = stock("least_load");
    "other".clone_into(&mut least.bindings[0].matcher.model);
    let pairs = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("presets");
    let mut uncached = drawn();
    let profile = uncached.profiles.get_mut("power_of_two");
    let credit = json!([
        { "prefix-affinity": { "spill": { "uncached_credit": true } } },
        { "least-load": { "mean_prefill_tokens": 100 } },
    ]);
    profile.expect("the preset's profile").score = serde_json::from_value(credit).expect("scores");
    let mut sampled = drawn();
    sampled.explain.sample = 1;
    let mut sessions = drawn();
    let rule = serde_json::from_value(json!({})).expect("a sessions rule");
    sessions.set_rule(0, Some(rule));
    let mut canary = with_profile("least_load", drawn());
    let share = json!({ "profile": "least_load", "percent": 1 });
    canary.bindings[0].canary = serde_json::from_value(share).expect("a canary");
    let mut named = with_profile("least_load", drawn());
    named.bindings[0].profile_override = Override::Allowed;
    let shadowed = |name: &str, mut document: PolicySpec| {
        document.bindings[0].compare = Some(ShadowSpec::Profile(name.into()));
        document
    };
    let mut twin = drawn();
    let profile = twin.profiles["power_of_two"].clone();
    twin.profiles.insert("twin".to_owned(), profile);
    let cases = [
        ("report limits alone", drawn(), true),
        ("no load limit", stock("least_load"), true),
        ("a count of uncached tokens", uncached, true),
        ("a `sent.` limit", unqueued(two(), sends_alone(100)), false),
        (
            "another policy",
            unqueued(stock("least_load"), reports_alone()),
            false,
        ),
        ("another policy beside", behind(least, drawn()), false),
        ("a pair beside", behind(pairs, drawn()), false),
        ("a sampled decision", sampled, false),
        ("a sessions rule", sessions, false),
        ("a canary of another policy", canary, false),
        ("an override to another policy", named, false),
        (
            "a shadow of another policy",
            shadowed("least_load", with_profile("least_load", drawn())),
            false,
        ),
        ("a shadow that draws two", shadowed("twin", twin), false),
        ("a charge of tokens", charging_tokens(drawn()), false),
    ];
    let catalog = StageRegistry::builtin().naming_profiles();
    for (what, document, unleased) in cases {
        let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
        let engine = InProcess::new(applied.expect("the document validates"));
        let engine: &'static InProcess = Box::leak(Box::new(engine));
        let words = engine.loaded().document;
        let ends = words.spec.engine().ends_sends();
        let told = (
            words.owes_sends_alone,
            ends,
            words.takes(EventKind::Completed),
        );
        assert_eq!(told, (unleased, !unleased, !unleased), "{what}");
        let members = PublishedList::new(pool(2));
        let placed = decided(engine, &members);
        assert_eq!(placed.leased(), !unleased, "{what}");
        assert!(placed.owes_events(), "{what}: its send is owed");
    }
}

#[test]
fn a_draw_of_two_that_keeps_its_lease_is_counted_by_a_first_sent_limit() {
    let drawn = || unqueued(stock("power_of_two"), reports_alone());
    let mut shadowed = drawn();
    let twin = shadowed.profiles["power_of_two"].clone();
    shadowed.profiles.insert("twin".to_owned(), twin);
    shadowed.bindings[0].compare = Some(ShadowSpec::Profile("twin".into()));
    let cases = [
        ("a shadow", shadowed),
        ("a charge of tokens", charging_tokens(drawn())),
    ];
    for (what, document) in cases {
        let engine = hosted(&document);
        let members = PublishedList::new(pool(2));
        let running = sent(engine, &members, 0);
        let limited = applied(&admitting(stock("power_of_two"), 2, sends_alone(100)));
        engine.apply(limited).expect("a later number");
        asked(engine, &members);
        let used = || {
            swept(engine);
            load_limits_of(engine)[0].0
        };
        assert_eq!(used(), 1.0, "{what}: it runs at the push");
        drop(running);
        assert_eq!(used(), 0.0, "{what}: and its end is told");
    }
}

#[test]
fn a_first_sent_limit_pushed_over_report_limits_counts_draws_of_two_from_zero() {
    let engine = hosted(&unqueued(stock("power_of_two"), reports_alone()));
    let members = PublishedList::new(pool(2));
    let credited = || {
        let document = engine.loaded().document;
        let count = &document.spec.engine().sent_credits[0];
        let held = count.credits().tally.load();
        let ids = held.keys().map(|&(id, _)| count.credits().held(id));
        ids.sum::<usize>()
    };
    let used = || {
        swept(engine);
        load_limits_of(engine)[0].0
    };
    let before = sent(engine, &members, 0);
    assert_eq!(credited(), 1, "the scorer reads the send");
    let mut across = decided(engine, &members);
    let limited = applied(&admitting(stock("power_of_two"), 2, sends_alone(100)));
    engine.apply(limited).expect("a later number");
    asked(engine, &members);
    assert_eq!(
        used(),
        0.0,
        "a request in flight at the push is not counted"
    );
    across.sent(Side::Single);
    let behind = sent(engine, &members, 0);
    assert_eq!(used(), 2.0, "each send behind the push is");
    drop(before);
    assert_eq!(used(), 2.0, "the end of the uncounted one takes nothing");
    drop(across);
    assert_eq!(used(), 1.0);
    drop(behind);
    assert_eq!(used(), 0.0);
}

#[test]
fn a_send_that_ends_under_report_limits_is_not_stranded_under_the_next_sent_limit() {
    let limited = |number| admitting(stock("power_of_two"), number, sends_alone(100));
    let engine = hosted(&limited(1));
    let members = PublishedList::new(pool(2));
    let counted = sent(engine, &members, 0);
    assert_eq!(load_limits_of(engine)[0].0, 1.0);
    let mut reports = unqueued(stock("power_of_two"), reports_alone());
    reports.generation = 2;
    engine.apply(applied(&reports)).expect("a later number");
    asked(engine, &members);
    drop(counted);
    drop(sent(engine, &members, 0));
    engine.apply(applied(&limited(3))).expect("a later number");
    asked(engine, &members);
    swept(engine);
    assert_eq!(load_limits_of(engine)[0].0, 0.0, "neither send stands");
}

#[test]
fn a_send_told_to_the_document_a_first_sent_limit_replaces_holds_no_slot() {
    let two = || stock("power_of_two");
    let mut plain = two();
    plain.generation = 1;
    let cases = [
        ("no load limit", plain),
        ("report limits", unqueued(two(), reports_alone())),
    ];
    for (what, before) in cases {
        let engine = hosted(&before);
        let members = PublishedList::new(pool(2));
        let mut late = decided(engine, &members);
        let standing = engine.applied.load(Ordering::Acquire);
        let limited = applied(&admitting(two(), 2, sends_alone(100)));
        engine.apply(limited).expect("a later number");
        // Between the push's two stores this thread still reads the document it kept.
        let number = engine.applied.swap(standing, Ordering::Release);
        assert_eq!(engine.in_force().spec.generation(), 1, "{what}");
        late.sent(Side::Single);
        engine.applied.store(number, Ordering::Release);
        asked(engine, &members);
        let used = || {
            swept(engine);
            load_limits_of(engine)[0].0
        };
        assert_eq!(used(), 0.0, "{what}: it is in flight at the push");
        drop(late);
        assert_eq!(used(), 0.0, "{what}: its end takes nothing");
    }
}

#[test]
fn a_draw_of_two_under_report_limits_leaves_out_a_worker_over_one() {
    let engine = hosted(&unqueued(stock("power_of_two"), reports_alone()));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    let over = list[0].url();
    reported_each(engine, &list, |worker| {
        i32::from(worker.url() == over) * 150
    });
    for _ in 0..16 {
        assert_eq!(decided(engine, &members).worker.url(), list[1].url());
    }
}
