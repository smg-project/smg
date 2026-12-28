use super::*;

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
    ];
    for (what, document, unleased) in cases {
        let engine = hosted(&document);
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
fn a_draw_of_two_under_report_limits_keeps_a_lease_for_the_tokens_it_is_charged() {
    let mut document = unqueued(stock("power_of_two"), reports_alone());
    let tokens = json!([{ "by": "admission", "tokens_per_minute": 600 }]);
    let admission = document.admissions.get_mut("batch");
    admission.expect("the admission").rate_limits =
        serde_json::from_value(tokens).expect("a rate limit");
    let engine = hosted(&document);
    assert!(!engine.loaded().document.spec.engine().ends_sends());
    let members = PublishedList::new(pool(2));
    assert!(
        decided(engine, &members).leased(),
        "its end corrects the charge"
    );
}

#[test]
fn a_first_sent_limit_pushed_over_report_limits_counts_draws_of_two_from_zero() {
    let engine = hosted(&unqueued(stock("power_of_two"), reports_alone()));
    let members = PublishedList::new(pool(2));
    let used = || {
        swept(engine);
        load_limits_of(engine)[0].0
    };
    let before = sent(engine, &members, 0);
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
