//! A rate limit: its scopes, words, bounds and burst, its budget for each kind of token, and what
//! its host must count for it.

use serde_json::json;

use super::*;

#[cfg(feature = "in-process")]
#[test]
fn shared_true_keeps_one_budget_for_every_tenant() {
    use crate::engine::{framework::limits::judge, Engine};

    let host = StageRegistry::builtin().stating_tenants();
    let build = |key: &str, value: Value| {
        let limit = json!({ key: value, "requests_per_minute": 1, "mode": "enforce" });
        let document = holding(json!({ "rate_limits": [limit] }));
        document.validate_in(&host, &[]).expect("a valid limit")
    };
    let refused = |engine: &Engine, tenant| {
        let admitted = engine.admitted().expect("an active admission");
        let (limits, enforces, _) = admitted.limited_of(0).expect("the binding's limits");
        judge(limits, enforces, tenant, 0, 0, |_| ()).is_some()
    };
    for (by, shared) in [("admission", true), ("tenant", false)] {
        let before = build("by", json!(by));
        assert!(!refused(&before, 1));
        let after = build("shared", json!(shared));
        after.succeed(&before);
        assert_eq!(after.asks_of_callers(), (!shared, false));
        assert!(refused(&after, 1));
        assert_eq!(refused(&after, 2), shared);
        assert_eq!(refused(&after, 0), shared);

        let changed = build("shared", json!(!shared));
        changed.succeed(&after);
        assert!(!refused(&changed, 1));
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_shared_limit_charges_cached_and_uncached_estimates_across_tenants() {
    use crate::engine::framework::limits::{judge_estimated, Held};

    let document = holding(json!({ "rate_limits": [{
        "shared": true, "mode": "enforce",
        "uncached_tokens_per_minute": 6, "cached_tokens_per_minute": 5
    }] }));
    let engine = document.validate().expect("a shared limit needs no tenant");
    let admitted = engine.admitted().expect("an active admission");
    assert!(admitted.takes_estimates());
    let (limits, _, _) = admitted.limited_of(0).expect("the binding's limits");
    let charge = |tenant, tokens, cached| {
        judge_estimated(limits, tenant, Held::of(tokens, cached), 0, |_| ())
    };
    assert_eq!(charge(1, 10, 4), Ok(1));
    assert!(charge(2, 1, 0).is_err(), "no uncached tokens remain");
    assert_eq!(charge(2, 1, 1), Ok(1), "one cached token remains");
    assert!(charge(3, 1, 1).is_err(), "no cached tokens remain");
}

#[test]
fn a_limit_refuses_two_scope_keys() {
    let read = serde_yaml::from_str::<AdmissionRateLimit>;
    let conflict = "cannot set both `shared` and `by`";
    for keys in [
        "shared: false\nby: tenant",
        "by: admission\nshared: true",
        "shared: true\nby: tenant",
        "by: admission\nshared: false",
    ] {
        let error = read(keys).expect_err("two scope keys").to_string();
        assert!(error.contains(conflict), "{keys} gave {error}");
    }
    for key in [
        "shared: false\nshared: true",
        "by: tenant\nby: admission",
        "shared: 1",
        "shared: admission",
        "shared: 'true'",
        "shared: null",
        "by: true",
        "by: null",
    ] {
        assert!(read(key).is_err(), "{key}");
    }
}

#[test]
fn a_limit_states_four_words_and_is_written_back_as_written() {
    let limits = json!([
        { "requests_per_minute": 600, "tokens_per_minute": 2_000_000, "mode": "enforce" },
        { "shared": true, "tokens_per_minute": 30_000_000 }
    ]);
    let both = listing(admission(json!({ "rate_limits": limits })));
    assert!(both.validate().is_ok());
    let alone = listing(json!({ "rate_limits": limits }));
    assert!(alone.validate().is_ok());
    let held = &alone.admissions["held"];
    assert!(held.load_limits.is_empty() && held.scheduler.is_none());
    assert_eq!(held.rate_limits.len(), 2);
    let (by_tenant, by_admission) = (&held.rate_limits[0], &held.rate_limits[1]);
    assert_eq!(by_tenant.by, RateLimitBy::Tenant);
    assert_eq!(by_tenant.requests_per_minute, Some(600));
    assert_eq!(by_tenant.tokens_per_minute, Some(2_000_000));
    assert_eq!(by_tenant.mode, AdmissionMode::Enforce);
    assert_eq!(by_admission.by, RateLimitBy::Admission);
    assert_eq!(by_admission.requests_per_minute, None);
    assert_eq!(by_admission.mode, AdmissionMode::CountOnly);
    let back = serde_json::to_value(held).expect("JSON");
    assert_eq!(back, json!({ "rate_limits": limits }));
    let written = json!({ "rate_limits": [
        { "by": "tenant", "requests_per_minute": 600, "tokens_per_minute": 2_000_000, "mode": "enforce" },
        { "by": "admission", "tokens_per_minute": 30_000_000, "mode": "count-only" }
    ]});
    let legacy = &listing(written).admissions["held"];
    assert_eq!(legacy, held);
    assert_eq!(serde_json::to_value(legacy).expect("JSON"), back);
    // A word no limit has is refused where the document is read.
    let unknown = json!({ "rate_limits": [{ "requests_per_minute": 1, "per": "tenant" }] });
    assert!(serde_json::from_value::<Admission>(unknown).is_err());
}

/// Each bound of a limit is the validator's: a fifth limit is refused at
/// the list, a limit with no amount at its place, and an amount of zero at
/// its own path. The largest amount is taken, and one above it is refused
/// where the document is read.
#[test]
fn each_bound_of_a_limit_is_held_at_its_path() {
    let limit = |written: Value| listing(json!({ "rate_limits": [written] }));
    let one = json!({ "by": "admission", "requests_per_minute": 1 });
    let four = listing(json!({ "rate_limits": vec![one.clone(); 4] }));
    assert!(four.validate().is_ok());
    let five = listing(json!({ "rate_limits": vec![one; 5] }));
    assert_eq!(
        refused_field(&five),
        bad("admissions.held.rate_limits", "5 rate limits")
    );
    for empty in [json!({}), json!({ "by": "admission", "mode": "enforce" })] {
        let told = bad("admissions.held.rate_limits[0]", "no amount");
        assert_eq!(refused_field(&limit(empty.clone())), told, "{empty}");
    }
    for amount in ["requests_per_minute", "tokens_per_minute"] {
        let zero = limit(json!({ "by": "admission", amount: 0 }));
        let path = format!("admissions.held.rate_limits[0].{amount}");
        assert_eq!(refused_field(&zero), bad(&path, "0"), "{amount}");
        let most = limit(json!({ "by": "admission", amount: u32::MAX }));
        assert!(most.validate().is_ok(), "{amount}");
        let over = json!({ "rate_limits": [{ amount: u64::from(u32::MAX) + 1 }] });
        assert!(
            serde_json::from_value::<Admission>(over).is_err(),
            "{amount}"
        );
    }
    // The second limit's fault is named at its own place.
    let second = listing(json!({ "rate_limits": [
        { "by": "admission", "tokens_per_minute": 1 },
        { "by": "admission", "tokens_per_minute": 0 }
    ]}));
    let told = bad("admissions.held.rate_limits[1].tokens_per_minute", "0");
    assert_eq!(refused_field(&second), told);
}

/// Omitting the 60-second default preserves the digest across both scope spellings.
#[test]
fn a_limits_seconds_of_burst_are_held_from_one_to_sixty_at_their_path() {
    // No binding names the admission: the word's shape is checked in every
    // build, also in one that runs no limit.
    let stating =
        |seconds: Value| json!({ "shared": true, "requests_per_minute": 600, "burst_s": seconds });
    let limit = |written: Value| listing(json!({ "rate_limits": [written] }));
    let none = limit(json!({ "by": "admission", "requests_per_minute": 600 }));
    assert!(none.validate().is_ok());
    let unstated = &none.admissions["held"].rate_limits[0];
    assert_eq!(unstated.burst_s, 60);
    for seconds in [1, 30, 59] {
        let taken = limit(stating(json!(seconds)));
        assert!(taken.validate().is_ok(), "{seconds}");
        let held = &taken.admissions["held"].rate_limits[0];
        assert_eq!(held.burst_s, seconds);
        let back = serde_json::to_value(held).expect("JSON");
        assert_eq!(back, stating(json!(seconds)), "{seconds}");
    }
    let sixty = limit(stating(json!(60)));
    assert!(sixty.validate().is_ok());
    assert_eq!(&sixty.admissions["held"].rate_limits[0], unstated);
    let bytes = |document: &PolicySpec| serde_json::to_string(document).expect("JSON");
    assert_eq!(bytes(&sixty), bytes(&none));
    let digest = |document: &PolicySpec| document.digest().expect("a digest").to_string();
    assert_eq!(digest(&sixty), digest(&none));

    let path = "admissions.held.rate_limits[0].burst_s";
    for outside in [0, 61, 300, u32::MAX] {
        let refused = limit(stating(json!(outside)));
        let told = bad(path, &outside.to_string());
        assert_eq!(refused_field(&refused), told, "{outside}");
        // The refusal says the word and what the word is held to.
        let said = refusal(&refused).to_string();
        let held_to = "a whole number of seconds from 1 to 60";
        assert!(said.contains(path) && said.contains(held_to), "{said}");
    }
    let no_count = [
        json!(u64::from(u32::MAX) + 1),
        json!(-1),
        json!(1.5),
        json!("1"),
    ];
    for unread in no_count {
        let written = json!({ "rate_limits": [stating(unread.clone())] });
        assert!(
            serde_json::from_value::<Admission>(written).is_err(),
            "{unread}"
        );
    }
    // The second limit's fault is named at its own place.
    let second = holding(json!({ "rate_limits": [stating(json!(1)), stating(json!(0))] }));
    let told = bad("admissions.held.rate_limits[1].burst_s", "0");
    assert_eq!(refused_field(&second), told);
}

/// The six amounts keep the order used for refusals.
#[test]
fn a_limit_states_a_budget_for_each_kind_of_token() {
    let limits = json!([
        {
            "requests_per_minute": 600,
            "uncached_tokens_per_minute": 3_000_000,
            "cached_tokens_per_minute": 30_000_000,
            "output_tokens_per_minute": 400_000,
            "input_tokens_per_minute": 20_000_000,
            "mode": "enforce"
        },
        { "shared": true, "output_tokens_per_minute": 9 },
        {
            "shared": true, "requests_per_minute": 1, "tokens_per_minute": 2,
            "output_tokens_per_minute": 3, "uncached_tokens_per_minute": 4,
            "cached_tokens_per_minute": 5, "input_tokens_per_minute": 6
        }
    ]);
    let alone = listing(json!({ "rate_limits": limits }));
    assert!(alone.validate().is_ok());
    let held = &alone.admissions["held"];
    let (by_tenant, by_admission) = (&held.rate_limits[0], &held.rate_limits[1]);
    assert_eq!(by_tenant.uncached_tokens_per_minute, Some(3_000_000));
    assert_eq!(by_tenant.cached_tokens_per_minute, Some(30_000_000));
    assert_eq!(by_tenant.output_tokens_per_minute, Some(400_000));
    assert_eq!(by_tenant.input_tokens_per_minute, Some(20_000_000));
    assert_eq!(by_tenant.tokens_per_minute, None);
    assert_eq!(by_admission.output_tokens_per_minute, Some(9));
    assert_eq!(
        held.rate_limits[2].amounts().map(|(_, amount)| amount),
        [Some(1), Some(2), Some(3), Some(4), Some(5), Some(6)]
    );
    assert!(by_tenant.counts_tokens() && by_admission.counts_tokens());
    let of_requests: AdmissionRateLimit =
        serde_json::from_value(json!({ "requests_per_minute": 1 })).expect("a limit");
    assert!(!of_requests.counts_tokens());
    let back = serde_json::to_value(held).expect("JSON");
    assert_eq!(back, json!({ "rate_limits": limits }));

    let limit = |written: Value| listing(json!({ "rate_limits": [written] }));
    for amount in [
        "uncached_tokens_per_minute",
        "cached_tokens_per_minute",
        "output_tokens_per_minute",
        "input_tokens_per_minute",
    ] {
        let zero = limit(json!({ "by": "admission", amount: 0 }));
        let path = format!("admissions.held.rate_limits[0].{amount}");
        assert_eq!(refused_field(&zero), bad(&path, "0"), "{amount}");
        let most = limit(json!({ "by": "admission", amount: u32::MAX }));
        assert!(most.validate().is_ok(), "{amount}");
        let over = json!({ "rate_limits": [{ amount: u64::from(u32::MAX) + 1 }] });
        assert!(
            serde_json::from_value::<Admission>(over).is_err(),
            "{amount}"
        );
    }
}

/// A kind's budget of a limit that is on is counted where the engine over
/// worker lists is built. In `enforce` it is held to the rule of every
/// amount: one that the admission's `share`, written as a number, brings
/// under 1 is told at the limit's `mode`. A host whose requests are made
/// of frames counts it too:
/// the end that states a request's tokens corrects each kind there. A
/// limit with no kind is counted there as it was.
#[test]
fn a_kinds_budget_of_an_admission_that_is_on_is_counted_or_told_what_lacks() {
    let on = |share: f64, limits: &Value| holding(json!({ "share": share, "rate_limits": limits }));
    let refused = |document: &PolicySpec, catalog: &StageRegistry| {
        let checked = document.validate_in(catalog, &[]);
        checked.expect_err("a refused document")
    };
    let lacks = |path: &str, what| SpecError::NotInBuild {
        path: path.to_owned(),
        what,
    };
    let limits = json!([
        { "by": "admission", "requests_per_minute": 600 },
        {
            "by": "admission",
            "tokens_per_minute": 1000,
            "cached_tokens_per_minute": 9,
            "output_tokens_per_minute": 50,
            "mode": "enforce"
        }
    ]);
    let stock = StageRegistry::builtin();
    #[cfg(feature = "in-process")]
    assert!(on(1.0, &limits).validate_in(&stock, &[]).is_ok());
    // At a tenth of the share nine cached tokens are under one.
    let told = lacks("admissions.held.rate_limits[1].mode", ENFORCED_UNDER_ONE);
    assert_eq!(refused(&on(0.1, &limits), &stock), told);
    #[cfg(feature = "controller")]
    {
        let frames = StageRegistry::builtin().stating_places_by_frames();
        let plain = json!([{ "by": "admission", "tokens_per_minute": 1000 }]);
        for written in [&limits, &plain] {
            assert!(on(1.0, written).validate_in(&frames, &[]).is_ok());
        }
    }
    // An admission that is off states a kind under any host.
    assert!(listing(json!({ "rate_limits": limits })).validate().is_ok());
}

/// Each host trues up a request with an item to encode at the end of its
/// pair's decode, so each takes a kind's budget in an admission that is on
/// and that a binding of the plan `epd` names, beside a binding of another
/// plan too: a host's own process, and a host whose requests are made of
/// frames. A limit with no kind is counted under such a binding as it was.
///
/// An admission that bindings of other plans alone name states a kind
/// under each host too: the good end of a pair's decode corrects each
/// kind.
#[cfg(feature = "in-process")]
#[test]
fn a_kinds_budget_under_an_epd_binding_is_counted_under_each_host() {
    let stock = StageRegistry::builtin();
    #[cfg(feature = "controller")]
    let frames = StageRegistry::builtin().stating_places_by_frames();
    let by_kind = json!([
        { "by": "admission", "requests_per_minute": 600 },
        { "by": "admission", "output_tokens_per_minute": 50 }
    ]);
    let held = |limits: &Value| json!({ "held": { "rate_limits": limits } });
    let epd = json!({
        "match": { "model": "m" },
        "plan": "epd",
        "profile": { "encode": "p", "prefill": "p", "decode": "d" },
        "admission": "held"
    });
    let pair = json!({
        "match": { "model": "n" },
        "plan": "pd-pair",
        "profile": { "prefill": "p", "decode": "d" },
        "admission": "held"
    });
    let single = json!({ "profile": "p", "admission": "held" });
    let plain = json!([{ "by": "admission", "tokens_per_minute": 1000 }]);
    // Under an `epd` binding, then under bindings of other plans alone.
    for bindings in [
        json!([epd]),
        json!([epd, single]),
        json!([pair, epd]),
        json!([pair, epd, single]),
        json!([pair]),
        json!([pair, single]),
    ] {
        for limits in [&by_kind, &plain] {
            let written = document(held(limits), bindings.clone());
            let own = written.validate_in(&stock, &[]);
            assert!(own.is_ok(), "{bindings} under {limits}: {:?}", own.err());
            #[cfg(feature = "controller")]
            {
                let served = written.validate_in(&frames, &[]);
                assert!(
                    served.is_ok(),
                    "{bindings} under {limits}: {:?}",
                    served.err()
                );
            }
        }
    }
    // An admission that no binding names is off: it states a kind beside
    // such a binding too.
    let off = json!({ "held": { "rate_limits": by_kind } });
    let unnamed = |mut binding: Value| {
        let fields = binding.as_object_mut().expect("a binding's fields");
        fields.remove("admission");
        binding
    };
    let beside = document(off, json!([unnamed(epd), unnamed(single)]));
    assert!(beside.validate().is_ok());
}

/// An unbound per-tenant limit needs no tenant information from its host.
#[test]
fn an_admission_of_rate_limits_alone_that_a_binding_names_is_on() {
    let stock = StageRegistry::builtin();
    let told = SpecError::NotInBuild {
        path: "admissions.held.rate_limits[0].shared".to_owned(),
        what: BY_TENANT_WITH_NO_TENANT,
    };
    for limit in [
        json!({ "tokens_per_minute": 2_000_000 }),
        json!({ "shared": false, "tokens_per_minute": 2_000_000 }),
        json!({ "by": "tenant", "tokens_per_minute": 2_000_000 }),
    ] {
        let limits = json!({ "rate_limits": [limit] });
        let named = holding(limits.clone()).validate_in(&stock, &[]);
        assert_eq!(named.expect_err("a refused document"), told, "{limit}");
        assert!(listing(limits).validate_in(&stock, &[]).is_ok(), "{limit}");
    }
}

/// A shared limit needs no tenant information, even in enforce mode.
#[test]
fn a_limit_of_an_admission_that_is_on_is_counted_or_told_what_lacks() {
    let on = |limits: Value| holding(json!({ "rate_limits": limits }));
    let refused = |document: &PolicySpec, catalog: &StageRegistry| {
        let checked = document.validate_in(catalog, &[]);
        checked.expect_err("a refused document")
    };
    let lacks = |path: &str, what| SpecError::NotInBuild {
        path: path.to_owned(),
        what,
    };
    let by_admission = on(json!([{ "shared": true, "requests_per_minute": 600 }]));
    let by_tenant = on(json!([
        { "by": "admission", "requests_per_minute": 600 },
        { "tokens_per_minute": 2_000_000 }
    ]));
    // The stock catalog states no tenant.
    let stock = StageRegistry::builtin();
    #[cfg(not(feature = "in-process"))]
    let uncounted = || lacks("admissions.held.rate_limits", LIMIT_ON);
    #[cfg(feature = "in-process")]
    assert!(by_admission.validate_in(&stock, &[]).is_ok());
    #[cfg(not(feature = "in-process"))]
    assert_eq!(refused(&by_admission, &stock), uncounted());
    let unstated = lacks(
        "admissions.held.rate_limits[1].shared",
        BY_TENANT_WITH_NO_TENANT,
    );
    assert_eq!(refused(&by_tenant, &stock), unstated);
    let tenants = || StageRegistry::builtin().stating_tenants();
    #[cfg(feature = "in-process")]
    assert!(by_tenant.validate_in(&tenants(), &[]).is_ok());
    #[cfg(not(feature = "in-process"))]
    assert_eq!(refused(&by_tenant, &tenants()), uncounted());
    // A host that reads no `share` counts a limit too, as the standalone
    // controller does.
    let served = tenants().reading_no_share();
    for limited in [&by_admission, &by_tenant] {
        #[cfg(feature = "in-process")]
        assert!(limited.validate_in(&served, &[]).is_ok());
        #[cfg(not(feature = "in-process"))]
        assert_eq!(refused(limited, &served), uncounted());
    }
    // A limit in `enforce` is taken as one in `count-only` is, under either
    // host.
    let enforced = |share: f64| {
        let limits = json!([
            { "by": "admission", "requests_per_minute": 600 },
            { "by": "admission", "tokens_per_minute": 9, "mode": "enforce" },
            { "by": "admission", "requests_per_minute": 2, "mode": "enforce" }
        ]);
        holding(json!({ "share": share, "rate_limits": limits }))
    };
    #[cfg(feature = "in-process")]
    assert!(enforced(1.0).validate_in(&stock, &[]).is_ok());
    #[cfg(not(feature = "in-process"))]
    assert_eq!(refused(&enforced(1.0), &stock), uncounted());
    #[cfg(feature = "in-process")]
    assert!(enforced(1.0).validate_in(&served, &[]).is_ok());
    #[cfg(not(feature = "in-process"))]
    assert_eq!(refused(&enforced(1.0), &served), uncounted());
    // At a share of a half, two requests are one and nine tokens are four
    // and a half: taken. At a share of a tenth nine tokens are under one:
    // that limit is told so at its own `mode` under either host, the first
    // of them where two are: a host that reads no `share` keeps that
    // refusal. A limit in `count-only` of such an amount is counted.
    #[cfg(feature = "in-process")]
    assert!(enforced(0.5).validate_in(&stock, &[]).is_ok());
    let told = lacks("admissions.held.rate_limits[1].mode", ENFORCED_UNDER_ONE);
    assert_eq!(refused(&enforced(0.1), &stock), told);
    assert_eq!(refused(&enforced(0.1), &served), told);
    let in_count_only = holding(json!({
        "share": 0.1,
        "rate_limits": [{ "by": "admission", "requests_per_minute": 2 }],
    }));
    #[cfg(feature = "in-process")]
    assert!(in_count_only.validate_in(&stock, &[]).is_ok());
    #[cfg(not(feature = "in-process"))]
    assert_eq!(refused(&in_count_only, &stock), uncounted());
    // An admission that is off states a limit by tenant under either host.
    let off = listing(json!({ "rate_limits": [{ "tokens_per_minute": 2_000_000 }] }));
    assert!(off.validate().is_ok());
    // Beside a hold in `enforce` the hold's own word comes first, then the
    // rate limit's.
    let mut enforcing = admission(json!({ "rate_limits": [{ "tokens_per_minute": 2_000_000 }] }));
    enforcing["scheduler"]["mode"] = json!("enforce");
    let unheld = lacks("admissions.held.scheduler.mode", ENFORCE_WITH_NO_HOLD);
    assert_eq!(refused(&holding(enforcing), &stock), unheld);
    // A rate limit stands beside a load limit.
    let limits = json!([{ "by": "admission", "requests_per_minute": 1 }]);
    let both = holding(admission(json!({ "rate_limits": limits })));
    #[cfg(not(feature = "in-process"))]
    assert_eq!(refused(&both, &stock), uncounted());
    #[cfg(feature = "in-process")]
    {
        assert!(both.validate_in(&stock, &[]).is_ok());
        // A host that reads no `share` takes the rate limit beside the load
        // limit too.
        let serves = StageRegistry::builtin().reading_no_share();
        assert!(both.validate_in(&serves, &[]).is_ok());
    }
    // A fault of shape outranks what the build lacks.
    let misshapen = on(json!([{ "by": "admission" }]));
    let told = bad("admissions.held.rate_limits[0]", "no amount");
    assert_eq!(refused_field(&misshapen), told);
}

/// An empty list of limits holds no limit: it reads as the key left out,
/// and so does the key with nothing under it, down to the document's bytes
/// and its digest.
#[test]
fn an_empty_list_of_limits_reads_as_left_out() {
    let plain = listing(least());
    let digest = plain.digest().expect("a digest").to_string();
    let bytes = serde_json::to_string(&plain).expect("JSON");
    for written in [json!([]), Value::Null] {
        let empty = listing(admission(json!({ "rate_limits": written })));
        assert!(empty.validate().is_ok(), "{written}");
        assert!(empty.admissions["held"].rate_limits.is_empty(), "{written}");
        assert_eq!(empty.digest().expect("a digest").to_string(), digest);
        assert_eq!(serde_json::to_string(&empty).expect("JSON"), bytes);
    }
}
