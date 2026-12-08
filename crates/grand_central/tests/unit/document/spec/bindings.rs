//! Cases of a binding's own fields in a spec: the start built by hand, the
//! rules checked in shape and by the build, a canary's profiles, a
//! routing key block, the matchers, a tenant and a priority band, and an
//! overload block.

use super::*;

/// The start a binding is built from by hand ([`Binding::of`]) is the
/// binding a document gets that states its model and its profile and
/// nothing else: the two are held equal here.
#[test]
fn a_binding_of_a_model_and_a_profile_alone_is_the_start_built_by_hand() {
    let built = spec_with_binding(r#"{"match":{"model":"m"},"profile":"p"}"#)
        .validate()
        .expect("the binding validates");
    let binding = built.binding("m", Phase::Single).expect("the binding");
    assert_eq!(
        format!("{binding:?}"),
        format!("{:?}", Binding::of("m".into(), 0))
    );
}

#[test]
fn the_binding_rules_are_checked_in_shape_then_by_the_build() {
    // A block names no number, and a null is no number. Switched on or
    // off, with a shed word or none, the binding validates, and so
    // does a binding with no block.
    for block in [
        r#"{"profile":"p"}"#,
        r#"{"profile":"p","overload":{}}"#,
        r#"{"profile":"p","overload":{"enabled":true,"shed_when_all_vetoed":true}}"#,
        r#"{"profile":"p","overload":{"waiting_requests":null,"token_usage":null}}"#,
        r#"{"profile":"p","overload":{"enabled":false,"shed_when_all_vetoed":true}}"#,
    ] {
        assert!(spec_with_binding(block).validate().is_ok(), "{block}");
    }

    let sessions = spec_with_binding(
        r#"{"profile":"p","sessions":{"sticky_header":"x-session-id","ttl_s":600,"assignment":"min_load"}}"#,
    );
    let built = sessions
        .validate()
        .expect("the session table is in this build");
    assert!(built.needs().headers && !built.needs().active_sessions);
    assert!(built.needs().session_in_flight, "the default cap of two");
    assert_eq!(
        built.needs_for_phase(Phase::Single),
        built.needs(),
        "the rule's needs are the binding's phase needs"
    );
    assert_eq!(
        spec_with_binding(r#"{"profile":"p","sessions":{"sticky_header":"x-other"}}"#)
            .validate()
            .err(),
        Some(SpecError::HeaderNotAllowed {
            path: "bindings[0].sessions.sticky_header".into(),
            name: "x-other".into()
        })
    );
    assert_eq!(
        bad_field(&spec_with_binding(
            r#"{"profile":"p","sessions":{"sticky_header":"x-session-id","headers":["x-session-id"],"ttl_s":0}}"#
        )),
        "bindings[0].sessions.ttl_s"
    );
    assert_eq!(
        bad_field(&spec_with_binding(
            r#"{"profile":"p","sessions":{"sticky_header":"x-session-id","headers":["x-request-id"]}}"#
        )),
        "bindings[0].sessions.sticky_header"
    );
    assert_eq!(
        bad_field(&spec_with_binding(
            r#"{"profile":"p","sessions":{"sticky_header":"x-session-id","inflight_cap":0}}"#
        )),
        "bindings[0].sessions.inflight_cap"
    );
    // A sweep for ever under a finite idle time would never forget a key.
    assert_eq!(
        spec_with_binding(
            r#"{"profile":"p","sessions":{"sticky_header":"x-session-id","ttl_s":600,"sweep_s":4294967295}}"#
        )
        .validate()
        .err(),
        Some(SpecError::BadSessions {
            index: 0,
            name: "sweep_s",
            reason: "finite while ttl_s is",
        })
    );
    // An idle time for ever keeps every key and sweeps nothing, whatever
    // the sweep says; a finite pair maps to the rule in microseconds.
    let rule = |sessions: &str| {
        spec_with_binding(&format!(
            r#"{{"profile":"p","sessions":{{"sticky_header":"x-session-id",{sessions}}}}}"#
        ))
        .validate()
        .expect("a sessions rule")
        .binding("m", Phase::Single)
        .and_then(|binding| binding.sessions)
        .map(|rule| (rule.ttl_micros, rule.sweep_micros))
    };
    assert_eq!(
        rule(r#""ttl_s":4294967295,"sweep_s":4294967295"#),
        Some((None, 0))
    );
    assert_eq!(rule(r#""ttl_s":4294967295,"sweep_s":60"#), Some((None, 0)));
    assert_eq!(
        rule(r#""ttl_s":600,"sweep_s":60"#),
        Some((Some(600_000_000), 60_000_000))
    );
    assert_eq!(
        not_in_build(&spec_with_binding(
            r#"{"profile":"p","sessions":{"sticky_header":"x-session-id","issue_session_id":true}}"#
        )),
        (
            "bindings[0].sessions.issue_session_id".to_string(),
            "issuing a session id"
        )
    );
    // A rule names its key's header, or the binding names `routing_key`.
    assert_eq!(
        spec_with_binding(r#"{"profile":"p","sessions":{"ttl_s":1}}"#)
            .validate()
            .err(),
        Some(SpecError::BadSessions {
            index: 0,
            name: "sticky_header",
            reason: "named while the binding names no routing_key",
        })
    );

    // The canary of a binding of one profile is decided: by a share, by a
    // header of the view, and by tenants under a host that states each
    // request's tenant. Every other canary is refused by its own path.
    let canary = r#""canary":{"profile":"q","percent":5}"#;
    let taken = spec_with_binding(&format!(r#"{{"profile":"p",{canary}}}"#));
    assert_eq!(taken.validate().err(), None);
    let tenants =
        spec_with_binding(r#"{"profile":"p","canary":{"profile":"q","tenants":["acme"]}}"#);
    assert_eq!(
        not_in_build(&tenants),
        (
            "bindings[0].canary.tenants".to_string(),
            "a canary by tenants"
        )
    );
    let stating = StageRegistry::builtin().stating_tenants();
    assert_eq!(tenants.validate_in(&stating, &[]).err(), None);
    // A tenant is named by an id, as a binding's `match.tenant` names it.
    assert_eq!(
        spec_with_binding(r#"{"profile":"p","canary":{"profile":"q","tenants":["acme",""]}}"#)
            .validate_in(&stating, &[])
            .err(),
        Some(SpecError::BadField {
            path: "bindings[0].canary.tenants".into(),
            value: "\"\"".into(),
            reason: "a tenant id",
        })
    );
    // One profile under a pair's plan is refused as it was before a canary
    // named its sides: by the canary's path, as not in this build.
    let pair =
        format!(r#"{{"plan":"pd-pair","profiles":{{"prefill":"p","decode":"p"}},{canary}}}"#);
    assert_eq!(
        not_in_build(&spec_with_binding(&pair)),
        (
            "bindings[0].canary".to_string(),
            "a canary of one profile under a pair plan"
        )
    );
    // A binding names a shadow beside its canary: a third profile. The
    // canary's own profile decides live, so no shadow names it. A canary
    // of every request would leave the shadow none, and is refused at its
    // share.
    let mut both = spec_with_binding(&format!(r#"{{"profile":"p","shadow":"r",{canary}}}"#));
    let third = both.profiles["q"].clone();
    both.profiles.insert("r".into(), third);
    assert_eq!(both.validate().err(), None);
    let same = spec_with_binding(&format!(r#"{{"profile":"p","shadow":"q",{canary}}}"#));
    assert_eq!(
        same.validate().err(),
        Some(SpecError::BadField {
            path: "bindings[0].shadow".into(),
            value: "q".into(),
            reason: "a profile unused by live decisions",
        })
    );
    let mut every = both.clone();
    let share = every.bindings[0].canary.as_mut().expect("the canary");
    share.percent = Some(100);
    assert_eq!(
        every.validate().err(),
        Some(SpecError::BadField {
            path: "bindings[0].canary.percent".into(),
            value: "100".into(),
            reason: "under 100 beside a shadow: the canary would decide every request and the shadow none",
        })
    );
    let alone = r#"{"profile":"p","canary":{"profile":"q","percent":100}}"#;
    assert_eq!(spec_with_binding(alone).validate().err(), None);
    assert_eq!(
        spec_with_binding(
            r#"{"profile":"p","canary":{"profile":"q","percent":5,"tenants":["acme"]}}"#
        )
        .validate()
        .err(),
        Some(SpecError::CanaryForm {
            path: "bindings[0].canary".into(),
            count: 2
        })
    );
    assert_eq!(
        spec_with_binding(r#"{"profile":"p","canary":{"profile":"q"}}"#)
            .validate()
            .err(),
        Some(SpecError::CanaryForm {
            path: "bindings[0].canary".into(),
            count: 0
        })
    );
    assert_eq!(
        bad_field(&spec_with_binding(
            r#"{"profile":"p","canary":{"profile":"q","percent":101}}"#
        )),
        "bindings[0].canary.percent"
    );
    assert_eq!(
        bad_field(&spec_with_binding(
            r#"{"profile":"p","canary":{"profile":"q","percent":0}}"#
        )),
        "bindings[0].canary.percent"
    );
    // A canary by a header names a header of the view's list.
    let header = |name: &str| {
        spec_with_binding(&format!(
            r#"{{"profile":"p","canary":{{"profile":"q","header":{{"name":"{name}","values":["beta"]}}}}}}"#
        ))
    };
    assert_eq!(header("x-session-id").validate().err(), None);
    assert_eq!(
        header("x-unlisted").validate().err(),
        Some(SpecError::HeaderNotAllowed {
            path: "bindings[0].canary.header.name".into(),
            name: "x-unlisted".into(),
        })
    );

    // A binding's `override` has a case of its own
    // ([`override_allowed_runs_under_the_single_plan_of_a_host_in_process`]).
    assert_eq!(
        spec_with_binding(r#"{"profile":"p","admission":{"enabled":true}}"#)
            .validate()
            .err(),
        Some(SpecError::Reserved {
            path: "bindings[0].admission.enabled".into(),
            reason:
                "the block is reserved and stays off: name an admission of `admissions` instead"
        })
    );
    assert!(
        spec_with_binding(r#"{"profile":"p","admission":{"enabled":false}}"#)
            .validate()
            .is_ok()
    );
}

/// A canary names its profiles as its binding names its own: one `profile`
/// or `profiles.single` under the `single` plan, and `profiles` by side
/// under `pd-pair` and `epd`, where a side left out keeps the binding's
/// profile. Under `epd` the encode side is one of them. A
/// form the plan does not take is refused in the sentence the binding's own
/// profiles get for it, behind the canary's path. What is not in a build
/// keeps "is not in this build": a catalog that does not
/// say a later decode is handed its pair's first decision (the stock table
/// among them), and a side's profile the engine cannot run in its live
/// profile's place, by that side's path.
///
/// A canary that names no `profiles` keeps the kind of each refusal it
/// read before the key stood: an unknown name where it names none, and
/// "is not in this build" for one profile under a plan of several sides.
#[test]
fn a_canary_names_its_profiles_as_its_binding_does() {
    let single =
        |canary: &str| spec_with_binding(&format!(r#"{{"profile":"p","canary":{canary}}}"#));
    let pair = |canary: &str| {
        let sides = r#""plan":"pd-pair","profiles":{"prefill":"p","decode":"p"}"#;
        spec_with_binding(&format!(r#"{{{sides},"canary":{canary}}}"#))
    };
    let said = |spec: &PolicySpec| {
        let refused = spec.validate().expect_err("a form the plan does not take");
        assert!(
            matches!(refused, SpecError::CanaryProfiles { .. }),
            "{refused:?}"
        );
        (refused.to_string(), refused.field_path())
    };
    let at = |field: &str| format!("bindings[0].canary{field}");
    // Under `single`: one name, written one way.
    let taken = single(r#"{"profiles":{"single":"q"},"percent":5}"#);
    assert_eq!(taken.validate().err(), None);
    let twice = single(r#"{"profile":"q","profiles":{"single":"q"},"percent":5}"#);
    let sentence = "bindings[0].canary: names its profile twice, as profile and under profiles";
    assert_eq!(said(&twice), (sentence.to_owned(), at(".profile")));
    // No name at all reads as the empty name did before the key stood.
    let unnamed = |spec: PolicySpec| {
        let (path, name) = (at(".profile"), String::new());
        let unknown = SpecError::UnknownProfileAt { path, name };
        assert_eq!(spec.validate().err(), Some(unknown));
    };
    unnamed(single(r#"{"percent":5}"#));
    unnamed(single(r#"{"profile":"","percent":5}"#));
    let sided = single(r#"{"profiles":{"prefill":"q"},"percent":5}"#);
    let sentence = r#"bindings[0].canary: the single plan has no "prefill" side"#;
    assert_eq!(said(&sided), (sentence.to_owned(), at(".profiles.prefill")));
    // Under `pd-pair`: by side, either side or both, over a catalog that
    // says a later decode is handed its pair's first decision. The stock
    // table does not say it, and refuses each by the canary's path.
    let says = StageRegistry::builtin().following_first_decisions();
    for sides in [
        r#"{"prefill":"q"}"#,
        r#"{"decode":"q"}"#,
        r#"{"prefill":"q","decode":"q"}"#,
    ] {
        let taken = pair(&format!(r#"{{"profiles":{sides},"percent":5}}"#));
        assert_eq!(taken.validate_in(&says, &[]).err(), None, "{sides}");
        let lacks = "a canary under the pd-pair plan";
        assert_eq!(not_in_build(&taken), (at(""), lacks), "{sides}");
    }
    // One profile under the plan keeps the kind of its refusal. Beside
    // `profiles` it is a form of the key, refused in the binding's sentence.
    let alone = r#"{"profile":"q","percent":5}"#;
    assert_eq!(
        not_in_build(&pair(alone)),
        (at(""), "a canary of one profile under a pair plan")
    );
    // Its name is checked first, as before.
    let stray = pair(r#"{"profile":"nope","percent":5}"#).validate().err();
    let (path, name) = (at(".profile"), "nope".to_owned());
    assert_eq!(stray, Some(SpecError::UnknownProfileAt { path, name }));
    let both = pair(r#"{"profile":"q","profiles":{"decode":"q"},"percent":5}"#);
    let sentence =
        "bindings[0].canary: the pd-pair plan takes its profiles per side, not one profile";
    assert_eq!(said(&both), (sentence.to_owned(), at(".profile")));
    let unknown = pair(r#"{"profiles":{"left":"q"},"percent":5}"#);
    let sentence = r#"bindings[0].canary: profiles names an unknown side "left""#;
    assert_eq!(said(&unknown), (sentence.to_owned(), at(".profiles.left")));
    let other = pair(r#"{"profiles":{"encode":"q"},"percent":5}"#);
    let sentence = r#"bindings[0].canary: the pd-pair plan has no "encode" side"#;
    assert_eq!(said(&other), (sentence.to_owned(), at(".profiles.encode")));
    unnamed(pair(r#"{"percent":5}"#));
    // A side's profile is found by its own path.
    let lost = pair(r#"{"profiles":{"decode":"nope"},"percent":5}"#);
    assert_eq!(
        lost.validate().err(),
        Some(SpecError::UnknownProfileAt {
            path: at(".profiles.decode"),
            name: "nope".into(),
        })
    );
    // Under `epd` the canary names its pair's two sides and its encode
    // side: any one of the three or several, over the same catalog. The
    // stock table refuses each by the canary's path.
    let sides = r#""plan":"epd","profiles":{"encode":"p","prefill":"p","decode":"p"}"#;
    let epd = |canary: &str| spec_with_binding(&format!(r#"{{{sides},"canary":{canary}}}"#));
    let lacks = "a canary under the epd plan";
    for sides in [
        r#"{"prefill":"q"}"#,
        r#"{"decode":"q"}"#,
        r#"{"prefill":"q","decode":"q"}"#,
        r#"{"encode":"q"}"#,
        r#"{"encode":"q","decode":"q"}"#,
    ] {
        let taken = epd(&format!(r#"{{"profiles":{sides},"percent":5}}"#));
        assert_eq!(taken.validate_in(&says, &[]).err(), None, "{sides}");
        assert_eq!(not_in_build(&taken), (at(""), lacks), "{sides}");
    }
    // The encode side's profile is found by its own path, as each side's
    // is. A name is looked up ahead of what a build lacks, so the stock
    // table answers the same.
    let lost = epd(r#"{"profiles":{"encode":"nope"},"percent":5}"#);
    let unknown = || SpecError::UnknownProfileAt {
        path: at(".profiles.encode"),
        name: "nope".into(),
    };
    assert_eq!(lost.validate_in(&says, &[]).err(), Some(unknown()));
    assert_eq!(lost.validate().err(), Some(unknown()));
    // No rule places an item. So a picker that leaves the placement to the
    // sessions rule is refused on the canary's encode side, by that side's
    // path, as on the binding's own.
    let mut ruled = epd(r#"{"profiles":{"encode":"sticky"},"percent":5}"#);
    let mut sticky = ruled.profiles["q"].clone();
    sticky.pick = "manual".into();
    ruled.profiles.insert("sticky".into(), sticky);
    let (path, what) = (
        at(".profiles.encode"),
        "a picker that places by the sessions rule on the encode side",
    );
    let refused = ruled.validate_in(&says, &[]).err();
    assert_eq!(refused, Some(SpecError::NotInBuild { path, what }));
    // A canary by tenants under `epd` is taken as a pair's is, over a
    // catalog that states a request's tenant: an encode request states its
    // caller as a pair does. Over a catalog that states none, the list is
    // refused by its own path, as under every plan.
    let listed = r#"{"profiles":{"decode":"q"},"tenants":["acme"]}"#;
    let (path, what) = (at(".tenants"), "a canary by tenants");
    let refused = epd(listed).validate_in(&says, &[]).err();
    assert_eq!(refused, Some(SpecError::NotInBuild { path, what }));
    let stated = StageRegistry::builtin().following_first_decisions();
    let stated = stated.stating_tenants();
    assert_eq!(epd(listed).validate_in(&stated, &[]).err(), None);
    assert_eq!(pair(listed).validate_in(&stated, &[]).err(), None);
    // The list is a lack the check notes: a fault of the document's shape
    // answers ahead of it, as ahead of every `epd` canary before.
    let stray = r#"{"profiles":{"decode":"nope"},"tenants":["acme"]}"#;
    let (path, name) = (at(".profiles.decode"), "nope".to_owned());
    let refused = epd(stray).validate_in(&says, &[]).err();
    assert_eq!(refused, Some(SpecError::UnknownProfileAt { path, name }));
    // Not in this build under any catalog: one profile under a pair's
    // plan, also where the catalog says the word.
    assert_eq!(
        not_in_build(&epd(alone)),
        (at(""), "a canary of one profile under a pair plan")
    );
    let (path, what) = (at(""), "a canary of one profile under a pair plan");
    let refused = pair(alone).validate_in(&says, &[]).err();
    assert_eq!(refused, Some(SpecError::NotInBuild { path, what }));
    // The stock table takes a canary of one profile on a `single` binding.
    let share = single(r#"{"profile":"q","percent":5}"#);
    assert_eq!(share.validate().err(), None);
    // A side's profile that reads another column than its live side's pool
    // carries is refused by that side's path.
    let mut apart = pair(r#"{"profiles":{"decode":"c"},"percent":5}"#);
    let preset = PolicySpec::preset("cache_aware").expect("a built-in preset");
    let reads_rows = preset.profiles.into_values().next();
    apart
        .profiles
        .insert("c".into(), reads_rows.expect("the preset's profile"));
    let (path, what) = (
        at(".profiles.decode"),
        "a canary profile that reads affinity rows of its own on a pair's side",
    );
    let refused = apart.validate_in(&says, &[]).err();
    assert_eq!(refused, Some(SpecError::NotInBuild { path, what }));
}

/// A binding's `routing_key` block names one to eight sources, each a
/// header outside the credential names or the request's own id, each
/// once, with a byte cap inside the schema's. Beside it a sessions rule
/// names no header of its own.
#[test]
fn a_routing_key_block_is_checked_in_shape() {
    let block = |block: &str| {
        spec_with_binding(&format!(r#"{{"profile":"p","routing_key":{block}}}"#)).validate()
    };
    // Every form of a source, `cookie` among the headers: no value of
    // these enters a view, so none is held to `view.headers`.
    assert!(block(
        r#"{"sources":[{"header":"x-smg-routing-key"},{"rid":true},{"header":"x-forwarded-for","max_bytes":8192},{"header":"cookie"}],"strip_lineage":true}"#
    )
    .is_ok());
    // A header named `rid` and the request's own id are two sources.
    assert!(block(r#"{"sources":[{"header":"rid"},{"rid":true}]}"#).is_ok());
    let refused = |text: &str| block(text).expect_err(text).to_string();
    let nine: Vec<String> = (0..9).map(|i| format!(r#"{{"header":"x-{i}"}}"#)).collect();
    let nine = format!(r#"{{"sources":[{}]}}"#, nine.join(","));
    // Client sources are counted apart: four stand beside eight.
    let beside_eight = |clients: usize| {
        let listed: Vec<String> = (0..8)
            .map(|i| format!(r#"{{"header":"x-{i}"}}"#))
            .chain((0..clients).map(|i| format!(r#"{{"header":"x-c{i}","client":true}}"#)))
            .collect();
        format!(r#"{{"sources":[{}]}}"#, listed.join(","))
    };
    assert!(block(&beside_eight(4)).is_ok());
    let five = beside_eight(5);
    for (text, message) in [
        (
            r#"{"sources":[]}"#,
            "bindings[0].routing_key.sources = 0 entries is not a list of one to eight sources",
        ),
        (
            nine.as_str(),
            "bindings[0].routing_key.sources = 9 entries is not a list of one to eight sources",
        ),
        (
            five.as_str(),
            "bindings[0].routing_key.sources = 5 client entries is not a list of four client sources at most",
        ),
        (
            r#"{"sources":[{}]}"#,
            "bindings[0].routing_key.sources[0] = neither is not one of header and rid",
        ),
        (
            r#"{"sources":[{"header":"x-a","rid":true}]}"#,
            "bindings[0].routing_key.sources[0] = both is not one of header and rid",
        ),
        (
            r#"{"sources":[{"header":"X-A"}]}"#,
            "bindings[0].routing_key.sources[0].header = X-A is not a lowercase header name",
        ),
        (
            r#"{"sources":[{"header":"authorization"}]}"#,
            "bindings[0].routing_key.sources[0].header: header \"authorization\" is on the deny-list",
        ),
        (
            r#"{"sources":[{"header":"x-a"},{"header":"x-a"}]}"#,
            "bindings[0].routing_key.sources[1]: \"x-a\" appears twice",
        ),
        (
            r#"{"sources":[{"rid":true},{"rid":true}]}"#,
            "bindings[0].routing_key.sources[1]: \"rid\" appears twice",
        ),
        (
            r#"{"sources":[{"rid":true,"max_bytes":0}]}"#,
            "bindings[0].routing_key.sources[0].max_bytes = 0 is not between 1 and 8192",
        ),
        (
            r#"{"sources":[{"rid":true,"max_bytes":8193}]}"#,
            "bindings[0].routing_key.sources[0].max_bytes = 8193 is not between 1 and 8192",
        ),
    ] {
        assert_eq!(refused(text), message);
    }
    // A host's own denied name, its tenant header, is refused as a
    // credential is.
    let tenant = spec_with_binding(
        r#"{"profile":"p","routing_key":{"sources":[{"header":"x-tenant-id"}]}}"#,
    );
    assert!(tenant.validate().is_ok());
    assert_eq!(
        tenant.validate_with(&["x-tenant-id"]).err(),
        Some(SpecError::DeniedHeader {
            path: "bindings[0].routing_key.sources[0].header".to_string(),
            name: "x-tenant-id".to_string(),
        })
    );
    // A client source is a header read whole.
    let client = |source: &str| {
        spec_with_binding(&format!(
            r#"{{"profile":"p","routing_key":{{"sources":[{source}]}}}}"#
        ))
        .validate()
        .err()
    };
    assert_eq!(
        client(r#"{"header":"x-a"},{"header":"cookie","client":true}"#),
        None
    );
    // Client sources alone are no block: a sessions rule beside the
    // block would have no source of a session's key.
    assert_eq!(
        client(r#"{"header":"cookie","client":true}"#).map(|refused| refused.to_string()),
        Some(
            "bindings[0].routing_key.sources = client entries alone is not a list of one to eight sources"
                .to_string()
        )
    );
    // A header is named once each way.
    assert_eq!(
        client(r#"{"header":"x-forwarded-for"},{"header":"x-forwarded-for","client":true}"#),
        None
    );
    assert!(matches!(
        client(r#"{"header":"cookie","client":true},{"header":"cookie","client":true}"#),
        Some(SpecError::Duplicate { .. })
    ));
    for refused in [
        r#"{"rid":true,"client":true}"#,
        r#"{"header":"cookie","max_bytes":64,"client":true}"#,
    ] {
        assert!(
            matches!(
                client(refused),
                Some(SpecError::BadField { path, .. }) if path.ends_with("sources[0].client")
            ),
            "{refused}"
        );
    }
    // A target source stands beside the eight and the four. It hands
    // no key, so it is no block alone, nor with client sources only: a
    // sessions rule beside the block would have no source of a
    // session's key.
    let with_target =
        |block: String| block.replace("]}", r#",{"header":"x-target","target":true}]}"#);
    assert!(block(&with_target(beside_eight(4))).is_ok());
    for alone in [
        r#"{"header":"x-target","target":true}"#,
        r#"{"header":"cookie","client":true},{"header":"x-target","target":true}"#,
    ] {
        assert_eq!(
            client(alone).map(|refused| refused.to_string()),
            Some(
                "bindings[0].routing_key.sources = a target entry and no source of a key is not a list of one to eight sources"
                    .to_string()
            ),
            "{alone}"
        );
    }
    // A header is named once as the target's too, and a block names
    // one target.
    assert_eq!(
        client(r#"{"header":"x-a"},{"header":"x-a","target":true}"#),
        None
    );
    assert_eq!(
        client(r#"{"header":"x-a","target":true},{"header":"x-b","target":true}"#)
            .map(|refused| refused.to_string()),
        Some(
            "bindings[0].routing_key.sources = 2 target entries is not a list of one target source at most"
                .to_string()
        )
    );
    // A target source is a header alone.
    for refused in [
        r#"{"rid":true,"target":true}"#,
        r#"{"header":"x-target","max_bytes":64,"target":true}"#,
        r#"{"header":"x-target","client":true,"target":true}"#,
    ] {
        assert!(
            matches!(
                client(refused),
                Some(SpecError::BadField { path, .. }) if path.ends_with("sources[0].target")
            ),
            "{refused}"
        );
    }
    // One spelling or the other beside a sessions rule.
    let beside = |sessions: &str| {
        spec_with_binding(&format!(
            r#"{{"profile":"p","routing_key":{{"sources":[{{"rid":true}}]}},"sessions":{sessions}}}"#
        ))
        .validate()
        .err()
    };
    assert_eq!(beside(r#"{"ttl_s":600}"#), None);
    for (sessions, name) in [
        (r#"{"sticky_header":"x-session-id"}"#, "sticky_header"),
        (r#"{"headers":["x-session-id"]}"#, "headers"),
    ] {
        assert_eq!(
            beside(sessions),
            Some(SpecError::BadSessions {
                index: 0,
                name,
                reason: "left out while the binding names routing_key",
            })
        );
    }
}

#[test]
fn the_matchers_are_checked_in_shape_and_refused_as_not_in_this_build() {
    let matching = |m: &str| spec_with_binding(&format!(r#"{{"match":{m},"profile":"p"}}"#));
    assert_eq!(
        bad_field(&matching(r#"{"tenant":""}"#)),
        "bindings[0].match.tenant"
    );
    assert_eq!(
        not_in_build(&matching(r#"{"tenant":"acme"}"#)),
        ("bindings[0].match.tenant".to_string(), "the tenant matcher")
    );
    assert_eq!(
        bad_field(&matching(r#"{"priority":{}}"#)),
        "bindings[0].match.priority"
    );
    assert_eq!(
        bad_field(&matching(r#"{"priority":{"min":5,"max":1}}"#)),
        "bindings[0].match.priority.min"
    );
    assert_eq!(
        not_in_build(&matching(r#"{"priority":{"max":-1}}"#)).1,
        "the priority matcher"
    );
    // A header is honoured: its name is checked in shape and each of its
    // values is named once, and a binding that states it validates, with
    // values and with none.
    assert_eq!(
        bad_field(&matching(r#"{"header":{"name":"X-Session-Id"}}"#)),
        "bindings[0].match.header.name"
    );
    assert_eq!(
        matching(r#"{"header":{"name":"x-session-id","values":["a","b","a"]}}"#)
            .validate()
            .err(),
        Some(SpecError::Duplicate {
            path: "bindings[0].match.header.values".into(),
            name: "a".into()
        })
    );
    for honoured in [
        r#"{"header":{"name":"x-session-id"}}"#,
        r#"{"header":{"name":"x-session-id","values":["a","b"]}}"#,
    ] {
        assert!(matching(honoured).validate().is_ok(), "{honoured}");
    }
    assert_eq!(
        matching(r#"{"header":{"name":"x-other","values":["a"]}}"#)
            .validate()
            .err(),
        Some(SpecError::HeaderNotAllowed {
            path: "bindings[0].match.header.name".into(),
            name: "x-other".into()
        })
    );
    // The prompt's size is honoured: its bounds are checked in shape, and
    // a binding that states them validates.
    assert_eq!(
        bad_field(&matching(r#"{"prompt_tokens":{}}"#)),
        "bindings[0].match.prompt_tokens"
    );
    assert_eq!(
        bad_field(&matching(r#"{"prompt_tokens":{"min":2,"max":1}}"#)),
        "bindings[0].match.prompt_tokens.min"
    );
    for bounds in [r#"{"min":1024}"#, r#"{"max":8}"#, r#"{"min":8,"max":8}"#] {
        let sized = matching(&format!(r#"{{"prompt_tokens":{bounds}}}"#));
        assert!(sized.validate().is_ok(), "{bounds}");
    }
    assert_eq!(
        matching(r#"{"labels":["large","large"]}"#).validate().err(),
        Some(SpecError::Duplicate {
            path: "bindings[0].match.labels".into(),
            name: "large".into()
        })
    );
    assert_eq!(
        not_in_build(&matching(r#"{"labels":["large"]}"#)).1,
        "the label matcher"
    );
}

/// A binding matches by a tenant, or by a priority band, under a host that
/// states that fact of each request, which its catalog says. Over any
/// other catalog the field is refused by its own name, as it was before
/// the engine could ask it: the stock catalog, the one the stock
/// controller validates in, and one that says the other word alone. A
/// field's shape is checked over each.
#[test]
fn a_tenant_and_a_priority_band_are_matched_under_a_host_that_states_them() {
    type Says = fn(StageRegistry) -> StageRegistry;
    let tenants: Says = StageRegistry::stating_tenants;
    let priorities: Says = StageRegistry::stating_priorities;
    for (matcher, path, what, says, other) in [
        (
            r#"{"tenant":"acme"}"#,
            "bindings[0].match.tenant",
            "the tenant matcher",
            tenants,
            priorities,
        ),
        (
            r#"{"priority":{"min":3,"max":3}}"#,
            "bindings[0].match.priority",
            "the priority matcher",
            priorities,
            tenants,
        ),
    ] {
        let document = spec_with_binding(&format!(r#"{{"match":{matcher},"profile":"p"}}"#));
        let refused = Some(SpecError::NotInBuild {
            path: path.to_owned(),
            what,
        });
        for unsaid in [StageRegistry::builtin(), other(StageRegistry::builtin())] {
            assert_eq!(document.validate_in(&unsaid, &[]).err(), refused, "{path}");
        }
        let said = says(StageRegistry::builtin());
        assert!(document.validate_in(&said, &[]).is_ok(), "{path}");
    }
    // A host that states both takes a binding that states both, and a
    // shape error stands over it as over any catalog.
    let both = StageRegistry::builtin()
        .stating_tenants()
        .stating_priorities();
    let stating = |m: &str| {
        let binding = format!(r#"{{"match":{m},"profile":"p"}}"#);
        spec_with_binding(&binding).validate_in(&both, &[])
    };
    assert!(stating(r#"{"tenant":"acme","priority":{"max":-1}}"#).is_ok());
    for (matcher, path) in [
        (r#"{"tenant":""}"#, "bindings[0].match.tenant"),
        (r#"{"priority":{}}"#, "bindings[0].match.priority"),
    ] {
        match stating(matcher).err() {
            Some(SpecError::BadField { path: at, .. }) => assert_eq!(at, path),
            other => panic!("{matcher} validated as {other:?}"),
        }
    }
}

/// A binding's overload block names no number. Either one is refused by
/// its path, with the block switched on, switched off or left as it
/// stands, at the crate's own number too, and the refusal says where a
/// threshold is stated and states the number as it was written. A block
/// that names both is refused by the count, switched off too.
#[test]
fn a_number_in_a_bindings_overload_block_is_refused_by_its_path() {
    const STATED: &str =
        "left out: a worker's registration states this threshold, or its program's default does";
    let refused = |block: &str| {
        let binding = format!(r#"{{"profile":"p","overload":{block}}}"#);
        match spec_with_binding(&binding).validate().err() {
            Some(SpecError::BadField {
                path,
                value,
                reason,
            }) => (path, value, reason),
            other => panic!("{block} validated as {other:?}"),
        }
    };
    for (block, field, value) in [
        (r#"{"waiting_requests":8}"#, "waiting_requests", "8"),
        (r#"{"waiting_requests":0}"#, "waiting_requests", "0"),
        (r#"{"waiting_requests":300}"#, "waiting_requests", "300"),
        (
            r#"{"enabled":true,"waiting_requests":32}"#,
            "waiting_requests",
            "32",
        ),
        (
            r#"{"enabled":false,"waiting_requests":3}"#,
            "waiting_requests",
            "3",
        ),
        (r#"{"token_usage":0.8}"#, "token_usage", "0.8"),
        (r#"{"token_usage":1.5}"#, "token_usage", "1.5"),
        (r#"{"token_usage":0}"#, "token_usage", "0"),
        (r#"{"token_usage":-0.5}"#, "token_usage", "-0.5"),
        (
            r#"{"enabled":true,"token_usage":0.9}"#,
            "token_usage",
            "0.9",
        ),
        (
            r#"{"enabled":false,"token_usage":0.5}"#,
            "token_usage",
            "0.5",
        ),
        (
            r#"{"waiting_requests":32,"token_usage":0.9,"shed_when_all_vetoed":true}"#,
            "waiting_requests",
            "32",
        ),
        (
            r#"{"enabled":false,"waiting_requests":32,"token_usage":0.9}"#,
            "waiting_requests",
            "32",
        ),
    ] {
        assert_eq!(
            refused(block),
            (
                format!("bindings[0].overload.{field}"),
                value.to_owned(),
                STATED
            ),
            "{block}"
        );
    }
    // The refusal as a document's writer reads it.
    let named = spec_with_binding(r#"{"profile":"p","overload":{"token_usage":0.9}}"#);
    assert_eq!(
        named.validate().err().map(|refusal| refusal.to_string()),
        Some(format!(
            "bindings[0].overload.token_usage = 0.9 is not {STATED}"
        ))
    );
}
