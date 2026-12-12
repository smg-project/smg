//! Cases of bindings in a spec: the start built by hand, the rules
//! checked in shape and by the build, a canary's profiles, the view's
//! routing key block, the matchers, a tenant and a priority band, and
//! an overload block.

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
        let mut spec = spec_with_binding(block);
        if let Some(p) = spec.profiles.get_mut("p") {
            p.filter.push("not-overloaded".into());
        }
        assert!(spec.validate().is_ok(), "{block}");
    }

    let sessions = spec_with_rule(
        r#""profile":"p""#,
        r#"{"sticky_header":"x-session-id","ttl_s":600,"assignment":"min_load"}"#,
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
        spec_with_rule(r#""profile":"p""#, r#"{"sticky_header":"x-other"}"#)
            .validate()
            .err(),
        Some(SpecError::HeaderNotAllowed {
            path: "sessions.sticky.sticky_header".into(),
            name: "x-other".into()
        })
    );
    assert_eq!(
        bad_field(&spec_with_rule(
            r#""profile":"p""#,
            r#"{"sticky_header":"x-session-id","headers":["x-session-id"],"ttl_s":0}"#
        )),
        "sessions.sticky.ttl_s"
    );
    assert_eq!(
        bad_field(&spec_with_rule(
            r#""profile":"p""#,
            r#"{"sticky_header":"x-session-id","headers":["x-request-id"]}"#
        )),
        "sessions.sticky.sticky_header"
    );
    assert_eq!(
        bad_field(&spec_with_rule(
            r#""profile":"p""#,
            r#"{"sticky_header":"x-session-id","inflight_cap":0}"#
        )),
        "sessions.sticky.inflight_cap"
    );
    // A sweep for ever under a finite idle time would never forget a key.
    assert_eq!(
        spec_with_rule(
            r#""profile":"p""#,
            r#"{"sticky_header":"x-session-id","ttl_s":600,"sweep_s":4294967295}"#
        )
        .validate()
        .err(),
        Some(SpecError::BadField {
            path: "sessions.sticky.sweep_s".into(),
            value: "4294967295".into(),
            reason: "finite while ttl_s is",
        })
    );
    // An idle time for ever keeps every key and sweeps nothing, whatever
    // the sweep says; a finite pair maps to the rule in microseconds.
    let rule = |sessions: &str| {
        spec_with_rule(
            r#""profile":"p""#,
            &format!(r#"{{"sticky_header":"x-session-id",{sessions}}}"#),
        )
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
        not_in_build(&spec_with_rule(
            r#""profile":"p""#,
            r#"{"sticky_header":"x-session-id","issue_session_id":true}"#
        )),
        (
            "sessions.sticky.issue_session_id".to_string(),
            "issuing a session id"
        )
    );
    // A rule names its key's header, or the spec names `view.routing_key`.
    assert_eq!(
        spec_with_rule(r#""profile":"p""#, r#"{"ttl_s":1}"#)
            .validate()
            .err(),
        Some(SpecError::BadSessions {
            index: 0,
            rule: "sticky".into(),
            name: "sticky_header",
            reason: "named while the spec names no view.routing_key",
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
    // A pair's canary names its profiles by side.
    let pair = format!(r#"{{"plan":"pd-pair","profile":{{"prefill":"p","decode":"p"}},{canary}}}"#);
    assert_eq!(
        spec_with_binding(&pair).validate().err(),
        Some(SpecError::CanaryProfiles {
            path: "bindings[0].canary".into(),
            fault: Box::new(SpecError::ProfileUnderPlan {
                index: 0,
                plan: "pd-pair",
            }),
        })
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
}

/// A canary uses the same profile form as its binding. A side left out
/// keeps the binding's profile. A form the plan refuses names the field
/// under the canary. A host that decides a later decode from the first
/// decision can run the canary on a pair or an encode request.
#[test]
fn a_canary_names_its_profiles_as_its_binding_does() {
    let single =
        |canary: &str| spec_with_binding(&format!(r#"{{"profile":"p","canary":{canary}}}"#));
    let pair = |canary: &str| {
        let sides = r#""plan":"pd-pair","profile":{"prefill":"p","decode":"p"}"#;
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
    let taken = single(r#"{"profile":"q","percent":5}"#);
    assert_eq!(taken.validate().err(), None);
    let sentence =
        "bindings[0].canary: the single plan takes one profile's name, not a map by side";
    for sides in [r#"{"single":"q"}"#, r#"{"prefill":"q"}"#] {
        let sided = single(&format!(r#"{{"profile":{sides},"percent":5}}"#));
        assert_eq!(said(&sided), (sentence.to_owned(), at(".profile")));
    }
    let missing = serde_json::from_str::<CanarySpec>(r#"{"percent":5}"#)
        .expect_err("the profile is required");
    assert!(missing.to_string().contains("missing field `profile`"));
    let unnamed = single(r#"{"profile":"","percent":5}"#);
    let (path, name) = (at(".profile"), String::new());
    assert_eq!(
        unnamed.validate().err(),
        Some(SpecError::UnknownProfileAt { path, name })
    );
    // Under `pd-pair`: by side, either side or both, over a catalog that
    // says a later decode is handed its pair's first decision. The stock
    // table does not say it, and refuses each by the canary's path.
    let says = StageRegistry::builtin().following_first_decisions();
    for sides in [
        r#"{"prefill":"q"}"#,
        r#"{"decode":"q"}"#,
        r#"{"prefill":"q","decode":"q"}"#,
    ] {
        let taken = pair(&format!(r#"{{"profile":{sides},"percent":5}}"#));
        assert_eq!(taken.validate_in(&says, &[]).err(), None, "{sides}");
        let lacks = "a canary under the pd-pair plan";
        assert_eq!(not_in_build(&taken), (at(""), lacks), "{sides}");
    }
    // The form is checked before the name is looked up.
    let alone = r#"{"profile":"q","percent":5}"#;
    let sentence =
        "bindings[0].canary: the pd-pair plan takes a profile for each side, not one name";
    for canary in [alone, r#"{"profile":"nope","percent":5}"#] {
        assert_eq!(said(&pair(canary)), (sentence.to_owned(), at(".profile")));
    }
    let unknown = pair(r#"{"profile":{"left":"q"},"percent":5}"#);
    let sentence = r#"bindings[0].canary: profile names an unknown side "left""#;
    assert_eq!(said(&unknown), (sentence.to_owned(), at(".profile.left")));
    let other = pair(r#"{"profile":{"encode":"q"},"percent":5}"#);
    let sentence = r#"bindings[0].canary: the pd-pair plan has no "encode" side"#;
    assert_eq!(said(&other), (sentence.to_owned(), at(".profile.encode")));
    let unnamed = pair(r#"{"profile":{},"percent":5}"#);
    let sentence = "bindings[0].canary: names no profile";
    assert_eq!(said(&unnamed), (sentence.to_owned(), at(".profile")));
    // A side's profile is found by its own path.
    let lost = pair(r#"{"profile":{"decode":"nope"},"percent":5}"#);
    assert_eq!(
        lost.validate().err(),
        Some(SpecError::UnknownProfileAt {
            path: at(".profile.decode"),
            name: "nope".into(),
        })
    );
    // Under `epd` the canary names its pair's two sides and its encode
    // side: any one of the three or several, over the same catalog. The
    // stock table refuses each by the canary's path.
    let sides = r#""plan":"epd","profile":{"encode":"p","prefill":"p","decode":"p"}"#;
    let epd = |canary: &str| spec_with_binding(&format!(r#"{{{sides},"canary":{canary}}}"#));
    let lacks = "a canary under the epd plan";
    for sides in [
        r#"{"prefill":"q"}"#,
        r#"{"decode":"q"}"#,
        r#"{"prefill":"q","decode":"q"}"#,
        r#"{"encode":"q"}"#,
        r#"{"encode":"q","decode":"q"}"#,
    ] {
        let taken = epd(&format!(r#"{{"profile":{sides},"percent":5}}"#));
        assert_eq!(taken.validate_in(&says, &[]).err(), None, "{sides}");
        assert_eq!(not_in_build(&taken), (at(""), lacks), "{sides}");
    }
    // The encode side's profile is found by its own path, as each side's
    // is. A name is looked up ahead of what a build lacks, so the stock
    // table answers the same.
    let lost = epd(r#"{"profile":{"encode":"nope"},"percent":5}"#);
    let unknown = || SpecError::UnknownProfileAt {
        path: at(".profile.encode"),
        name: "nope".into(),
    };
    assert_eq!(lost.validate_in(&says, &[]).err(), Some(unknown()));
    assert_eq!(lost.validate().err(), Some(unknown()));
    // No rule places an item. So a picker that leaves the placement to the
    // sessions rule is refused on the canary's encode side, by that side's
    // path, as on the binding's own.
    let mut ruled = epd(r#"{"profile":{"encode":"sticky"},"percent":5}"#);
    let mut sticky = ruled.profiles["q"].clone();
    sticky.pick = "manual".into();
    ruled.profiles.insert("sticky".into(), sticky);
    let (path, what) = (
        at(".profile.encode"),
        "a picker that places by the sessions rule on the encode side",
    );
    let refused = ruled.validate_in(&says, &[]).err();
    assert_eq!(refused, Some(SpecError::NotInBuild { path, what }));
    // A canary by tenants under `epd` is taken as a pair's is, over a
    // catalog that states a request's tenant: an encode request states its
    // caller as a pair does. Over a catalog that states none, the list is
    // refused by its own path, as under every plan.
    let listed = r#"{"profile":{"decode":"q"},"tenants":["acme"]}"#;
    let (path, what) = (at(".tenants"), "a canary by tenants");
    let refused = epd(listed).validate_in(&says, &[]).err();
    assert_eq!(refused, Some(SpecError::NotInBuild { path, what }));
    let stated = StageRegistry::builtin().following_first_decisions();
    let stated = stated.stating_tenants();
    assert_eq!(epd(listed).validate_in(&stated, &[]).err(), None);
    assert_eq!(pair(listed).validate_in(&stated, &[]).err(), None);
    // The list is a lack the check notes: a fault of the document's shape
    // answers ahead of it, as ahead of every `epd` canary before.
    let stray = r#"{"profile":{"decode":"nope"},"tenants":["acme"]}"#;
    let (path, name) = (at(".profile.decode"), "nope".to_owned());
    let refused = epd(stray).validate_in(&says, &[]).err();
    assert_eq!(refused, Some(SpecError::UnknownProfileAt { path, name }));
    // A scalar profile is refused under either sided plan, even if the host follows pairs.
    let sentence = "bindings[0].canary: the epd plan takes a profile for each side, not one name";
    assert_eq!(said(&epd(alone)), (sentence.to_owned(), at(".profile")));
    let scalar = pair(alone);
    assert_eq!(
        scalar.validate_in(&says, &[]).err(),
        scalar.validate().err()
    );
    // The stock table takes a canary of one profile on a `single` binding.
    let share = single(r#"{"profile":"q","percent":5}"#);
    assert_eq!(share.validate().err(), None);
    // A side's profile that reads another column than its live side's pool
    // carries is refused by that side's path.
    let mut apart = pair(r#"{"profile":{"decode":"c"},"percent":5}"#);
    let preset = PolicySpec::preset("cache_aware").expect("a built-in preset");
    let reads_rows = preset.profiles.into_values().next();
    apart
        .profiles
        .insert("c".into(), reads_rows.expect("the preset's profile"));
    let (path, what) = (
        at(".profile.decode"),
        "a canary profile that reads affinity rows of its own on a pair's side",
    );
    let refused = apart.validate_in(&says, &[]).err();
    assert_eq!(refused, Some(SpecError::NotInBuild { path, what }));
}

/// The view's `routing_key` block names one to eight session sources,
/// each a header outside the credential names or the request's own id,
/// each once, with a byte cap inside the schema's. Client and target
/// sources have their own bounds. Beside the block a sessions rule names
/// no header of its own.
#[test]
fn a_routing_key_block_is_checked_in_shape() {
    let block = |block: &str| spec_with_view(&format!(r#"{{"routing_key":{block}}}"#)).validate();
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
            "view.routing_key.sources = 0 entries is not a list of one to eight sources",
        ),
        (
            nine.as_str(),
            "view.routing_key.sources = 9 entries is not a list of one to eight sources",
        ),
        (
            five.as_str(),
            "view.routing_key.sources = 5 client entries is not a list of four client sources at most",
        ),
        (
            r#"{"sources":[{}]}"#,
            "view.routing_key.sources[0] = neither is not one of header and rid",
        ),
        (
            r#"{"sources":[{"header":"x-a","rid":true}]}"#,
            "view.routing_key.sources[0] = both is not one of header and rid",
        ),
        (
            r#"{"sources":[{"header":"X-A"}]}"#,
            "view.routing_key.sources[0].header = X-A is not a lowercase header name",
        ),
        (
            r#"{"sources":[{"header":"authorization"}]}"#,
            "view.routing_key.sources[0].header: header \"authorization\" is on the deny-list",
        ),
        (
            r#"{"sources":[{"header":"x-a"},{"header":"x-a"}]}"#,
            "view.routing_key.sources[1]: \"x-a\" appears twice",
        ),
        (
            r#"{"sources":[{"rid":true},{"rid":true}]}"#,
            "view.routing_key.sources[1]: \"rid\" appears twice",
        ),
        (
            r#"{"sources":[{"rid":true,"max_bytes":0}]}"#,
            "view.routing_key.sources[0].max_bytes = 0 is not between 1 and 8192",
        ),
        (
            r#"{"sources":[{"rid":true,"max_bytes":8193}]}"#,
            "view.routing_key.sources[0].max_bytes = 8193 is not between 1 and 8192",
        ),
    ] {
        assert_eq!(refused(text), message);
    }
    // A host's own denied name, its tenant header, is refused as a
    // credential is.
    let tenant = spec_with_view(r#"{"routing_key":{"sources":[{"header":"x-tenant-id"}]}}"#);
    assert!(tenant.validate().is_ok());
    assert_eq!(
        tenant.validate_with(&["x-tenant-id"]).err(),
        Some(SpecError::DeniedHeader {
            path: "view.routing_key.sources[0].header".to_string(),
            name: "x-tenant-id".to_string(),
        })
    );
    // A client source is a header read whole.
    let client = |source: &str| block(&format!(r#"{{"sources":[{source}]}}"#)).err();
    assert_eq!(
        client(r#"{"header":"x-a"},{"header":"cookie","client":true}"#),
        None
    );
    // Client sources alone are no block: a sessions rule beside the
    // block would have no source of a session's key.
    assert_eq!(
        client(r#"{"header":"cookie","client":true}"#).map(|refused| refused.to_string()),
        Some(
            "view.routing_key.sources = client entries alone is not a list of one to eight sources"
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
                Some(SpecError::BadField { path, .. }) if path == "view.routing_key.sources[0].client"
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
                "view.routing_key.sources = a target entry and no source of a key is not a list of one to eight sources"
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
            "view.routing_key.sources = 2 target entries is not a list of one target source at most"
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
                Some(SpecError::BadField { path, .. }) if path == "view.routing_key.sources[0].target"
            ),
            "{refused}"
        );
    }
    // One spelling or the other beside a sessions rule.
    let beside = |sessions: &str| {
        spec_with_session_sources(sessions, r#"{"rid":true}"#)
            .validate()
            .err()
    };
    assert_eq!(beside(r#"{"ttl_s":600}"#), None);
    let spelled_twice = || {
        Some(SpecError::BadField {
            path: "sessions.sticky.sticky_header".into(),
            value: "x-session-id".into(),
            reason: "left out while the spec names view.routing_key",
        })
    };
    assert_eq!(
        beside(r#"{"sticky_header":"x-session-id"}"#),
        spelled_twice()
    );
    // A rule that no binding names is held to the same word: a check of
    // the spec says so before a binding follows the rule.
    let rule = r#"{"sticky_header":"x-session-id"}"#;
    let mut unused = spec_with_session_sources(rule, r#"{"rid":true}"#);
    unused.bindings[0].sessions = None;
    assert_eq!(unused.validate().err(), spelled_twice());
    // A rule that lists `headers` alone is refused at the rule, whatever
    // the view names: no binding can follow it.
    assert_eq!(
        beside(r#"{"headers":["x-session-id"]}"#),
        Some(SpecError::BadField {
            path: "sessions.sticky.headers".into(),
            value: r#"["x-session-id"]"#.into(),
            reason: "left out while the rule names no sticky_header",
        })
    );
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
        spec_with_binding(r#"{"profile":"p","labels":["large","large"]}"#)
            .validate()
            .err(),
        Some(SpecError::Duplicate {
            path: "bindings[0].labels".into(),
            name: "large".into()
        })
    );
    assert_eq!(
        not_in_build(&spec_with_binding(r#"{"profile":"p","labels":["large"]}"#)).1,
        "holding a binding's workers to labels"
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

/// How the stock catalog refuses a document of one binding written in YAML
/// over `profiles`, or none where it loads.
fn overload_refusal(binding: &str, profiles: &str) -> Option<SpecError> {
    overload_refusal_in(&STOCK, &[binding], profiles)
}

fn overload_refusal_in(
    catalog: &StageRegistry,
    bindings: &[&str],
    profiles: &str,
) -> Option<SpecError> {
    let bindings: String = bindings.iter().map(|b| format!("  - {b}\n")).collect();
    let text = format!("apiVersion: smg.policy/v1\nbindings:\n{bindings}profiles:\n{profiles}");
    let spec: PolicySpec = serde_yaml::from_str(&text).expect("a document");
    spec.validate_in(catalog, &[]).err()
}

fn lacking(index: usize, profile: &str) -> SpecError {
    SpecError::OverloadWithoutFilter {
        index,
        profile: profile.to_owned(),
    }
}

/// `chat` lists the filter and `spare` does not.
const CHAT_AND_SPARE: &str = "  chat:\n    filter: [not-overloaded]\n    pick: round-robin\n  \
                              spare:\n    pick: random\n";

#[test]
fn an_overload_block_that_is_on_is_refused_where_its_profile_lists_no_not_overloaded() {
    let binding = "{ profile: chat, overload: { enabled: true, shed_when_all_vetoed: false } }";
    let refused = overload_refusal(binding, "  chat:\n    pick: round-robin\n");
    assert_eq!(refused, Some(lacking(0, "chat")));
    assert_eq!(
        refused.map(|refusal| refusal.to_string()),
        Some(
            "bindings[0].overload asks for the decision's overload veto, which only the \
             `not-overloaded` filter applies, and profiles.chat.filter does not list it: add \
             `not-overloaded` there, or set the block's `enabled` and `shed_when_all_vetoed` \
             to false"
                .to_owned()
        )
    );
}

#[test]
fn an_overload_block_loads_where_its_profile_lists_not_overloaded() {
    for block in [
        "{}",
        "{ shed_when_all_vetoed: true }",
        "{ enabled: false, shed_when_all_vetoed: true }",
    ] {
        let binding = format!("{{ profile: chat, overload: {block} }}");
        let profiles = "  chat:\n    filter: [healthy, not-overloaded]\n    pick: round-robin\n";
        assert_eq!(overload_refusal(&binding, profiles), None, "{block}");
    }
}

/// With the switch off a worker's own thresholds still veto, and the shed
/// word acts only where the filter's veto empties a pool.
#[test]
fn a_block_that_sheds_with_the_switch_off_is_refused_without_the_filter() {
    let binding = "{ profile: chat, overload: { enabled: false, shed_when_all_vetoed: true } }";
    let refused = overload_refusal(binding, "  chat:\n    pick: round-robin\n");
    assert_eq!(refused, Some(lacking(0, "chat")));
}

#[test]
fn a_binding_with_no_block_or_a_block_switched_off_loads_without_the_filter() {
    for binding in [
        "{ profile: chat }",
        "{ profile: chat, overload: { enabled: false } }",
        "{ profile: chat, overload: { enabled: false, shed_when_all_vetoed: false } }",
    ] {
        let profiles = "  chat:\n    pick: round-robin\n";
        assert_eq!(overload_refusal(binding, profiles), None, "{binding}");
    }
}

/// A request is decided by its binding's profile, its canary's, or under
/// `override: allowed` by any profile but a shadow. A shadow decides none.
#[test]
fn an_overload_block_that_is_on_needs_the_filter_in_each_profile_a_request_can_be_decided_by() {
    let on = "overload: { shed_when_all_vetoed: true }";
    let refused = |rest: &str| {
        overload_refusal(
            &format!("{{ profile: chat, {on}, {rest} }}"),
            CHAT_AND_SPARE,
        )
    };
    assert_eq!(
        refused("canary: { profile: spare, percent: 5 }"),
        Some(lacking(0, "spare"))
    );
    assert_eq!(refused("shadow: spare"), None);
    assert_eq!(refused("override: locked"), None);
    // The stock catalog takes no profile name: that refusal comes first.
    assert!(matches!(
        refused("override: allowed"),
        Some(SpecError::NotInBuild { path, .. }) if path == "bindings[0].override"
    ));
    #[cfg(feature = "in-process")]
    {
        let naming = StageRegistry::builtin().naming_profiles();
        let binding = format!("{{ profile: chat, {on}, override: allowed }}");
        let named = overload_refusal_in(&naming, &[&binding], CHAT_AND_SPARE);
        assert_eq!(named, Some(lacking(0, "spare")));
    }
}

#[test]
fn a_pairs_sides_and_a_canarys_sides_each_need_the_filter() {
    let pair = "plan: pd-pair, profile: { prefill: chat, decode: spare }";
    let decode = format!("{{ {pair}, overload: {{}} }}");
    assert_eq!(
        overload_refusal(&decode, CHAT_AND_SPARE),
        Some(lacking(0, "spare"))
    );
    let canary = "{ plan: pd-pair, profile: { prefill: chat, decode: chat }, overload: {}, \
                  canary: { profile: { decode: spare }, percent: 5 } }";
    // A pair's canary runs under a host that follows first decisions.
    let follows = StageRegistry::builtin().following_first_decisions();
    assert_eq!(
        overload_refusal_in(&follows, &[canary], CHAT_AND_SPARE),
        Some(lacking(0, "spare"))
    );
}

#[test]
fn of_two_bindings_that_lack_the_filter_the_first_is_named() {
    let bindings = [
        "{ match: { model: a }, profile: spare, overload: {} }",
        "{ profile: spare, overload: {} }",
    ];
    let refused = overload_refusal_in(&STOCK, &bindings, CHAT_AND_SPARE);
    assert_eq!(refused, Some(lacking(0, "spare")));
}

/// The binding can name a profile where the document naming it there builds.
#[cfg(feature = "in-process")]
#[test]
fn under_override_allowed_a_profile_needs_the_filter_where_the_binding_can_name_it() {
    let naming = StageRegistry::builtin().naming_profiles();
    let on = "overload: { shed_when_all_vetoed: true }, override: allowed";
    let single = format!("{{ profile: chat, {on}, shadow: spare }}");
    let extra = format!("{CHAT_AND_SPARE}  extra:\n    pick: random\n");
    // `manual` leaves a side to the sessions rule, so a pair can name it
    // only where the rule covers both sides.
    let pair = format!(
        "{{ plan: pd-pair, profile: {{ prefill: chat, decode: chat }}, sessions: sticky, {on} }}"
    );
    let manual = "  chat:\n    filter: [not-overloaded]\n    pick: random\n  \
                  sticky:\n    pick: manual\n";
    let rule = |sides: &str| {
        format!(
            "view: {{ headers: [x-session-id] }}\nsessions:\n  \
             sticky: {{ sticky_header: x-session-id, sides: {sides} }}\n"
        )
    };
    for (head, binding, profiles, refused) in [
        // A shadow is no live profile: no request is decided by it.
        (String::new(), &single, CHAT_AND_SPARE, None),
        (
            String::new(),
            &single,
            extra.as_str(),
            Some(lacking(0, "extra")),
        ),
        (rule("[prefill]"), &pair, manual, None),
        (
            rule("[prefill, decode]"),
            &pair,
            manual,
            Some(lacking(0, "sticky")),
        ),
    ] {
        let text = format!(
            "apiVersion: smg.policy/v1\n{head}bindings:\n  - {binding}\nprofiles:\n{profiles}"
        );
        let spec: PolicySpec = serde_yaml::from_str(&text).expect("a document");
        assert_eq!(spec.validate_in(&naming, &[]).err(), refused, "{text}");
    }
}

/// Rows: a document, the names each binding can take (`false`: its own), the builds.
#[cfg(feature = "in-process")]
#[test]
fn the_names_a_binding_can_take_are_asked_of_the_submitted_document_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::document::applied::AppliedSpec;

    let builds = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&builds);
    let catalog = StageRegistry::builtin()
        .naming_profiles()
        .judged_by(move |_| {
            counted.fetch_add(1, Ordering::Relaxed);
            Ok(())
        });
    let yaml = |head: &str, binding: &str, profiles: &str| -> PolicySpec {
        let text = format!(
            "apiVersion: smg.policy/v1\ngeneration: 1\n{head}bindings:\n  - {binding}\n\
             profiles:\n{profiles}"
        );
        serde_yaml::from_str(&text).expect("a document")
    };
    let on = "overload: { shed_when_all_vetoed: true }, override: allowed";
    let extra =
        format!("{CHAT_AND_SPARE}  extra:\n    filter: [not-overloaded]\n    pick: random\n");
    let shadowed = yaml(
        "",
        &format!("{{ profile: chat, {on}, shadow: spare }}"),
        &extra,
    );
    // `manual` leaves the decode side to a rule that covers only prefill,
    // so the pair cannot name `sticky`.
    let pair = yaml(
        "view: { headers: [x-session-id] }\nsessions:\n  \
         sticky: { sticky_header: x-session-id, sides: [prefill] }\n",
        &format!(
            "{{ plan: pd-pair, profile: {{ prefill: chat, decode: chat }}, sessions: sticky, {on} }}"
        ),
        "  chat:\n    filter: [not-overloaded]\n    pick: random\n  \
         sticky:\n    pick: manual\n  extra:\n    filter: [not-overloaded]\n    pick: random\n",
    );
    // Long prompts under the preset's profile, which sheds; the rest under
    // `alike`, that profile less its last scorer. `apart` filters by health
    // alone and reads the holders by rows of its own, so neither binding
    // can name it beside the other's profile: the document stands.
    let mut matched = PolicySpec::preset("cache_aware").expect("a built-in preset");
    matched.generation = 1;
    let Some(ProfileNames::One(own)) = matched.bindings[0].profile.clone() else {
        panic!("expected one profile");
    };
    let held = matched.profiles[&own].clone();
    let mut alike = held.clone();
    assert!(alike.score.pop().is_some());
    let mut apart = held;
    apart.filter.truncate(1);
    let mut turns = alike.clone();
    turns.score.clear();
    matched.profiles.insert("alike".to_owned(), alike);
    matched.profiles.insert("apart".to_owned(), apart);
    matched.profiles.insert("turns".to_owned(), turns);
    let bindings = format!(
        r#"[{{ "match": {{ "model": "*", "prompt_tokens": {{ "min": 8 }} }},
              "profile": "{own}", "override": "allowed", "overload": {{}} }},
            {{ "match": {{ "model": "*" }}, "profile": "alike", "override": "allowed" }}]"#
    );
    matched.bindings = serde_json::from_str(&bindings).expect("two bindings");

    for (label, document, names, built) in [
        // A shadow is no name, and its document is not built.
        (
            "shadow",
            &shadowed,
            vec![(0, "chat", false), (0, "extra", true)],
            2,
        ),
        // The submitted document is built and asked of `sticky`; `extra` is
        // built once more, and `sticky`, which lacks the filter, is not.
        (
            "pair",
            &pair,
            vec![(0, "chat", false), (0, "extra", true)],
            3,
        ),
        (
            "two bindings",
            &matched,
            vec![
                (0, "alike", true),
                (0, own.as_str(), false),
                (0, "turns", true),
                (1, "alike", false),
                (1, own.as_str(), true),
                (1, "turns", true),
            ],
            7,
        ),
    ] {
        builds.store(0, Ordering::Relaxed);
        let mut applied = AppliedSpec::validate_in(document, &catalog, &[])
            .unwrap_or_else(|refusal| panic!("{label}: {refusal}"));
        let mut taken: Vec<_> = applied
            .take_named()
            .into_iter()
            .map(|named| (named.binding, named.name, named.spec.is_some()))
            .collect();
        taken.sort();
        let mut names: Vec<_> = names
            .into_iter()
            .map(|(at, name, spec)| (at, Box::<str>::from(name), spec))
            .collect();
        names.sort();
        assert_eq!(taken, names, "{label}");
        assert_eq!(builds.load(Ordering::Relaxed), built, "{label}");
    }
}

/// A profile the check could not name stays out when the judge takes it later.
#[cfg(feature = "in-process")]
#[test]
fn a_name_installed_for_an_overload_block_lists_the_filter_whatever_the_judge_said_first() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::document::applied::AppliedSpec;

    let refused_once = Arc::new(AtomicBool::new(false));
    let seen = Arc::clone(&refused_once);
    let catalog = StageRegistry::builtin()
        .naming_profiles()
        .judged_by(move |document| {
            let profile = &document.bindings[0].profile;
            let spare = matches!(profile, Some(ProfileNames::One(name)) if name == "spare");
            if spare && !seen.swap(true, Ordering::Relaxed) {
                return Err(SpecError::Kind("not yet".to_owned()));
            }
            Ok(())
        });
    let text = format!(
        "apiVersion: smg.policy/v1\ngeneration: 1\nbindings:\n  - {{ profile: chat, \
         overload: {{}}, override: allowed }}\nprofiles:\n{CHAT_AND_SPARE}"
    );
    let document: PolicySpec = serde_yaml::from_str(&text).expect("a document");
    let mut applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("it validates");
    assert!(refused_once.load(Ordering::Relaxed));
    let names: Vec<_> = applied
        .take_named()
        .into_iter()
        .map(|named| (named.name, named.spec.is_some()))
        .collect();
    assert_eq!(names, [(Box::<str>::from("chat"), false)]);
}

/// Rows: the bindings, the binding named on, the name, whether its document builds.
#[cfg(feature = "in-process")]
#[test]
fn a_named_profile_is_asked_the_overload_rule_of_its_binding_alone() {
    let naming = StageRegistry::builtin().naming_profiles();
    let on = "{ profile: chat, overload: {}, override: allowed }";
    let off = "{ match: { model: a }, profile: chat, override: allowed }";
    let other_lacks = "{ profile: spare, overload: {} }";
    let profiles =
        format!("{CHAT_AND_SPARE}  extra:\n    filter: [not-overloaded]\n    pick: random\n");
    for (bindings, at, name, built) in [
        (vec![on], 0, "spare", false),
        (vec![on], 0, "extra", true),
        (vec![off], 0, "spare", true),
        (vec![off, other_lacks], 0, "extra", true),
        (vec![off, other_lacks], 0, "spare", true),
    ] {
        let bindings: String = bindings.iter().map(|b| format!("  - {b}\n")).collect();
        let text = format!("apiVersion: smg.policy/v1\nbindings:\n{bindings}profiles:\n{profiles}");
        let spec: PolicySpec = serde_yaml::from_str(&text).expect("a document");
        let named = spec.named_build(at, name, &naming, &[]);
        assert_eq!(named.is_some(), built, "{name} on {at} of\n{text}");
    }
}
