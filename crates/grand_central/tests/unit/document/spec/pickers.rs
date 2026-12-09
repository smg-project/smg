//! Cases of the pickers and the sessions rules of a spec: the manual
//! preset and its picker under each plan, a rule that issues a session
//! id, a binding that allows an override, the pickers of the first
//! version and the tempered one.

use super::*;

/// One profile for every assignment: the `manual` preset's picker
/// leaves the placement to the binding's rule, the rule names the
/// classic default, and each other assignment is that one field and
/// validates. The recorded rows hold where each one places. The built
/// engine answers each rule with the assignment the document names:
/// under this picker it places a `delegate` by the fewest in flight,
/// and a reader of the binding still reads `delegate`.
#[test]
fn the_manual_preset_is_one_profile_for_every_assignment() {
    let mut spec = PolicySpec::preset("manual").expect("the preset");
    let pick = spec.profiles.get("manual").map(|p| p.pick.name());
    assert_eq!(pick, Some("manual"));
    let default = spec
        .bindings
        .first()
        .and_then(|b| b.sessions.as_ref())
        .map(|rule| rule.assignment);
    assert_eq!(default, Some(Assignment::Random), "the classic default");
    for assignment in [
        Assignment::Random,
        Assignment::MinLoad,
        Assignment::MinGroup,
        Assignment::Delegate,
    ] {
        let rule = spec
            .bindings
            .first_mut()
            .and_then(|b| b.sessions.as_mut())
            .expect("the preset's sessions rule");
        rule.assignment = assignment;
        let engine = spec.validate().expect("every assignment validates");
        assert_eq!(
            engine.needs().active_sessions,
            assignment == Assignment::MinGroup,
            "{assignment:?}"
        );
        let read_back = engine
            .binding("m", Phase::Single)
            .and_then(|binding| binding.sessions)
            .map(|rule| rule.assignment);
        assert_eq!(read_back, Some(assignment), "read back as declared");
    }
}

/// The `manual` preset's whole rule, as the gateway's keyed policy runs
/// today: the routing-key header as the session key and the view's one
/// header, no header list of the rule's own, four hours of idle time
/// swept each minute, a random assignment, no in-flight cap, no session
/// id issued, the first worker back in the lead.
#[test]
fn the_manual_preset_states_its_whole_rule() {
    let spec = PolicySpec::preset("manual").expect("the preset");
    let rule = spec
        .bindings
        .first()
        .and_then(|b| b.sessions.as_ref())
        .expect("the preset's sessions rule");
    assert_eq!(
        *rule,
        SessionsSpec {
            sticky_header: "x-smg-routing-key".into(),
            headers: vec![],
            ttl_s: 14_400,
            sweep_s: 60,
            assignment: Assignment::Random,
            inflight_cap: u16::MAX,
            issue_session_id: false,
            recovery: Recovery::Original,
            rule_placed: RulePlaced::Told,
            sides: None,
        }
    );
    assert_eq!(spec.view.headers, ["x-smg-routing-key"]);
}

/// The manual picker places by a sessions rule, and a rule runs under
/// the single plan and on the two sides of a pair, and places no item.
/// So on the encode side of `epd` the profile is refused, with the side
/// that names it, whatever the pair's two sides run. The built picker
/// answers, so any picker that leaves the placement to the rule is
/// refused the same way.
#[test]
fn the_manual_picker_on_the_encode_side_of_epd_is_not_in_this_build() {
    for (prefill, decode) in [("q", "q"), ("sticky", "sticky")] {
        let epd = doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1",
                "profiles":{{"q":{{"pick":"random"}},"sticky":{{"pick":"manual"}}}},
                "bindings":[{{"plan":"epd",
                  "profile":{{"encode":"sticky","prefill":"{prefill}","decode":"{decode}"}}}}]}}"#
        ));
        assert_eq!(
            not_in_build(&epd),
            (
                "bindings[0].profile.encode".to_string(),
                "a picker that places by the sessions rule on the encode side"
            ),
            "{prefill} and {decode}"
        );
    }
    // Each profile whose picker leaves the placement to the rule is
    // refused there, the second of two by name as the first, beside the
    // other on the prefill side.
    for (encode, prefill) in [("held", "sticky"), ("sticky", "held")] {
        let epd = doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1",
                "profiles":{{"held":{{"pick":"manual"}},"q":{{"pick":"random"}},
                            "sticky":{{"pick":"manual"}}}},
                "bindings":[{{"plan":"epd",
                  "profile":{{"encode":"{encode}","prefill":"{prefill}","decode":"q"}}}}]}}"#
        ));
        assert_eq!(
            not_in_build(&epd),
            (
                "bindings[0].profile.encode".to_string(),
                "a picker that places by the sessions rule on the encode side"
            ),
            "{encode} on the encode side"
        );
    }
    // On a side of a pair the same profile validates, and so it does
    // under the single plan, here with no rule; the preset is the
    // profile with one.
    let pair = doc(r#"{"apiVersion":"smg.policy/v1",
            "profiles":{"q":{"pick":"random"},"sticky":{"pick":"manual"}},
            "bindings":[{"plan":"pd-pair","profile":{"prefill":"q","decode":"sticky"}}]}"#);
    assert!(pair.validate().is_ok());
    let single = doc(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"sticky":{"pick":"manual"}},"bindings":[{"profile":"sticky"}]}"#,
    );
    assert!(single.validate().is_ok());
}

/// A sessions rule that says `issue_session_id` validates in the build of a
/// host that issues session ids, as its catalog says
/// (`StageRegistry::issuing_session_ids`). There a header of the
/// binding's key takes an id's 32 bytes, or the rule is refused by name.
/// The target's header takes none, where it is a source of the key too.
/// A build without the engine over worker lists has no value that
/// issues an id, and no catalog that says so.
///
/// A host that issues none refuses the word at its path, in the words it
/// was refused in before, whatever the binding's key reads. The stock
/// catalog is such a host's.
#[test]
fn issue_session_id_runs_in_the_build_of_a_host_that_issues_ids() {
    let ruled = |rules: &str| spec_with_binding(&format!(r#"{{"profile":"p",{rules}}}"#));
    let own = r#""sessions":{"sticky_header":"x-session-id","issue_session_id":true}"#;
    let block = |sources: &str| {
        format!(r#""routing_key":{{"sources":[{sources}]}},"sessions":{{"issue_session_id":true}}"#)
    };
    let behind = block(r#"{"header":"x-conversation"},{"rid":true}"#);
    let headless = [
        r#"{"rid":true}"#,
        r#"{"header":"x-conversation","max_bytes":31}"#,
        r#"{"rid":true},{"header":"x-forwarded-for","client":true}"#,
        r#"{"rid":true},{"header":"x-target","target":true}"#,
        r#"{"header":"x-target"},{"header":"x-target","target":true}"#,
    ];
    let silent = r#""sessions":{"sticky_header":"x-session-id","issue_session_id":false}"#;
    #[cfg(feature = "in-process")]
    {
        let issuing = StageRegistry::builtin().issuing_session_ids();
        assert!(ruled(own).validate_in(&issuing, &[]).is_ok());
        assert!(ruled(&behind).validate_in(&issuing, &[]).is_ok());
        let wide = block(
            r#"{"header":"x-short","max_bytes":16},{"header":"x-conversation","max_bytes":32}"#,
        );
        assert!(ruled(&wide).validate_in(&issuing, &[]).is_ok());
        let beside = block(
            r#"{"header":"x-target"},{"header":"x-target","target":true},{"header":"x-conversation"}"#,
        );
        assert!(ruled(&beside).validate_in(&issuing, &[]).is_ok());
        for sources in headless {
            assert_eq!(
                ruled(&block(sources)).validate_in(&issuing, &[]).err(),
                Some(SpecError::BadSessions {
                    index: 0,
                    name: "issue_session_id",
                    reason: "left out while no header of the key takes an id's 32 bytes",
                }),
                "{sources}"
            );
        }
        assert!(ruled(silent).validate_in(&issuing, &[]).is_ok());
    }
    // A host that issues none: the words of the build before.
    let stock = StageRegistry::builtin();
    let rules = [own.to_owned(), behind, block(headless[0])];
    for rules in &rules {
        let refused = match ruled(rules).validate_in(&stock, &[]) {
            Err(SpecError::NotInBuild { path, what }) => (path, what),
            other => panic!("{rules}: validated as {other:?}"),
        };
        let at = "bindings[0].sessions.issue_session_id".to_owned();
        assert_eq!(refused, (at, "issuing a session id"), "{rules}");
    }
    assert!(ruled(silent).validate_in(&stock, &[]).is_ok());
}

/// A sessions rule that never expires (`ttl_s: 4294967295`) takes no
/// `issue_session_id`, in the build of a host that issues ids. A client
/// that never sends its id back leaves one pin a request, and no sweep
/// takes such a pin out of the table. The rule is refused by the word's
/// name, whatever its sweep says and whatever the binding's key reads. A
/// rule one second short of for ever takes the word, and a rule for ever
/// that leaves the word out validates.
///
/// A host that issues none refuses the word in the words it was refused in
/// before, whatever the rule's `ttl_s` says.
#[test]
fn issue_session_id_is_refused_beside_a_rule_that_never_expires() {
    let ruled = |rules: &str| spec_with_binding(&format!(r#"{{"profile":"p",{rules}}}"#));
    let lasting = |ttl_s: u32, issue: bool| {
        let rule = r#""sticky_header":"x-session-id""#;
        format!(r#""sessions":{{{rule},"ttl_s":{ttl_s},"issue_session_id":{issue}}}"#)
    };
    let for_ever = lasting(u32::MAX, true);
    let silent = lasting(u32::MAX, false);
    let unswept = r#""sessions":{"sticky_header":"x-session-id","ttl_s":4294967295,"sweep_s":4294967295,"issue_session_id":true}"#;
    // A key whose one header takes no id's 32 bytes: the word is refused
    // there for two reasons, and the rule's own is the one it is told.
    let keyed = r#""routing_key":{"sources":[{"header":"x-conversation","max_bytes":31}]},"sessions":{"ttl_s":4294967295,"issue_session_id":true}"#;
    let rules = [for_ever.as_str(), unswept, keyed];
    #[cfg(feature = "in-process")]
    {
        let issuing = StageRegistry::builtin().issuing_session_ids();
        let reason = "left out while ttl_s is 4294967295: an issued id's pin would never leave";
        let refused = SpecError::BadSessions {
            index: 0,
            name: "issue_session_id",
            reason,
        };
        for rules in rules {
            let said = ruled(rules).validate_in(&issuing, &[]).err();
            assert_eq!(said.as_ref(), Some(&refused), "{rules}");
        }
        let short = lasting(u32::MAX - 1, true);
        assert!(ruled(&short).validate_in(&issuing, &[]).is_ok());
        assert!(ruled(&silent).validate_in(&issuing, &[]).is_ok());
    }
    // A host that issues none: the words of the build before.
    let stock = StageRegistry::builtin();
    for rules in rules {
        let refused = match ruled(rules).validate_in(&stock, &[]) {
            Err(SpecError::NotInBuild { path, what }) => (path, what),
            other => panic!("{rules}: validated as {other:?}"),
        };
        let at = "bindings[0].sessions.issue_session_id".to_owned();
        assert_eq!(refused, (at, "issuing a session id"), "{rules}");
    }
    assert!(ruled(&silent).validate_in(&stock, &[]).is_ok());
}

/// A document says each binding whose sessions rule issues a session id,
/// by its place, with the header its id comes back under: the first of the
/// rule's headers that takes an id. A binding whose rule issues none is
/// not said, and neither is one with no rule.
///
/// The document is read as it is written: a host's judge asks it ahead of
/// every check. So a document the validator refuses elsewhere answers too:
/// one whose issuing binding names a profile the document does not hold,
/// under a view that lists no header.
#[test]
fn a_document_says_each_issuing_binding_and_its_ids_header() {
    let document = doc(
        r#"{"apiVersion":"smg.policy/v1","view":{"headers":["x-session-id","x-talk"]},"profiles":{"p":{"pick":"best"}},"bindings":[
            {"match":{"model":"code/*"},"profile":"p","sessions":{"sticky_header":"x-session-id"}},
            {"match":{"model":"chat/*"},"profile":"p","sessions":{"sticky_header":"x-talk","headers":["x-talk","x-session-id"],"issue_session_id":true}},
            {"profile":"p"}]}"#,
    );
    let issued: Vec<_> = document.issued_session_headers().collect();
    assert_eq!(issued, [(1, "x-talk".to_owned())]);
    let silent = spec_with_binding(r#"{"profile":"p"}"#);
    assert_eq!(silent.issued_session_headers().count(), 0);

    let faulty = doc(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"best"}},"bindings":[
            {"profile":"nobody","sessions":{"sticky_header":"x-talk","issue_session_id":true}}]}"#,
    );
    #[cfg(feature = "in-process")]
    {
        let issuing = StageRegistry::builtin().issuing_session_ids();
        let refused = faulty.validate_in(&issuing, &[]);
        assert!(refused.is_err(), "refused, and not for the word");
    }
    let issued: Vec<_> = faulty.issued_session_headers().collect();
    assert_eq!(issued, [(0, "x-talk".to_owned())]);
}

/// A binding that says `override: allowed` validates under every plan in
/// the build of a host that hands the engine the profile a request names,
/// as its catalog says (`StageRegistry::naming_profiles`): one name speaks
/// for both sides of a pair. A build without the engine over worker lists
/// has no call that takes a name, and no catalog that says so.
///
/// A host that hands no name refuses the word under every plan, in the
/// words it was refused in before. The stock catalog is such a host's.
/// `locked`, the default, validates under it.
#[test]
fn override_allowed_runs_under_every_plan_of_a_host_in_process() {
    let bound = |plan: &str, word: &str| {
        let profiles = match plan {
            "single" => r#""profile":"p""#,
            "pd-pair" => r#""plan":"pd-pair","profile":{"prefill":"p","decode":"q"}"#,
            _ => r#""plan":"epd","profile":{"encode":"q","prefill":"p","decode":"q"}"#,
        };
        spec_with_binding(&format!(r#"{{{profiles},"override":"{word}"}}"#))
    };
    let lacks = |plan: &str, catalog: &StageRegistry| match bound(plan, "allowed")
        .validate_in(catalog, &[])
    {
        Err(SpecError::NotInBuild { path, what }) => Some((path, what)),
        Ok(_) => None,
        Err(other) => panic!("{plan}: refused as {other:?}"),
    };
    let at = || "bindings[0].override".to_owned();
    #[cfg(feature = "in-process")]
    {
        let naming = StageRegistry::builtin().naming_profiles();
        for plan in ["single", "pd-pair", "epd"] {
            assert_eq!(lacks(plan, &naming), None, "{plan}");
            let locked = bound(plan, "locked").validate_in(&naming, &[]);
            assert!(locked.is_ok(), "{plan}");
        }
    }
    // A host that hands no name: the words of the build before, whatever
    // the plan.
    let unnamed = "the profile override header";
    let stock = StageRegistry::builtin();
    for plan in ["single", "pd-pair", "epd"] {
        assert_eq!(lacks(plan, &stock), Some((at(), unnamed)), "{plan}");
    }
    let refused = bound("single", "allowed").validate().err();
    let printed = refused.map(|refused| refused.to_string());
    let said = format!("bindings[0].override: {unnamed} is not in this build");
    assert_eq!(printed, Some(said));
    for plan in ["single", "pd-pair", "epd"] {
        let locked = bound(plan, "locked").validate_in(&stock, &[]);
        assert!(locked.is_ok(), "{plan}");
    }
}

/// The manual picker runs on the prefill and the decode side of `epd`, as
/// on the two sides of a pair. It runs on both, and on either one beside a
/// picker of its own. With no rule on its binding such a side is placed by
/// its assignment. Under a rule that tells its stages it follows its key.
///
/// A gateway's own check takes any policy on the prefill and the decode
/// side of its encode mode, the manual one among them: `validate_mode` in
/// `model_gateway/src/config/validation.rs`.
#[test]
fn the_manual_picker_runs_on_the_pairs_two_sides_of_epd() {
    let rule = r#","sessions":{"sticky_header":"x-session-id","inflight_cap":65535}"#;
    let epd = |prefill: &str, decode: &str, rule: &str| {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{{"headers":["x-session-id"]}},
                "profiles":{{"q":{{"pick":"random"}},"sticky":{{"pick":"manual"}}}},
                "bindings":[{{"plan":"epd",
                  "profile":{{"encode":"q","prefill":"{prefill}","decode":"{decode}"}}{rule}}}]}}"#
        ))
    };
    for (prefill, decode) in [("sticky", "sticky"), ("sticky", "q"), ("q", "sticky")] {
        let sides = format!("{prefill} and {decode}");
        let bare = epd(prefill, decode, "");
        assert!(bare.validate().is_ok(), "{sides}");
        let ruled = epd(prefill, decode, rule);
        assert!(ruled.validate().is_ok(), "{sides}");
    }
}

/// A sessions rule under the pair plan is in the stock build, which a host
/// whose leases are on file validates by too: a file of leases keeps each
/// side's own session verdict.
#[test]
fn a_pairs_sessions_rule_is_in_the_build_of_a_host_whose_leases_are_on_file() {
    let rule = r#"{"sticky_header":"x-session-id","inflight_cap":65535}"#;
    let pair = format!(
        r#"{{"plan":"pd-pair","profile":{{"prefill":"q","decode":"q"}},"sessions":{rule}}}"#
    );
    let pair = spec_with_binding(&pair);
    assert!(pair.validate_in(&StageRegistry::builtin(), &[]).is_ok());
}

#[test]
fn the_pickers_of_v1_resolve_or_are_refused_by_name() {
    assert_eq!(
        bad_field(&spec_with_pick(r#""best-with-temperature""#)),
        "profiles.p.pick"
    );
    // A temperature within the bounds builds the picker: zero, a small
    // one, and one near the greatest finite number.
    for temperature in ["0", "0.05", "3.4e38"] {
        let pick = format!(r#"{{"best-with-temperature":{{"temperature":{temperature}}}}}"#);
        assert!(spec_with_pick(&pick).validate().is_ok(), "{temperature}");
    }
    // Beside a prefix-affinity entry the picker is built too, at zero and
    // above it: there it draws by the combined score over every row. The
    // draw among a prefix's holders is that entry's own `temperature`.
    for temperature in ["0", "0.05"] {
        let beside_affinity = doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"score":["least-load","prefix-affinity"],"pick":{{"best-with-temperature":{{"temperature":{temperature}}}}}}}}}}}"#
        ));
        assert!(beside_affinity.validate().is_ok(), "{temperature}");
    }
    assert_eq!(
        bad_field(&spec_with_pick(
            r#"{"best-with-temperature":{"temperature":-1}}"#
        )),
        "profiles.p.pick.best-with-temperature.temperature"
    );
    let err = parse_error(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":{"best-with-temperature":{"heat":1}}}}}"#,
    );
    assert!(err.contains("unknown field `heat`"), "{err}");
    for name in [
        "best",
        "round-robin",
        "random",
        "power-of-two",
        "count-first",
        "power-of-two-count-first",
        "passthrough",
    ] {
        assert!(
            spec_with_pick(&format!("{name:?}")).validate().is_ok(),
            "{name}"
        );
    }
    // The manual picker leaves the placement to the binding's rule: no
    // scorer of its profile would ever run, so one is refused by name.
    match spec_with_pick(r#""manual""#).validate() {
        Err(SpecError::PickerRunsNoScorer { profile, picker }) => {
            assert_eq!((profile.as_str(), picker.as_str()), ("p", "manual"));
        }
        other => panic!("a scorer beside the manual picker validated as {other:?}"),
    }
    let alone = doc(r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"manual"}}}"#);
    assert!(alone.validate().is_ok());
}

/// The tempered picker runs wherever `best` runs: under each plan and as
/// a shadow. An engine under a temperature of zero
/// hands out the targets of the engine under `best`, seed for seed, over
/// a pool read whole and over one large enough to be decided by rank.
/// Above zero a seed draws the same targets each time it is asked, and
/// the rows that hold the fewest requests do not lead under every seed.
#[test]
fn the_tempered_picker_runs_where_best_runs_and_at_zero_decides_as_it_does() {
    use crate::engine::{Health, Scratch, WorkerId};
    let tempered = r#"{"best-with-temperature":{"temperature":0.5}}"#;
    let bound = |bindings: &str| {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"t":{{"score":["least-requests"],"pick":{tempered}}},"q":{{"pick":"random"}}}},"bindings":[{bindings}]}}"#
        ))
    };
    for binding in [
        r#"{"profile":"t"}"#,
        r#"{"profile":"q","shadow":"t"}"#,
        r#"{"plan":"pd-pair","profile":{"prefill":"t","decode":"t"}}"#,
        r#"{"plan":"epd","profile":{"encode":"t","prefill":"t","decode":"t"}}"#,
    ] {
        let built = bound(binding).validate_in(&StageRegistry::builtin(), &[]);
        assert!(built.is_ok(), "{binding}: {:?}", built.err());
    }

    let engine = |score: &str, pick: &str| -> Engine {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"score":[{score}],"pick":{pick}}}}}}}"#
        ))
        .validate()
        .expect("the document validates")
    };
    let row = |(position, in_flight): (u32, u32)| Candidate {
        position,
        id: WorkerId(100 + u64::from(position)),
        in_flight,
        health: Health {
            healthy: true,
            ..Health::default()
        },
        ..Candidate::default()
    };
    let targets = |engine: &Engine, rows: &[Candidate], seed: u64| -> Vec<WorkerId> {
        let pool = PoolFacts {
            pool_size: rows.len() as u32,
            generation: 1,
            ..PoolFacts::default()
        };
        let facts = RequestFacts {
            model: "m",
            seed,
            ..RequestFacts::default()
        };
        let cx = Constraints::default();
        let decision = engine.decide(&facts, &pool, rows, &cx, &mut Scratch::new());
        let pick = decision.pick().expect("a pick");
        pick.targets.as_slice().iter().map(|t| t.id).collect()
    };
    let zero = r#"{"best-with-temperature":{"temperature":0}}"#;
    for rows in [8u32, 24] {
        let rows: Vec<Candidate> = (0..rows).map(|at| row((at, (at * 7) % 5))).collect();
        for score in [
            r#""least-requests""#,
            r#""least-requests","fewest-sessions""#,
        ] {
            let (best, cold) = (engine(score, r#""best""#), engine(score, zero));
            let warm = engine(score, tempered);
            let mut leaders = BTreeSet::new();
            for seed in 0..64u64 {
                assert_eq!(
                    targets(&cold, &rows, seed),
                    targets(&best, &rows, seed),
                    "{} rows under {score}, seed {seed}",
                    rows.len()
                );
                let drawn = targets(&warm, &rows, seed);
                assert_eq!(drawn, targets(&warm, &rows, seed), "seed {seed} replays");
                assert_eq!(drawn.len(), 4, "seed {seed}");
                leaders.insert(rows[(drawn[0].0 - 100) as usize].in_flight);
            }
            assert!(
                leaders.len() > 1,
                "{score}: every seed led with {leaders:?}"
            );
        }
    }
}
