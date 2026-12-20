use super::*;
use crate::{
    document::spec::tests::{doc, spec_with_binding, spec_with_rule},
    engine::{sticky_sessions::SessionSides, view::Phase},
};

/// An `epd` request's prefill and decode are recorded as a pair. The sessions rule skips encode.
#[test]
fn a_sessions_rule_runs_under_a_pair_and_under_epd_by_its_hosts_calls() {
    // For stage notifications, hosts with the decision read each side's `untold` flag from
    // the pick. Hosts working from stored leases use the flag recorded for that side.
    // A cap on the pair, including the schema default, needs the worker's in-flight count per key.
    let built = |plan: &str, profiles: &str, sessions: &str| {
        spec_with_rule(
            &format!(r#""plan":"{plan}","profile":{profiles}"#),
            sessions,
        )
        .validate()
    };
    let under = |plan: &str, profiles: &str, sessions: &str| built(plan, profiles, sessions).err();
    let pair = r#"{"prefill":"q","decode":"q"}"#;
    let uncapped = r#"{"sticky_header":"x-session-id","inflight_cap":65535}"#;
    let counted = |sessions: &str| {
        built("pd-pair", pair, sessions).map(|built| built.needs().session_in_flight)
    };
    assert_eq!(counted(uncapped), Ok(false));
    for capped in [
        r#"{"sticky_header":"x-session-id"}"#,
        r#"{"sticky_header":"x-session-id","inflight_cap":4}"#,
    ] {
        assert_eq!(counted(capped), Ok(true), "{capped}");
    }
    let untold = r#"{"sticky_header":"x-session-id","inflight_cap":65535,"rule_placed":"untold"}"#;
    assert_eq!(under("pd-pair", pair, untold), None);
    let some = StageRegistry::builtin();
    let on_file = |sessions: &str| {
        spec_with_rule(&format!(r#""plan":"pd-pair","profile":{pair}"#), sessions)
            .validate_in(&some, &[])
            .err()
    };
    assert_eq!(on_file(uncapped), None, "a rule that tells its stages");
    assert_eq!(on_file(untold), None, "a rule that keeps what it places");
    let untold_cap = r#"{"sticky_header":"x-session-id","inflight_cap":4,"rule_placed":"untold"}"#;
    assert_eq!(under("pd-pair", pair, untold_cap), None);
    assert_eq!(on_file(untold_cap), None, "it keeps under a cap");
    for rule in [uncapped, untold, r#"{"sticky_header":"x-session-id"}"#] {
        let single = spec_with_rule(r#""profile":"q""#, rule);
        assert_eq!(single.validate().err(), None, "{rule}");
        assert_eq!(single.validate_in(&some, &[]).err(), None, "{rule}");
    }
    let epd = r#"{"encode":"q","prefill":"q","decode":"q"}"#;
    let capped = r#"{"sticky_header":"x-session-id"}"#;
    for rule in [uncapped, untold, capped] {
        assert_eq!(under("epd", epd, rule), None, "{rule}");
    }
    let epd_on_file = |sessions: &str| {
        spec_with_rule(&format!(r#""plan":"epd","profile":{epd}"#), sessions)
            .validate_in(&some, &[])
            .map(|built| built.needs().session_in_flight)
    };
    assert_eq!(
        epd_on_file(uncapped),
        Ok(false),
        "a rule that tells its stages"
    );
    assert_eq!(epd_on_file(capped), Ok(true), "a cap reads the count");
    assert_eq!(
        epd_on_file(untold),
        Ok(false),
        "a rule that keeps what it places"
    );
    let counts =
        |sessions: &str| built("epd", epd, sessions).map(|built| built.needs().session_in_flight);
    assert_eq!((counts(uncapped), counts(capped)), (Ok(false), Ok(true)));
    let ruled = built("epd", epd, capped).expect("a rule under epd");
    let bare = spec_with_binding(&format!(r#"{{"plan":"epd","profile":{epd}}}"#))
        .validate()
        .expect("the plan alone");
    for side in [Phase::Prefill, Phase::Decode] {
        assert!(ruled.needs_for_phase(side).session_in_flight, "{side:?}");
        assert!(!bare.needs_for_phase(side).session_in_flight, "{side:?}");
    }
    let of_encode = |engine: &Engine| {
        let rows: Vec<Needs> = engine
            .needs_rows()
            .into_iter()
            .filter(|row| row.1 == Phase::Encode)
            .map(|row| row.2)
            .collect();
        (
            engine.needs_for_phase(Phase::Encode),
            engine.reads_for("m", Phase::Encode),
            rows,
        )
    };
    assert_eq!(of_encode(&ruled), of_encode(&bare));
}

/// The gateway's `select_sticky` (`model_gateway/src/policies/registry.rs`) pins by role. Only
/// delegated assignments use the policy's picker.
#[test]
fn a_sessions_rule_names_the_sides_of_a_pair_it_covers() {
    // `sticky_for` defers to `manual` and `consistent_hashing` because they handle routing keys.
    let bound = |binding: &str, sides: &str| {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{{"headers":["x-session-id"]}},"profiles":{{"q":{{"pick":"random"}},"sticky":{{"pick":"manual"}}}},"sessions":{{"sticky":{{"sticky_header":"x-session-id"{sides}}}}},"bindings":[{{{binding},"sessions":"sticky"}}]}}"#
        ))
    };
    let pair = |prefill: &str, decode: &str| {
        format!(r#""plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}"#)
    };
    let named = |sides: &str| format!(r#","sides":{sides}"#);
    let plain = pair("q", "q");
    let covered = |sides: &str| {
        let built = bound(&plain, sides).validate();
        let built = built.expect("the document validates");
        let binding = built.binding("m", Phase::Prefill).expect("the binding");
        binding.sessions.as_ref().expect("the rule").sides
    };
    assert_eq!(covered(""), SessionSides::Any);
    // In `pd-pair` and `epd`, omitting `sides` must cover both sides, like the Rust default.
    assert_eq!(SessionSides::default(), SessionSides::Any);
    for (sides, rule) in [
        (r#"["prefill"]"#, SessionSides::Prefill),
        (r#"["decode"]"#, SessionSides::Decode),
        (r#"["prefill","decode"]"#, SessionSides::Any),
        (r#"["decode","prefill"]"#, SessionSides::Any),
    ] {
        assert_eq!(covered(&named(sides)), rule, "{sides}");
    }
    let written = |sides: &str| {
        let document = serde_json::to_value(bound(&plain, sides)).expect("a document");
        document["sessions"]["sticky"].clone()
    };
    assert_eq!(written("").get("sides"), None);
    let decode = written(&named(r#"["decode"]"#));
    assert_eq!(decode["sides"], serde_json::json!(["decode"]));
    // A `null` is the field left out, under the single plan too.
    let single = bound(r#""profile":"q""#, &named("null")).validate();
    assert!(single.is_ok(), "{:?}", single.err());

    let three = |prefill: &str, decode: &str| {
        format!(
            r#""plan":"epd","profile":{{"encode":"q","prefill":"{prefill}","decode":"{decode}"}}"#
        )
    };
    let epd = three("q", "q");
    let epd = epd.as_str();
    assert_eq!(bound(epd, "").validate().err(), None);
    let of_three = |sides: &str| {
        let built = bound(epd, sides).validate();
        let built = built.expect("the document validates");
        let binding = built.binding("m", Phase::Prefill).expect("the binding");
        binding.sessions.as_ref().expect("the rule").sides
    };
    assert_eq!(of_three(""), SessionSides::Any);
    for (sides, rule) in [
        (r#"["prefill"]"#, SessionSides::Prefill),
        (r#"["decode"]"#, SessionSides::Decode),
        (r#"["decode","prefill"]"#, SessionSides::Any),
    ] {
        assert_eq!(of_three(&named(sides)), rule, "{sides} under epd");
    }
    let (by_prefill, by_decode) = (pair("sticky", "q"), pair("q", "sticky"));
    let (three_by_prefill, three_by_decode) = (three("sticky", "q"), three("q", "sticky"));
    let other = "`prefill`, `decode` or both: a rule covers no other side";
    for (binding, sides, reason) in [
        (
            plain.as_str(),
            "[]",
            "a list of one side at least: leave it out for both",
        ),
        (
            epd,
            "[]",
            "a list of one side at least: leave it out for both",
        ),
        (
            epd,
            r#"["decode","decode"]"#,
            "a list that names each side once",
        ),
        (epd, r#"["encode"]"#, other),
        (
            plain.as_str(),
            r#"["decode","decode"]"#,
            "a list that names each side once",
        ),
        (
            plain.as_str(),
            r#"["prefill","prefill"]"#,
            "a list that names each side once",
        ),
        (
            plain.as_str(),
            r#"["prefill","decode","decode"]"#,
            "a list that names each side once",
        ),
        (plain.as_str(), r#"["encode"]"#, other),
        (plain.as_str(), r#"["prefill","both"]"#, other),
        (plain.as_str(), r#"[" decode"]"#, other),
        (plain.as_str(), r#"["decode "]"#, other),
        (plain.as_str(), r#"[" decode "]"#, other),
    ] {
        let refused = bound(binding, &named(sides)).validate().err();
        let list: Vec<String> = serde_json::from_str(sides).expect("a list");
        let by_path = SpecError::BadField {
            path: "sessions.sticky.sides".into(),
            value: format!("{list:?}"),
            reason,
        };
        assert_eq!(refused.as_ref(), Some(&by_path), "{sides}");
    }
    let second = doc(
        r#"{"apiVersion":"smg.policy/v1","view":{"headers":["x-session-id"]},"profiles":{"q":{"pick":"random"}},"sessions":{"sticky":{"sticky_header":"x-session-id","sides":["prefill"]}},"bindings":[{"match":{"model":"other"},"profile":"q"},{"profile":"q","sessions":"sticky"}]}"#,
    );
    let by_name = SpecError::BadSessions {
        index: 1,
        rule: "sticky".into(),
        name: "sides",
        reason: "left out under the single plan: a single request has one side",
    };
    assert_eq!(
        by_name.to_string(),
        r#"binding 1: sessions rule "sticky": sides is not left out under the single plan: a single request has one side"#
    );
    assert_eq!(second.validate().err().as_ref(), Some(&by_name));
    assert_eq!(by_name.field_path(), "sessions.sticky.sides");
    // A binding's sole sessions rule must cover every side whose picker relies on it.
    // This also applies to canary profiles when the host supports pair canaries.
    for (binding, sides, side) in [
        (&by_prefill, r#"["decode"]"#, "prefill"),
        (&by_decode, r#"["prefill"]"#, "decode"),
        (&three_by_prefill, r#"["decode"]"#, "prefill"),
        (&three_by_decode, r#"["prefill"]"#, "decode"),
    ] {
        let lacking = SpecError::NotInBuild {
            path: format!("bindings[0].profile.{side}"),
            what: BY_RULE_ON_A_SIDE_LEFT_OUT,
        };
        let refused = bound(binding, &named(sides)).validate().err();
        assert_eq!(refused, Some(lacking), "{sides}");
    }
    let says = StageRegistry::builtin().following_first_decisions();
    for (sides, side) in [(r#"["decode"]"#, "prefill"), (r#"["prefill"]"#, "decode")] {
        let canary = format!(r#""canary":{{"profile":{{"{side}":"sticky"}},"percent":5}}"#);
        let binding = format!("{plain},{canary}");
        let lacking = SpecError::NotInBuild {
            path: format!("bindings[0].canary.profile.{side}"),
            what: BY_RULE_ON_A_SIDE_LEFT_OUT,
        };
        let refused = bound(&binding, &named(sides)).validate_in(&says, &[]);
        assert_eq!(refused.err(), Some(lacking), "{sides}");
        let covered = bound(&binding, "").validate_in(&says, &[]);
        assert_eq!(covered.err(), None, "{side}");
    }
    assert_eq!(
        BY_RULE_ON_A_SIDE_LEFT_OUT,
        "a picker that places by the sessions rule on a side the rule's `sides` leaves out",
    );
    for (binding, sides) in [
        (&by_prefill, named(r#"["prefill"]"#)),
        (&by_decode, named(r#"["decode"]"#)),
        (&by_decode, named(r#"["decode","prefill"]"#)),
        (&by_decode, String::new()),
        (&three_by_prefill, named(r#"["prefill"]"#)),
        (&three_by_decode, named(r#"["decode"]"#)),
        (&three_by_decode, String::new()),
    ] {
        assert_eq!(bound(binding, &sides).validate().err(), None, "{sides}");
    }
}

struct Read<'a>(&'a str, &'a std::cell::Cell<usize>);

impl AsRef<str> for Read<'_> {
    fn as_ref(&self) -> &str {
        self.1.set(self.1.get() + 1);
        self.0
    }
}

#[test]
fn the_overlap_pass_reads_each_index_key_once() {
    for entries in [1_000, 8_000] {
        // Different literal lengths prevent overlaps, forcing a pairwise check to read every pair.
        let keys: Vec<String> = (0..entries)
            .map(|n| {
                if n % 2 == 0 {
                    format!("p{n:05}*")
                } else {
                    format!("*{n:05}ss")
                }
            })
            .collect();
        let reads = std::cell::Cell::new(0);
        let found = overlap(keys.iter().map(|key| Read(key, &reads)));
        assert!(found.is_none(), "{entries} keys of no overlap");
        assert_eq!(reads.get(), entries, "{entries} keys");
    }
}

/// In map order, report the first key with a later match and its earliest such match.
fn pairwise<'a>(keys: &[&'a str]) -> Option<(&'a str, &'a str)> {
    let ambiguous = |a: &str, b: &str| matches!((side(a), side(b)), (Some((sa, la)), Some((sb, lb))) if sa != sb && la == lb);
    keys.iter().enumerate().find_map(|(place, first)| {
        let second = keys[place + 1..]
            .iter()
            .find(|second| ambiguous(first, second))?;
        Some((*first, *second))
    })
}

fn below(state: &mut u64, bound: u64) -> usize {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    usize::try_from((*state >> 33) % bound).expect("under the bound")
}

#[test]
fn the_overlap_named_is_the_pair_a_pass_over_every_pair_names() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let (mut overlapping, mut distinct) = (0, 0);
    for _ in 0..4_000 {
        let mut keys = BTreeSet::new();
        for _ in 0..below(&mut state, 12) {
            let literal: String = (0..below(&mut state, 4))
                .map(|_| ["a", "b"][below(&mut state, 2)])
                .collect();
            keys.insert(match below(&mut state, 4) {
                0 => format!("{literal}*"),
                1 => format!("*{literal}"),
                2 => "*".to_owned(),
                _ => format!("{literal}x"),
            });
        }
        let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
        let named = overlap(keys.iter().copied());
        assert_eq!(named, pairwise(&keys), "{keys:?}");
        if named.is_some() {
            overlapping += 1;
        } else {
            distinct += 1;
        }
    }
    assert!(
        overlapping > 500 && distinct > 500,
        "{overlapping} sets overlap, {distinct} do not"
    );
}

const NO_TENANT: &str = "a tenant a request of this host is of";

struct Resolved;

impl Callers for Resolved {
    fn tenant(&self, id: &str) -> Option<&'static str> {
        (id == "nobody").then_some(NO_TENANT)
    }
}

struct Silent;

impl Callers for Silent {}

/// This host supports tenant matching and pair canaries without a caller resolver.
fn stating() -> StageRegistry {
    StageRegistry::builtin()
        .stating_tenants()
        .following_first_decisions()
}

fn refused(path: &str, value: &str, reason: &'static str) -> SpecError {
    SpecError::BadField {
        path: path.to_owned(),
        value: value.to_owned(),
        reason,
    }
}

/// Pass `matcher` as JSON object fields without braces and `tenants` as a JSON array of IDs.
fn pair_canary(matcher: &str, tenants: &str) -> String {
    format!(
        r#"{{"match":{{{matcher}}},"plan":"pd-pair","profile":{{"prefill":"p","decode":"p"}},"canary":{{"profile":{{"decode":"q"}},"tenants":{tenants}}}}}"#
    )
}

/// Priority ranges bypass caller resolution because the `in-process` engine sets priority.
#[test]
fn a_caller_no_request_of_the_host_has_is_refused_at_each_place_a_document_names_one() {
    let resolving = stating().resolving_callers(Resolved);
    let answered = |bindings: &str| {
        spec_with_binding(bindings)
            .validate_in(&resolving, &[])
            .err()
    };
    let of_a_pair = pair_canary("", r#"["acme","nobody"]"#);
    let pair_by_tenant = pair_canary(r#""tenant":"nobody""#, r#"["acme"]"#);
    for (bindings, path, value, reason) in [
        (
            r#"{"match":{"tenant":"nobody"},"profile":"p"}"#,
            "bindings[0].match.tenant",
            "nobody",
            NO_TENANT,
        ),
        (
            r#"{"profile":"p","canary":{"profile":"q","tenants":["acme","nobody"]}}"#,
            "bindings[0].canary.tenants",
            "nobody",
            NO_TENANT,
        ),
        (
            of_a_pair.as_str(),
            "bindings[0].canary.tenants",
            "nobody",
            NO_TENANT,
        ),
        (
            pair_by_tenant.as_str(),
            "bindings[0].match.tenant",
            "nobody",
            NO_TENANT,
        ),
        (
            r#"{"match":{"model":"m"},"profile":"p"},{"match":{"tenant":"nobody"},"profile":"p"}"#,
            "bindings[1].match.tenant",
            "nobody",
            NO_TENANT,
        ),
    ] {
        assert_eq!(
            answered(bindings),
            Some(refused(path, value, reason)),
            "{bindings}"
        );
    }
    let said = answered(r#"{"match":{"tenant":"nobody"},"profile":"p"}"#)
        .map(|refusal| refusal.to_string());
    let reads = format!("bindings[0].match.tenant = nobody is not {NO_TENANT}");
    assert_eq!(said, Some(reads));

    let pair_taken = pair_canary("", r#"["acme"]"#);
    for taken in [
        r#"{"match":{"tenant":"acme"},"profile":"p"}"#,
        r#"{"profile":"p","canary":{"profile":"q","tenants":["acme"]}}"#,
        pair_taken.as_str(),
        r#"{"match":{"priority":{"max":-1}},"profile":"p"}"#,
        r#"{"match":{"priority":{"min":10}},"profile":"p"}"#,
        r#"{"match":{"priority":{"min":0,"max":9}},"profile":"p"}"#,
    ] {
        // A build without `in-process` refuses a match by priority.
        if !cfg!(feature = "in-process") && taken.contains("priority") {
            continue;
        }
        assert_eq!(answered(taken), None, "{taken}");
    }
    // `min` above `max` is a spec error even without `in-process`.
    assert_eq!(
        answered(r#"{"match":{"priority":{"min":5,"max":1}},"profile":"p"}"#),
        Some(refused(
            "bindings[0].match.priority.min",
            "5",
            "at or below max"
        ))
    );
}

/// The host's judge precedes caller checks, which precede spec content checks.
#[test]
fn of_two_faults_the_one_the_validator_asks_first_is_answered() {
    let hosts = |document: &PolicySpec| match document.generation {
        7 => Err(SpecError::BadField {
            path: "generation".to_owned(),
            value: "7".to_owned(),
            reason: "a number this host runs",
        }),
        _ => Ok(()),
    };
    let judged = Some(refused("generation", "7", "a number this host runs"));
    let both = stating().judged_by(hosts).resolving_callers(Resolved);
    let answered = |bindings: &str, generation: u64| {
        let mut document = spec_with_binding(bindings);
        document.generation = generation;
        document.validate_in(&both, &[]).err()
    };
    let nobody = |at: &str| Some(refused(at, "nobody", NO_TENANT));

    // Check bindings in spec order, with `match.tenant` before `canary.tenants` in each.
    let two_tenants = r#"{"match":{"tenant":"nobody"},"profile":"p","canary":{"profile":"q","tenants":["nobody"]}}"#;
    assert_eq!(answered(two_tenants, 1), nobody("bindings[0].match.tenant"));

    let by_canary =
        r#"{"match":{"model":"a"},"profile":"p","canary":{"profile":"q","tenants":["nobody"]}}"#;
    let by_tenant = r#"{"match":{"model":"b","tenant":"nobody"},"profile":"p"}"#;
    assert_eq!(
        answered(&format!("{by_canary},{by_tenant}"), 1),
        nobody("bindings[0].canary.tenants")
    );
    assert_eq!(
        answered(&format!("{by_tenant},{by_canary}"), 1),
        nobody("bindings[0].match.tenant")
    );

    let unheld = r#"{"match":{"tenant":"nobody"},"profile":"nowhere"}"#;
    assert_eq!(answered(unheld, 1), nobody("bindings[0].match.tenant"));
    let mut unread = spec_with_binding(r#"{"match":{"tenant":"nobody"},"profile":"p"}"#);
    unread.api_version = "smg.policy/v0".to_owned();
    assert_eq!(
        unread.validate_in(&both, &[]).err(),
        nobody("bindings[0].match.tenant")
    );

    assert_eq!(answered(unheld, 7), judged);
    assert_eq!(answered(by_tenant, 7), judged);
}

/// Without a resolver, a host that supplies tenant IDs accepts any otherwise valid ID here.
#[test]
fn a_catalog_that_leaves_the_word_out_answers_as_it_did() {
    let named = [
        r#"{"match":{"tenant":"nobody"},"profile":"p"}"#.to_owned(),
        r#"{"profile":"p","canary":{"profile":"q","tenants":["nobody"]}}"#.to_owned(),
        r#"{"match":{"priority":{"min":10}},"profile":"p"}"#.to_owned(),
        pair_canary("", r#"["acme"]"#),
    ];
    let over = |catalog: &StageRegistry, bindings: &str| {
        spec_with_binding(bindings).validate_in(catalog, &[]).err()
    };
    let by_band = |bindings: &&String| bindings.contains("priority");
    let taken = named
        .iter()
        .filter(|b| cfg!(feature = "in-process") || !by_band(b));
    for bindings in taken {
        assert_eq!(over(&stating(), bindings), None, "{bindings}");
    }
    let stock = StageRegistry::builtin();
    let lacking = |path: &str, what: &'static str| {
        Some(SpecError::NotInBuild {
            path: path.to_owned(),
            what,
        })
    };
    assert_eq!(
        over(&stock, &named[0]),
        lacking("bindings[0].match.tenant", "the tenant matcher")
    );
    assert_eq!(
        over(&stock, &named[1]),
        lacking("bindings[0].canary.tenants", "a canary by tenants")
    );
    if cfg!(feature = "in-process") {
        assert_eq!(over(&stock, &named[2]), None);
    }

    // The default `Callers::tenant` rejects no tenant. A later resolver replaces the first.
    let silent = stating().resolving_callers(Silent);
    assert_eq!(over(&silent, &named[0]), None);
    let replaced = silent.resolving_callers(Resolved);
    assert_eq!(
        over(&replaced, &named[0]),
        Some(refused("bindings[0].match.tenant", "nobody", NO_TENANT))
    );
}

/// A document whose `tenants` is the JSON object `section`.
fn bounding(section: &str) -> PolicySpec {
    doc(&format!(
        r#"{{"apiVersion":"smg.policy/v1","tenants":{section},"profiles":{{"p":{{"pick":"best"}}}}}}"#
    ))
}

/// Tenant priorities and caps need `in-process` and, except for `*`, a host-supplied tenant ID.
#[test]
fn a_tenants_priority_under_its_id_is_taken_by_a_host_that_states_tenants() {
    let section = bounding(r#"{"acme":{"max_priority":-1},"*":{"max_priority":0}}"#);
    let star = bounding(r#"{"*":{"max_priority":0}}"#);
    let lacks = || SpecError::NotInBuild {
        path: "tenants".to_owned(),
        what: "a tenant's priority",
    };
    let stock = StageRegistry::builtin;
    assert_eq!(section.validate_in(&stock(), &[]).err(), Some(lacks()));
    let empty = bounding("{}").validate_in(&stock(), &[]);
    assert!(empty.is_ok(), "a section with no entry asks nothing");
    let said = "tenants: a tenant's priority is not in this build";
    assert_eq!(lacks().to_string(), said);
    let both = stock().stating_tenants();
    #[cfg(feature = "in-process")]
    {
        let taken = section.validate_in(&both, &[]).expect("the section");
        assert_eq!(taken.asks_of_callers(), (true, true));
        let starred = star.validate_in(&stock(), &[]).expect("the star alone");
        assert_eq!(starred.asks_of_callers(), (false, true));
        let unread = bounding("{}").validate_in(&both, &[]).expect("none");
        assert_eq!(unread.asks_of_callers(), (false, false));
        // A bare listing needs no request tenant, even beside a wildcard cap.
        let listed = bounding(r#"{"acme":{}}"#);
        let listed = listed.validate_in(&stock(), &[]).expect("a listing");
        assert_eq!(listed.asks_of_callers(), (false, false));
        let beside = bounding(r#"{"acme":{},"*":{"max_priority":0}}"#);
        let beside = beside.validate_in(&stock(), &[]).expect("the star");
        assert_eq!(beside.asks_of_callers(), (false, true));
    }
    #[cfg(not(feature = "in-process"))]
    for document in [&section, &star] {
        assert_eq!(document.validate_in(&both, &[]).err(), Some(lacks()));
    }

    // Empty IDs and too many IDs take precedence over missing support for tenant priorities.
    let unnamed = bounding(r#"{"":{"max_priority":0}}"#);
    let refusal = unnamed.validate_in(&stock(), &[]).err();
    assert_eq!(refusal, Some(refused("tenants", "\"\"", "a tenant id")));
    let said = refusal.map(|refusal| refusal.to_string());
    assert_eq!(said.as_deref(), Some(r#"tenants = "" is not a tenant id"#));

    // The wildcard does not count toward the tenant limit.
    let listing = |ids: usize| {
        let ids = (0..ids).map(|at| format!(r#""tenant-{at}":{{}}"#));
        let entries: Vec<String> = ids.chain([r#""*":{}"#.to_owned()]).collect();
        bounding(&format!("{{{}}}", entries.join(",")))
    };
    let most = super::super::MAX_TENANTS;
    #[cfg(feature = "in-process")]
    assert!(listing(most).validate_in(&both, &[]).is_ok());
    let over = SpecError::TooManyListed {
        path: "tenants",
        count: most + 1,
        max: most,
    };
    assert_eq!(
        listing(most + 1).validate_in(&stock(), &[]).err(),
        Some(over)
    );
}

/// The bounds must agree so one rate limit can count every tenant listed in `tenants`.
#[cfg(feature = "in-process")]
#[test]
fn the_bound_on_a_documents_tenants_is_the_limiters_own() {
    use crate::engine::framework::limits::TENANTS;
    assert_eq!(super::super::MAX_TENANTS, TENANTS);
}

/// The entry for `id` states its priority at its cap.
fn assert_priority_cap(mut spec: PolicySpec, id: &str) {
    let host = stating();
    let at_cap = spec.validate_in(&host, &[]).err();
    #[cfg(feature = "in-process")]
    assert_eq!(at_cap, None);
    #[cfg(not(feature = "in-process"))]
    assert!(matches!(at_cap, Some(SpecError::NotInBuild { path, .. }) if path == "tenants"));

    let tenant = spec.tenants.get_mut(id).expect("the tenant");
    let cap = tenant.priority.expect("a priority at the cap");
    tenant.priority = Some(cap + 1);
    let refused = spec.validate_in(&host, &[]).expect_err("one over the cap");
    assert_eq!(refused.field_path(), format!("tenants.{id}.priority"));
}

#[test]
fn a_tenants_own_cap_takes_its_priority_at_the_cap_and_refuses_one_over() {
    let spec = bounding(
        r#"{"acme":{"priority":5,"max_priority":5},"batch":{"priority":-8,"max_priority":-8},"*":{"priority":-4,"max_priority":-4}}"#,
    );
    for id in ["acme", "batch", "*"] {
        assert_priority_cap(spec.clone(), id);
    }
}

#[test]
fn a_tenant_without_its_own_cap_takes_its_priority_up_to_the_wildcard_cap() {
    let spec = bounding(r#"{"acme":{"priority":-4},"*":{"max_priority":-4}}"#);
    assert_priority_cap(spec, "acme");
}

#[test]
fn a_tenant_without_either_cap_takes_its_priority_up_to_the_table_default() {
    let mut spec = bounding(r#"{"acme":{"priority":7},"*":{"priority":7}}"#);
    spec.view.priority.default = 7;
    assert_priority_cap(spec.clone(), "acme");
    assert_priority_cap(spec, "*");
}

/// The wildcard priority must fit its own cap. The engine applies lower tenant caps at runtime.
#[cfg(feature = "in-process")]
#[test]
fn a_priority_read_from_the_wildcard_is_not_held_to_the_entrys_own_cap() {
    let spec = bounding(r#"{"acme":{"max_priority":10},"*":{"priority":50,"max_priority":100}}"#);
    assert_eq!(spec.validate_in(&stating(), &[]).err(), None);
}

/// A validation skips these checks for the unwritten table, so that table must pass them.
#[test]
fn the_unwritten_priority_table_passes_the_checks_a_validation_skips_for_it() {
    assert_eq!(check_priority(&PrioritySpec::default()), Ok(()));
}

struct AcmeAlone;

impl Callers for AcmeAlone {
    fn tenant(&self, id: &str) -> Option<&'static str> {
        (id != "acme").then_some(NO_TENANT)
    }
}

/// Ask the resolver as for `match.tenant`, skipping `*` in `tenants` because it names no tenant.
#[test]
fn a_tenant_no_request_of_the_host_is_of_is_refused_at_the_section() {
    let resolving = stating().resolving_callers(AcmeAlone);
    let answered = |section: &str| bounding(section).validate_in(&resolving, &[]).err();
    let refusal = answered(r#"{"acme":{},"nobody":{"max_priority":0},"*":{}}"#);
    assert_eq!(refusal, Some(refused("tenants", "nobody", NO_TENANT)));
    let said = refusal.map(|refusal| refusal.to_string());
    let reads = "tenants = nobody is not a tenant a request of this host is of";
    assert_eq!(said.as_deref(), Some(reads));
    #[cfg(feature = "in-process")]
    assert_eq!(answered(r#"{"acme":{},"*":{"max_priority":0}}"#), None);
}
