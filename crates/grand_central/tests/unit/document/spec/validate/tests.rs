use super::*;
use crate::{
    document::spec::tests::{doc, spec_with_binding, spec_with_rule},
    engine::{sticky_sessions::SessionSides, view::Phase},
};

#[test]
fn a_sessions_rule_runs_under_a_pair_and_under_epd_by_its_hosts_calls() {
    let built = |plan: &str, profiles: &str, sessions: &str| {
        spec_with_rule(
            &format!(r#""plan":"{plan}","profile":{profiles}"#),
            sessions,
        )
        .validate()
    };
    let under = |plan: &str, profiles: &str, sessions: &str| built(plan, profiles, sessions).err();
    let pair = r#"{"prefill":"q","decode":"q"}"#;
    let uncapped = r#"{"inflight_cap":65535}"#;
    let counted = |sessions: &str| {
        built("pd-pair", pair, sessions).map(|built| built.needs().session_in_flight)
    };
    assert_eq!(counted(uncapped), Ok(false));
    for capped in ["{}", r#"{"inflight_cap":4}"#] {
        assert_eq!(counted(capped), Ok(true), "{capped}");
    }
    let untold = r#"{"inflight_cap":65535,"rule_placed":"untold"}"#;
    assert_eq!(under("pd-pair", pair, untold), None);
    let some = StageRegistry::builtin();
    let on_file = |sessions: &str| {
        spec_with_rule(&format!(r#""plan":"pd-pair","profile":{pair}"#), sessions)
            .validate_in(&some, &[])
            .err()
    };
    assert_eq!(on_file(uncapped), None, "a rule that tells its stages");
    assert_eq!(on_file(untold), None, "a rule that keeps what it places");
    let untold_cap = r#"{"inflight_cap":4,"rule_placed":"untold"}"#;
    assert_eq!(under("pd-pair", pair, untold_cap), None);
    assert_eq!(on_file(untold_cap), None, "it keeps under a cap");
    for rule in [uncapped, untold, "{}"] {
        let single = spec_with_rule(r#""profile":"q""#, rule);
        assert_eq!(single.validate().err(), None, "{rule}");
        assert_eq!(single.validate_in(&some, &[]).err(), None, "{rule}");
    }
    let epd = r#"{"encode":"q","prefill":"q","decode":"q"}"#;
    let capped = "{}";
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

#[test]
fn a_sessions_rule_names_the_sides_of_a_pair_it_covers() {
    let bound = |binding: &str, sides: &str| {
        let fields = sides.strip_prefix(',').unwrap_or(sides);
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{{"headers":["x-session-id"],"routing_key":{{"sources":[{{"header":"x-session-id"}}]}}}},"profiles":{{"q":{{"pick":"random"}},"sticky":{{"pick":"manual"}}}},"sessions":{{"sticky":{{{fields}}}}},"bindings":[{{{binding},"sessions":"sticky"}}]}}"#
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
        r#"{"apiVersion":"smg.policy/v1","view":{"headers":["x-session-id"],"routing_key":{"sources":[{"header":"x-session-id"}]}},"profiles":{"q":{"pick":"random"}},"sessions":{"sticky":{"sides":["prefill"]}},"bindings":[{"match":{"model":"other"},"profile":"q"},{"profile":"q","sessions":"sticky"}]}"#,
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

fn pair_canary(matcher: &str, tenants: &str) -> String {
    format!(
        r#"{{"match":{{{matcher}}},"plan":"pd-pair","profile":{{"prefill":"p","decode":"p"}},"canary":{{"profile":{{"decode":"q"}},"tenants":{tenants}}}}}"#
    )
}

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

    let silent = stating().resolving_callers(Silent);
    assert_eq!(over(&silent, &named[0]), None);
    let replaced = silent.resolving_callers(Resolved);
    assert_eq!(
        over(&replaced, &named[0]),
        Some(refused("bindings[0].match.tenant", "nobody", NO_TENANT))
    );
}

fn bounding(section: &str) -> PolicySpec {
    doc(&format!(
        r#"{{"apiVersion":"smg.policy/v1","tenants":{section},"profiles":{{"p":{{"pick":"best"}}}}}}"#
    ))
}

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

#[cfg(feature = "in-process")]
#[test]
fn a_priority_read_from_the_wildcard_is_not_held_to_the_entrys_own_cap() {
    let spec = bounding(r#"{"acme":{"max_priority":10},"*":{"priority":50,"max_priority":100}}"#);
    assert_eq!(spec.validate_in(&stating(), &[]).err(), None);
}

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

#[test]
fn a_tenant_without_any_cap_may_state_any_priority() {
    let host = stating();
    for default in [0, -50] {
        let mut spec = bounding(r#"{"acme":{"priority":100},"*":{"priority":50}}"#);
        spec.view.priority.default = default;
        let checked = spec.validate_in(&host, &[]).err();
        #[cfg(feature = "in-process")]
        assert_eq!(checked, None, "default {default}");
        #[cfg(not(feature = "in-process"))]
        assert!(matches!(checked, Some(SpecError::NotInBuild { path, .. }) if path == "tenants"));
    }

    #[cfg(feature = "in-process")]
    {
        let inherited = bounding(r#"{"acme":{"max_priority":10},"*":{"priority":50}}"#);
        assert_eq!(inherited.validate_in(&host, &[]).err(), None);
    }

    for section in [
        r#"{"acme":{"priority":11,"max_priority":10}}"#,
        r#"{"acme":{"priority":11},"*":{"max_priority":10}}"#,
    ] {
        let refused = bounding(section)
            .validate_in(&host, &[])
            .expect_err("over explicit cap");
        assert_eq!(refused.field_path(), "tenants.acme.priority");
    }
}

#[test]
fn pd_pair_overflow_defaults_needs_and_loud_validation_errors() {
    use crate::document::spec::PdOverflowSpec;

    let base_profiles = r#""profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}}"#;
    let base_binding = r#""bindings":[{"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"}}]"#;

    // 1. Omitted overflow keeps pd_overflow = None.
    let without: PolicySpec = serde_json::from_str(&format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,{base_profiles},{base_binding}}}"#
    ))
    .expect("spec without overflow");
    let applied_without = crate::document::AppliedSpec::validate(&without).expect("valid");
    assert_eq!(applied_without.pd_overflow(), None);

    // 2. Empty overflow block parses to documented bidirectional overflow defaults and declares load + prompt_size needs.
    let with_defaults: PolicySpec = serde_json::from_str(&format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,"plans":{{"pd-pair":{{"overflow":{{}}}}}},{base_profiles},{base_binding}}}"#
    ))
    .expect("spec with default overflow");
    let applied = crate::document::AppliedSpec::validate(&with_defaults).expect("valid defaults");
    assert_eq!(applied.pd_overflow(), Some(PdOverflowSpec::default()));
    let overflow = applied.pd_overflow().unwrap();
    assert_eq!(overflow.prefill_load_threshold, 4);
    assert_eq!(overflow.max_overflow_prompt_tokens, 12_288);
    assert_eq!(overflow.decode_kv_ceiling_permille, 450);
    assert_eq!(overflow.decode_surge_kv_threshold_permille, 680);
    assert_eq!(overflow.prefill_kv_ceiling_permille, 650);
    assert!(applied.engine().needs().loads);
    assert!(applied.engine().needs().prompt_size);

    #[cfg(feature = "in-process")]
    {
        let controller_catalog = StageRegistry::builtin().asking_controller();
        let err = with_defaults
            .validate_in(&controller_catalog, &[])
            .expect_err("controller-backed catalog must refuse plans.pd-pair.overflow");
        assert_eq!(err.field_path(), "plans.pd-pair.overflow");

        let labelled_p2: PolicySpec = serde_json::from_str(
            r#"{
                "apiVersion":"smg.policy/v1",
                "generation":1,
                "view":{"labels":["tier=gold"]},
                "plans":{"pd-pair":{"overflow":{}}},
                "profiles":{
                    "p2":{"filter":["healthy"],"score":["least-requests"],"pick":"power-of-two"}
                },
                "bindings":[
                    {"match":{"model":"gold"},"plan":"pd-pair","labels":["tier=gold"],"profile":{"prefill":"p2","decode":"p2"}},
                    {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p2","decode":"p2"}}
                ]
            }"#,
        )
        .expect("labelled + unlabelled power-of-two overflow spec");
        let applied_p2 = crate::document::AppliedSpec::validate_in(
            &labelled_p2,
            &StageRegistry::builtin().holding_labels(),
            &[],
        )
        .expect("valid");
        assert!(
            !applied_p2.engine().pairs_drawn(),
            "hold_to_labels must not re-enable pairs_drawn when pd_overflow is active"
        );
    }

    let unknown = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,"plans":{{"pd-pair":{{"overflow":{{"unknown_knob":1}}}}}},{base_profiles},{base_binding}}}"#
    );
    assert!(serde_json::from_str::<PolicySpec>(&unknown).is_err());

    let bad_cases = [
        (
            r#"{"prefill_load_threshold":0}"#,
            "plans.pd-pair.overflow.prefill_load_threshold",
        ),
        (
            r#"{"max_overflow_prompt_tokens":0}"#,
            "plans.pd-pair.overflow.max_overflow_prompt_tokens",
        ),
        (
            r#"{"decode_kv_ceiling_permille":1001}"#,
            "plans.pd-pair.overflow.decode_kv_ceiling_permille",
        ),
        (
            r#"{"decode_surge_kv_threshold_permille":0}"#,
            "plans.pd-pair.overflow.decode_surge_kv_threshold_permille",
        ),
        (
            r#"{"decode_surge_kv_threshold_permille":1001}"#,
            "plans.pd-pair.overflow.decode_surge_kv_threshold_permille",
        ),
        (
            r#"{"prefill_kv_ceiling_permille":1001}"#,
            "plans.pd-pair.overflow.prefill_kv_ceiling_permille",
        ),
        (
            r#"{"decode_kv_ceiling_permille":680,"decode_surge_kv_threshold_permille":680}"#,
            "plans.pd-pair.overflow.decode_kv_ceiling_permille",
        ),
        (
            r#"{"decode_kv_ceiling_permille":750,"decode_surge_kv_threshold_permille":680}"#,
            "plans.pd-pair.overflow.decode_kv_ceiling_permille",
        ),
    ];
    for (block, expected_path) in bad_cases {
        let doc: PolicySpec = serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,"plans":{{"pd-pair":{{"overflow":{block}}}}},{base_profiles},{base_binding}}}"#
        ))
        .unwrap_or_else(|e| panic!("parse {block}: {e}"));
        let Err(err) = doc.validate() else {
            panic!("expected validation failure for {block}");
        };
        assert_eq!(
            err.field_path(),
            expected_path,
            "wrong field path for {block}: {err}"
        );
    }
}
