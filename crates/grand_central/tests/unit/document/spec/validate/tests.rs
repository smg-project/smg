use super::*;
use crate::{
    document::spec::tests::{doc, spec_with_binding},
    engine::view::Phase,
};

/// A sessions rule runs under the single plan, and on the two sides of
/// a pair, under a cap or under none. A cap under the pair makes the
/// document's engine read a worker's count of a key's requests, the
/// schema's default cap as one that is written. A rule that keeps what
/// it places from the profile runs under a pair in the build of either
/// host. A host that makes the lifecycle's calls by the decision in its
/// own hand tells each side by the pick it holds, where each side states
/// its own word. One that tells a lease's words off a file of leases
/// tells each side by the word its file keeps for that side.
///
/// Under `epd` the rule runs on the pair's two sides, under either word,
/// in the build of either host: an encode request's pair is filed as a
/// pair's is. A cap makes the document's engine read a key's count as
/// under a pair.
///
/// A gateway's sticky map places each role of a pair under that role's
/// own key, and hands its policy no request it placed
/// (`PolicyRegistry::select_sticky`, in
/// `model_gateway/src/policies/registry.rs`).
#[test]
fn a_sessions_rule_runs_under_a_pair_and_under_epd_by_its_hosts_calls() {
    let built = |plan: &str, profiles: &str, sessions: &str| {
        spec_with_binding(&format!(
            r#"{{"plan":"{plan}","profiles":{profiles},"sessions":{sessions}}}"#
        ))
        .validate()
    };
    let under = |plan: &str, profiles: &str, sessions: &str| built(plan, profiles, sessions).err();
    let pair = r#"{"prefill":"q","decode":"q"}"#;
    let uncapped = r#"{"sticky_header":"x-session-id","inflight_cap":65535}"#;
    // Whether the pair's engine reads the count of a key's requests.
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
        spec_with_binding(&format!(
            r#"{{"plan":"pd-pair","profiles":{pair},"sessions":{sessions}}}"#
        ))
        .validate_in(&some, &[])
        .err()
    };
    assert_eq!(on_file(uncapped), None, "a rule that tells its stages");
    assert_eq!(on_file(untold), None, "a rule that keeps what it places");
    // Such a rule is taken under a cap too, in the build of either host.
    let untold_cap = r#"{"sticky_header":"x-session-id","inflight_cap":4,"rule_placed":"untold"}"#;
    assert_eq!(under("pd-pair", pair, untold_cap), None);
    assert_eq!(on_file(untold_cap), None, "it keeps under a cap");
    // The single plan takes each of the three, under either host.
    for rule in [uncapped, untold, r#"{"sticky_header":"x-session-id"}"#] {
        let single = spec_with_binding(&format!(r#"{{"profile":"q","sessions":{rule}}}"#));
        assert_eq!(single.validate().err(), None, "{rule}");
        assert_eq!(single.validate_in(&some, &[]).err(), None, "{rule}");
    }
    let epd = r#"{"encode":"q","prefill":"q","decode":"q"}"#;
    let capped = r#"{"sticky_header":"x-session-id"}"#;
    for rule in [uncapped, untold, capped] {
        assert_eq!(under("epd", epd, rule), None, "{rule}");
    }
    // The build of a host that tells a lease's words off a file: whether
    // its engine reads the count of a key's requests under `epd`.
    let epd_on_file = |sessions: &str| {
        spec_with_binding(&format!(
            r#"{{"plan":"epd","profiles":{epd},"sessions":{sessions}}}"#
        ))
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
    // The rule's needs are the pair's two sides': the encode phase
    // takes none of them, by any of the engine's three answers.
    let ruled = built("epd", epd, capped).expect("a rule under epd");
    let bare = spec_with_binding(&format!(r#"{{"plan":"epd","profiles":{epd}}}"#))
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

/// A sessions rule under a pair names the sides it covers (`sides`):
/// `prefill`, `decode` or both, each once and in either order. Left
/// out, the rule covers both sides, and a document that names none
/// writes no `sides` key. The pair is the `pd-pair` plan's, or the one
/// of the `epd` plan: a list is read the same under both.
///
/// The check refuses, each by the field's path: a list under the single
/// plan, an empty list and a side named twice. It refuses the encode
/// side and every other name too. A list that leaves out a side whose
/// picker leaves the placement to the rule is not in this build, by the
/// path of that side's profile.
///
/// A gateway's sticky map places a role at a time. It asks the role's
/// policy, and leaves the role to one that keeps a routing key's
/// handling to itself: `manual` and `consistent_hashing` (`sticky_for`
/// in `model_gateway/src/policies/registry.rs`).
#[test]
fn a_sessions_rule_names_the_sides_of_a_pair_it_covers() {
    // One binding under a rule, beside the profile `q` and the profile
    // `sticky`, whose picker leaves the placement to the rule.
    let bound = |binding: &str, sides: &str| {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{{"headers":["x-session-id"]}},"profiles":{{"q":{{"pick":"random"}},"sticky":{{"pick":"manual"}}}},"bindings":[{{{binding},"sessions":{{"sticky_header":"x-session-id"{sides}}}}}]}}"#
        ))
    };
    let pair = |prefill: &str, decode: &str| {
        format!(r#""plan":"pd-pair","profiles":{{"prefill":"{prefill}","decode":"{decode}"}}"#)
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
    // The type's own default is that rule: one built in code that names
    // no side covers both.
    assert_eq!(SessionSides::default(), SessionSides::Any);
    for (sides, rule) in [
        (r#"["prefill"]"#, SessionSides::Prefill),
        (r#"["decode"]"#, SessionSides::Decode),
        (r#"["prefill","decode"]"#, SessionSides::Any),
        (r#"["decode","prefill"]"#, SessionSides::Any),
    ] {
        assert_eq!(covered(&named(sides)), rule, "{sides}");
    }
    // The rule as a document writes it.
    let written = |sides: &str| {
        let document = serde_json::to_value(bound(&plain, sides)).expect("a document");
        document["bindings"][0]["sessions"].clone()
    };
    assert_eq!(written("").get("sides"), None);
    let decode = written(&named(r#"["decode"]"#));
    assert_eq!(decode["sides"], serde_json::json!(["decode"]));
    // A `null` is the field left out, under the single plan too.
    let single = bound(r#""profile":"q""#, &named("null")).validate();
    assert!(single.is_ok(), "{:?}", single.err());

    // Under `epd` a list names the sides of the plan's pair, as under
    // `pd-pair`: the rule covers the sides it names.
    let three = |prefill: &str, decode: &str| {
        format!(
            r#""plan":"epd","profiles":{{"encode":"q","prefill":"{prefill}","decode":"{decode}"}}"#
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
            r#""profile":"q""#,
            r#"["prefill"]"#,
            "left out under the single plan: a single request has one side",
        ),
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
        // A third item is read as the first two are.
        (
            plain.as_str(),
            r#"["prefill","decode","decode"]"#,
            "a list that names each side once",
        ),
        (plain.as_str(), r#"["encode"]"#, other),
        (plain.as_str(), r#"["prefill","both"]"#, other),
        // A name is read as written, with a space before it, behind it
        // or both.
        (plain.as_str(), r#"[" decode"]"#, other),
        (plain.as_str(), r#"["decode "]"#, other),
        (plain.as_str(), r#"[" decode "]"#, other),
    ] {
        let refused = bound(binding, &named(sides)).validate().err();
        let by_name = SpecError::BadSessions {
            index: 0,
            name: "sides",
            reason,
        };
        assert_eq!(refused.as_ref(), Some(&by_name), "{sides}");
        assert_eq!(by_name.field_path(), "bindings[0].sessions.sides");
        assert_eq!(
            by_name.to_string(),
            format!("binding 0: sessions sides is not {reason}")
        );
    }
    // A refusal names its own binding: the second of two here.
    let second = doc(&format!(
        r#"{{"apiVersion":"smg.policy/v1","view":{{"headers":["x-session-id"]}},"profiles":{{"q":{{"pick":"random"}}}},"bindings":[{{"match":{{"model":"other"}},"profile":"q"}},{{{plain},"sessions":{{"sticky_header":"x-session-id","sides":[]}}}}]}}"#
    ));
    let by_name = SpecError::BadSessions {
        index: 1,
        name: "sides",
        reason: "a list of one side at least: leave it out for both",
    };
    assert_eq!(second.validate().err().as_ref(), Some(&by_name));
    assert_eq!(by_name.field_path(), "bindings[1].sessions.sides");
    // A side whose picker leaves the placement to the rule is not left
    // out: the binding's one rule would not place it, and it holds no
    // second.
    for (binding, sides, side) in [
        (&by_prefill, r#"["decode"]"#, "prefill"),
        (&by_decode, r#"["prefill"]"#, "decode"),
        (&three_by_prefill, r#"["decode"]"#, "prefill"),
        (&three_by_decode, r#"["prefill"]"#, "decode"),
    ] {
        let lacking = SpecError::NotInBuild {
            path: format!("bindings[0].profiles.{side}"),
            what: BY_RULE_ON_A_SIDE_LEFT_OUT,
        };
        let refused = bound(binding, &named(sides)).validate().err();
        assert_eq!(refused, Some(lacking), "{sides}");
    }
    // A canary's profile of a side is held to the same, by its own path,
    // over a catalog that takes a pair's canary. Under a rule that covers
    // the side it stands.
    let says = StageRegistry::builtin().following_first_decisions();
    for (sides, side) in [(r#"["decode"]"#, "prefill"), (r#"["prefill"]"#, "decode")] {
        let canary = format!(r#""canary":{{"profiles":{{"{side}":"sticky"}},"percent":5}}"#);
        let binding = format!("{plain},{canary}");
        let lacking = SpecError::NotInBuild {
            path: format!("bindings[0].canary.profiles.{side}"),
            what: BY_RULE_ON_A_SIDE_LEFT_OUT,
        };
        let refused = bound(&binding, &named(sides)).validate_in(&says, &[]);
        assert_eq!(refused.err(), Some(lacking), "{sides}");
        let covered = bound(&binding, "").validate_in(&says, &[]);
        assert_eq!(covered.err(), None, "{side}");
    }
    assert_eq!(
        BY_RULE_ON_A_SIDE_LEFT_OUT,
        "a picker that places by the sessions rule on a side the rule's `sessions.sides` leaves out",
    );
    // Such a side stands under a rule that names it, alone or beside
    // the other side, and under one that names none.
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

/// An index key, with a count of the times it is read.
struct Read<'a>(&'a str, &'a std::cell::Cell<usize>);

impl AsRef<str> for Read<'_> {
    fn as_ref(&self) -> &str {
        self.1.set(self.1.get() + 1);
        self.0
    }
}

/// The overlap pass reads each index key once, whatever their number: a
/// thousand keys are a thousand reads and eight thousand are eight
/// thousand. A pass over every pair reads them by the square.
#[test]
fn the_overlap_pass_reads_each_index_key_once() {
    for entries in [1_000, 8_000] {
        // A prefix and a suffix by turns, of two literal lengths: no two
        // overlap, so no pass ends early.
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

/// The pass over every pair, as the check ran before: the measure of
/// the pair the overlap pass names.
fn pairwise<'a>(keys: &[&'a str]) -> Option<(&'a str, &'a str)> {
    let ambiguous = |a: &str, b: &str| matches!((side(a), side(b)), (Some((sa, la)), Some((sb, lb))) if sa != sb && la == lb);
    keys.iter().enumerate().find_map(|(place, first)| {
        let second = keys[place + 1..]
            .iter()
            .find(|second| ambiguous(first, second))?;
        Some((*first, *second))
    })
}

/// The next of a draw's numbers, under `bound`.
fn below(state: &mut u64, bound: u64) -> usize {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    usize::try_from((*state >> 33) % bound).expect("under the bound")
}

/// The pair refused is the pair a pass over every pair names: the first
/// key with a later partner, and its first partner. Four thousand key
/// sets by draw, of ids, prefixes, suffixes and `*`, in the map's order.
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

/// Why no request of the test host is of a tenant, or in a band.
const NO_TENANT: &str = "a tenant a request of this host is of";
const NO_BAND: &str = "a range that holds a band from 0 to 9";

/// A test host's answers of its callers: no request of it is of the tenant
/// `nobody`, and none is in a band under 0 or over 9.
struct Resolved;

impl Callers for Resolved {
    fn tenant(&self, id: &str) -> Option<&'static str> {
        (id == "nobody").then_some(NO_TENANT)
    }

    fn band(&self, min: i32, max: i32) -> Option<&'static str> {
        (min > 9 || max < 0).then_some(NO_BAND)
    }
}

/// A test host that writes the tenant's question alone.
struct TenantsAlone;

impl Callers for TenantsAlone {
    fn tenant(&self, id: &str) -> Option<&'static str> {
        (id == "nobody").then_some(NO_TENANT)
    }
}

/// The catalog of a host that states both facts of a caller and takes a
/// pair's canary. It says neither word of this file's last cases.
fn stating() -> StageRegistry {
    StageRegistry::builtin()
        .stating_tenants()
        .stating_priorities()
        .following_first_decisions()
}

/// The refusal of the field at `path`, written `value`, for `reason`.
fn refused(path: &str, value: &str, reason: &'static str) -> SpecError {
    SpecError::BadField {
        path: path.to_owned(),
        value: value.to_owned(),
        reason,
    }
}

/// The refusal of the shadow of the binding at `index`.
fn outside(index: usize) -> SpecError {
    SpecError::NotInBuild {
        path: format!("bindings[{index}].shadow"),
        what: "a shadow outside the single phase",
    }
}

/// A binding of the pair plan with a canary on its decode side that takes
/// the pairs of `tenants`, the ids of a JSON list. `matcher` is its match,
/// the fields of a JSON object.
fn pair_canary(matcher: &str, tenants: &str) -> String {
    format!(
        r#"{{"match":{{{matcher}}},"plan":"pd-pair","profiles":{{"prefill":"p","decode":"p"}},"canary":{{"profiles":{{"decode":"q"}},"tenants":{tenants}}}}}"#
    )
}

/// A binding whose shadow by one profile no lone request reaches under a
/// host that asks one at the `single` phase alone. `profile` is its live
/// profile.
fn never_run(profile: &str) -> String {
    format!(r#"{{"match":{{"phase":["decode"]}},"profile":"{profile}","shadow":"q"}}"#)
}

/// Over a catalog whose host says what a caller of its requests can be
/// ([`StageRegistry::resolving_callers`]), the validator refuses a caller
/// no request of that host has at each place a document names one: a
/// binding's `match.tenant`, an entry of its canary's `tenants`, and its
/// `match.priority`. A pair's binding is asked as a binding of one profile
/// is. The refusal is the field's path, its value as written and the
/// host's own reason. A priority bound the document leaves out is asked at
/// the end of its numbers. A caller the host has is taken, at each place.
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
        // A pair's binding: its canary's entry, and its own match.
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
            r#"{"match":{"priority":{"min":10}},"profile":"p"}"#,
            "bindings[0].match.priority",
            r#"{"min":10}"#,
            NO_BAND,
        ),
        (
            r#"{"match":{"priority":{"max":-1}},"profile":"p"}"#,
            "bindings[0].match.priority",
            r#"{"max":-1}"#,
            NO_BAND,
        ),
        (
            r#"{"match":{"priority":{"min":10,"max":12}},"profile":"p"}"#,
            "bindings[0].match.priority",
            r#"{"min":10,"max":12}"#,
            NO_BAND,
        ),
        // A later binding's field is named by that binding's place.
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
    // The refusal as a document's writer reads it.
    let said = answered(r#"{"match":{"tenant":"nobody"},"profile":"p"}"#)
        .map(|refusal| refusal.to_string());
    let reads = format!("bindings[0].match.tenant = nobody is not {NO_TENANT}");
    assert_eq!(said, Some(reads));

    let pair_taken = pair_canary("", r#"["acme"]"#);
    for taken in [
        r#"{"match":{"tenant":"acme"},"profile":"p"}"#,
        r#"{"profile":"p","canary":{"profile":"q","tenants":["acme"]}}"#,
        pair_taken.as_str(),
        r#"{"match":{"priority":{"max":5}},"profile":"p"}"#,
        r#"{"match":{"priority":{"min":9}},"profile":"p"}"#,
        r#"{"match":{"priority":{"min":0,"max":9}},"profile":"p"}"#,
    ] {
        assert_eq!(answered(taken), None, "{taken}");
    }
    // A range whose `min` is above its `max` is the document's own to
    // refuse, by its bound, where the host answers nothing of it.
    assert_eq!(
        answered(r#"{"match":{"priority":{"min":5,"max":1}},"profile":"p"}"#),
        Some(refused(
            "bindings[0].match.priority.min",
            "5",
            "at or below max"
        ))
    );
}

/// Of two faults the validator answers the one it asks first. The host's
/// judge comes first, then the callers, then the shadow no lone request
/// reaches, then the document's content. The callers are asked binding by
/// binding in the document's order, and in a binding its tenants come
/// first, its match's and then its canary's, then its band.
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
    let both = stating()
        .judged_by(hosts)
        .resolving_callers(Resolved)
        .asking_singles_at_the_single_phase();
    let answered = |bindings: &str, generation: u64| {
        let mut document = spec_with_binding(bindings);
        document.generation = generation;
        document.validate_in(&both, &[]).err()
    };
    let nobody = |at: &str| Some(refused(at, "nobody", NO_TENANT));
    let no_band = |at: &str| Some(refused(at, r#"{"min":10}"#, NO_BAND));

    // Inside one binding.
    let two_tenants = r#"{"match":{"tenant":"nobody"},"profile":"p","canary":{"profile":"q","tenants":["nobody"]}}"#;
    assert_eq!(answered(two_tenants, 1), nobody("bindings[0].match.tenant"));
    let canary_and_band = pair_canary(r#""priority":{"min":10}"#, r#"["acme","nobody"]"#);
    assert_eq!(
        answered(&canary_and_band, 1),
        nobody("bindings[0].canary.tenants")
    );
    let tenant_and_band = r#"{"match":{"tenant":"nobody","priority":{"min":10}},"profile":"p"}"#;
    assert_eq!(
        answered(tenant_and_band, 1),
        nobody("bindings[0].match.tenant")
    );

    // Across two bindings the earlier binding answers, whichever its field.
    let by_band = r#"{"match":{"model":"a","priority":{"min":10}},"profile":"p"}"#;
    let by_tenant = r#"{"match":{"model":"b","tenant":"nobody"},"profile":"p"}"#;
    assert_eq!(
        answered(&format!("{by_band},{by_tenant}"), 1),
        no_band("bindings[0].match.priority")
    );
    assert_eq!(
        answered(&format!("{by_tenant},{by_band}"), 1),
        nobody("bindings[0].match.tenant")
    );

    // A caller ahead of a shadow no lone request reaches, in either order
    // of their bindings, and that shadow ahead of the content's fault.
    let shadow = never_run("p");
    assert_eq!(
        answered(&format!("{shadow},{by_tenant}"), 1),
        nobody("bindings[1].match.tenant")
    );
    assert_eq!(
        answered(&format!("{by_tenant},{shadow}"), 1),
        nobody("bindings[0].match.tenant")
    );
    assert_eq!(answered(&shadow, 1), Some(outside(0)));
    assert_eq!(answered(&never_run("nowhere"), 1), Some(outside(0)));

    // A caller ahead of the content's fault: a profile the document does
    // not hold, and a version this build does not read.
    let unheld = r#"{"match":{"tenant":"nobody"},"profile":"nowhere"}"#;
    assert_eq!(answered(unheld, 1), nobody("bindings[0].match.tenant"));
    let mut unread = spec_with_binding(r#"{"match":{"tenant":"nobody"},"profile":"p"}"#);
    unread.api_version = "smg.policy/v0".to_owned();
    assert_eq!(
        unread.validate_in(&both, &[]).err(),
        nobody("bindings[0].match.tenant")
    );

    // The host's judge ahead of each.
    assert_eq!(answered(unheld, 7), judged);
    assert_eq!(answered(&shadow, 7), judged);
    assert_eq!(answered(&format!("{by_band},{shadow}"), 7), judged);
}

/// A catalog that says neither word is asked nothing: the validator
/// answers a document over it as it did. A host that states both facts of
/// a caller takes any tenant and any band, and the stock table refuses the
/// field as not in this build. A shadow no lone request reaches under
/// another host stands over both. A word a host says alone asks its own
/// question alone, and a question of [`Callers`] a host does not write
/// answers nothing.
#[test]
fn a_catalog_that_says_neither_word_answers_as_it_did() {
    let named = [
        r#"{"match":{"tenant":"nobody"},"profile":"p"}"#.to_owned(),
        r#"{"profile":"p","canary":{"profile":"q","tenants":["nobody"]}}"#.to_owned(),
        r#"{"match":{"priority":{"min":10}},"profile":"p"}"#.to_owned(),
        pair_canary("", r#"["acme"]"#),
        never_run("p"),
    ];
    let over = |catalog: &StageRegistry, bindings: &str| {
        spec_with_binding(bindings).validate_in(catalog, &[]).err()
    };
    for bindings in &named {
        assert_eq!(over(&stating(), bindings), None, "{bindings}");
    }
    // The stock table opens no field of a caller, and takes the shadow.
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
    assert_eq!(
        over(&stock, &named[2]),
        lacking("bindings[0].match.priority", "the priority matcher")
    );
    assert_eq!(over(&stock, &named[4]), None);

    // The shadow's word alone asks nothing of a caller, and the callers'
    // word alone takes the shadow.
    let singles = stating().asking_singles_at_the_single_phase();
    for bindings in &named[..4] {
        assert_eq!(over(&singles, bindings), None, "{bindings}");
    }
    assert_eq!(over(&singles, &named[4]), Some(outside(0)));
    let resolving = stating().resolving_callers(Resolved);
    assert_eq!(over(&resolving, &named[4]), None);

    // A host that writes the tenant's question alone: the band is asked
    // of the trait's own answer, which refuses nothing.
    let tenants = stating().resolving_callers(TenantsAlone);
    assert_eq!(
        over(&tenants, &named[0]),
        Some(refused("bindings[0].match.tenant", "nobody", NO_TENANT))
    );
    assert_eq!(over(&tenants, &named[2]), None);
    // A later call replaces the answers.
    let replaced = tenants.resolving_callers(Resolved);
    assert_eq!(
        over(&replaced, &named[2]),
        Some(refused(
            "bindings[0].match.priority",
            r#"{"min":10}"#,
            NO_BAND
        ))
    );
}

/// A host that asks a lone request at the `single` phase alone says so on
/// its catalog ([`StageRegistry::asking_singles_at_the_single_phase`]),
/// and the validator refuses over it a shadow by one profile whose binding
/// leaves the `single` phase out, as not in this build and by the shadow's
/// path. Under no phase list, and under one that holds `single`, the
/// shadow is taken. A pair's shadows by side are taken: they are reached
/// where the pair is decided.
#[test]
fn a_shadow_no_lone_request_reaches_is_refused_over_a_host_that_says_so() {
    let singles = StageRegistry::builtin().asking_singles_at_the_single_phase();
    let answered = |bindings: &str| spec_with_binding(bindings).validate_in(&singles, &[]).err();
    let scoped =
        |phases: &str| format!(r#"{{"match":{{"phase":{phases}}},"profile":"p","shadow":"q"}}"#);
    for phases in [r#"["decode"]"#, r#"["prefill"]"#, r#"["prefill","decode"]"#] {
        assert_eq!(answered(&scoped(phases)), Some(outside(0)), "{phases}");
    }
    for phases in ["[]", r#"["single"]"#, r#"["single","decode"]"#] {
        assert_eq!(answered(&scoped(phases)), None, "{phases}");
    }
    assert_eq!(answered(r#"{"profile":"p","shadow":"q"}"#), None);
    // The first such binding is named, by its own place.
    let second = format!(
        r#"{{"match":{{"model":"m"}},"profile":"p"}},{}"#,
        never_run("p")
    );
    assert_eq!(answered(&second), Some(outside(1)));
    // The refusal as a document's writer reads it.
    let said = answered(&never_run("p")).map(|refusal| refusal.to_string());
    let reads = "bindings[0].shadow: a shadow outside the single phase is not in this build";
    assert_eq!(said.as_deref(), Some(reads));
    // A pair's shadows by side.
    let pair = r#"{"plan":"pd-pair","profiles":{"prefill":"p","decode":"p"},"shadow":{"prefill":"q","decode":"q"}}"#;
    assert_eq!(answered(pair), None);
}

/// A document whose `tenants` is the JSON object `section`.
fn bounding(section: &str) -> PolicySpec {
    doc(&format!(
        r#"{{"apiVersion":"smg.policy/v1","tenants":{section},"profiles":{{"p":{{"pick":"best"}}}}}}"#
    ))
}

/// A document that states a tenant's highest band (`tenants`) is taken by
/// a host that states each request's tenant and its band, in a build with
/// the engine over worker lists. Under a host that says one of the two
/// words, or neither, the section is told as not in this build, by its
/// path. A section with no entry asks nothing of a host. A fault of the
/// section's shape outranks what the build lacks: an empty id, and more
/// than 1,024 ids. The key `"*"` stands beside the ids and is not counted.
#[test]
fn a_tenants_section_is_taken_by_a_host_that_states_tenants_and_bands() {
    let section = bounding(r#"{"acme":{"max_priority":-1},"*":{"max_priority":0}}"#);
    let lacks = || SpecError::NotInBuild {
        path: "tenants".to_owned(),
        what: "a tenant's highest band",
    };
    let stock = StageRegistry::builtin;
    for host in [
        stock(),
        stock().stating_tenants(),
        stock().stating_priorities(),
    ] {
        assert_eq!(section.validate_in(&host, &[]).err(), Some(lacks()));
        let empty = bounding("{}").validate_in(&host, &[]);
        assert!(empty.is_ok(), "a section with no entry asks nothing");
    }
    let said = "tenants: a tenant's highest band is not in this build";
    assert_eq!(lacks().to_string(), said);
    let both = stock().stating_tenants().stating_priorities();
    // The section reads a request's tenant and its band: its host states
    // both of each request under it.
    #[cfg(feature = "in-process")]
    {
        let taken = section.validate_in(&both, &[]).expect("the section");
        assert_eq!(taken.asks_of_callers(), (true, true));
        let unread = bounding("{}").validate_in(&both, &[]).expect("none");
        assert_eq!(unread.asks_of_callers(), (false, false));
    }
    #[cfg(not(feature = "in-process"))]
    assert_eq!(section.validate_in(&both, &[]).err(), Some(lacks()));

    // An empty id is refused, under a host that would not take the section.
    let unnamed = bounding(r#"{"":{"max_priority":0}}"#);
    let refusal = unnamed.validate_in(&stock(), &[]).err();
    assert_eq!(refusal, Some(refused("tenants", "\"\"", "a tenant id")));
    let said = refusal.map(|refusal| refusal.to_string());
    assert_eq!(said.as_deref(), Some(r#"tenants = "" is not a tenant id"#));

    // The most ids stand beside the key `"*"`, and one more is refused by
    // the section's path.
    let listing = |ids: usize| {
        let ids = (0..ids).map(|at| format!(r#""tenant-{at}":{{}}"#));
        let entries: Vec<String> = ids.chain([r#""*":{}"#.to_owned()]).collect();
        bounding(&format!("{{{}}}", entries.join(",")))
    };
    #[cfg(feature = "in-process")]
    assert!(listing(1_024).validate_in(&both, &[]).is_ok());
    let over = SpecError::TooManyListed {
        path: "tenants",
        count: 1_025,
        max: 1_024,
    };
    assert_eq!(listing(1_025).validate_in(&stock(), &[]).err(), Some(over));
}

/// A test host none of whose requests is of a tenant but `acme`.
struct AcmeAlone;

impl Callers for AcmeAlone {
    fn tenant(&self, id: &str) -> Option<&'static str> {
        (id != "acme").then_some(NO_TENANT)
    }
}

/// Over a catalog whose host says what a caller of its requests can be,
/// each id of the section is asked of the host's rule for a tenant, as a
/// binding's `match.tenant` is. An id that no request of the host has is
/// refused by the section's path, with the id and the host's reason. The
/// key `"*"` names no tenant, and the host is not asked of it.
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
