//! A rate limit's `tenants`: the amounts of their own that named tenants state. How a document
//! reads and writes them, what the validator holds an entry to, and whose amounts judge a request.

use serde_json::json;

use super::*;
use crate::document::{TenantRateLimit, TenantSpec};

/// The path of the map under the one rate limit that [`naming`] writes.
const OF_LIMIT: &str = "admissions.held.rate_limits[0].tenants";

/// A document whose one binding names the admission `held`, written as `admission`, and whose
/// `tenants` lists each id of `listed`.
fn listed_under(admission: Value, listed: &[&str]) -> PolicySpec {
    let mut document = holding(admission);
    let entries = listed
        .iter()
        .map(|id| ((*id).to_owned(), TenantSpec::default()));
    document.tenants.extend(entries);
    document
}

/// [`listed_under`] an admission of the one rate limit `limit`.
fn naming(limit: Value, listed: &[&str]) -> PolicySpec {
    listed_under(json!({ "rate_limits": [limit] }), listed)
}

/// A limit of 60 requests a minute for each tenant, with `tenants` written as `entries`.
fn of_sixty(entries: Value) -> Value {
    json!({ "requests_per_minute": 60, "tenants": entries })
}

fn stating() -> StageRegistry {
    StageRegistry::builtin().stating_tenants()
}

/// A limit is written back as it was written, each of an entry's six amounts too. A map with no
/// entry reads as one left out, down to the document's bytes and digest.
#[test]
fn a_limit_reads_its_tenants_amounts_and_writes_them_back() {
    let example = json!({
        "requests_per_minute": 60,
        "tokens_per_minute": 200_000,
        "uncached_tokens_per_minute": 100_000,
        "cached_tokens_per_minute": 100_000,
        "output_tokens_per_minute": 50_000,
        "input_tokens_per_minute": 150_000,
        "mode": "enforce",
        "tenants": {
            "team-a": { "requests_per_minute": 300 },
            "team-b": {
                "requests_per_minute": 1,
                "tokens_per_minute": 2,
                "uncached_tokens_per_minute": 3,
                "cached_tokens_per_minute": 4,
                "output_tokens_per_minute": 5,
                "input_tokens_per_minute": 6
            }
        }
    });
    let document = naming(example.clone(), &["team-a", "team-b"]);
    assert!(taken_where_built(&document, &stating()));
    let back = serde_json::to_value(&document.admissions["held"]).expect("JSON");
    assert_eq!(back["rate_limits"][0], example);

    let plain = listing(json!({ "rate_limits": [{ "requests_per_minute": 60 }] }));
    let empty = listing(json!({ "rate_limits": [of_sixty(json!({}))] }));
    assert!(empty.validate().is_ok());
    let bytes = |document: &PolicySpec| serde_json::to_string(document).expect("JSON");
    assert_eq!(bytes(&empty), bytes(&plain));
    let digest = |document: &PolicySpec| document.digest().expect("a digest").to_string();
    assert_eq!(digest(&empty), digest(&plain));
}

/// A word that an entry does not take, an id written twice and a number that is no amount are
/// refused where the document is read. An entry takes the six amounts and nothing else.
#[test]
fn an_entry_takes_the_six_amounts_alone_where_the_document_is_read() {
    let read = |entries: &str| {
        let written = format!(r#"{{ "requests_per_minute": 60, "tenants": {entries} }}"#);
        serde_json::from_str::<AdmissionRateLimit>(&written)
    };
    let taken = read(r#"{ "a": { "requests_per_minute": 10 }, "b": { "tokens_per_minute": 9 } }"#);
    let taken = serde_json::to_value(taken.expect("two entries")).expect("JSON");
    assert_eq!(taken["tenants"]["b"], json!({ "tokens_per_minute": 9 }));
    for entries in [
        "null",
        r#"["a"]"#,
        r#"{ "a": { "requests_per_minute": 10 }, "a": { "requests_per_minute": 20 } }"#,
        r#"{ "a": { "mode": "enforce" } }"#,
        r#"{ "a": { "burst_s": 10 } }"#,
        r#"{ "a": { "shared": false } }"#,
        r#"{ "a": { "refusal": { "status": 503 } } }"#,
        r#"{ "a": { "tenants": {} } }"#,
        r#"{ "a": { "requests_per_minute": -1 } }"#,
        r#"{ "a": { "requests_per_minute": 4294967296 } }"#,
        r#"{ "a": { "requests_per_minute": 1.5 } }"#,
        r#"{ "a": 300 }"#,
        r#"{ "a": [300] }"#,
    ] {
        assert!(read(entries).is_err(), "{entries}");
    }
}

/// An entry reads from a map alone, in JSON and in YAML. A list in its place, which a reader by
/// position takes as the entry's first amounts, is refused whatever it holds.
#[test]
fn an_entry_reads_from_a_map_alone_in_json_and_in_yaml() {
    const NO_LIST: &str = "invalid type: sequence, expected a map";
    let json = |entry: &str| serde_json::from_str::<TenantRateLimit>(entry);
    let yaml = |entry: &str| serde_yaml::from_str::<TenantRateLimit>(entry);
    let six_hundred = TenantRateLimit {
        requests_per_minute: Some(600),
        ..TenantRateLimit::default()
    };
    let map = r#"{ "requests_per_minute": 600 }"#;
    assert_eq!(json(map).ok(), Some(six_hundred));
    assert_eq!(yaml("requests_per_minute: 600").ok(), Some(six_hundred));
    let lists = [
        "[600]",
        "[]",
        "[null, 600]",
        "[600, null, null, null, null, null]",
    ];
    for list in lists {
        let refused = json(list).map_err(|refused| refused.to_string().contains(NO_LIST));
        assert_eq!(refused, Err(true), "{list} in JSON");
    }
    for list in lists.into_iter().chain(["- 600\n"]) {
        let refused = yaml(list).map_err(|refused| refused.to_string().contains(NO_LIST));
        assert_eq!(refused, Err(true), "{list:?} in YAML");
    }
    // A key that is no amount is refused by its name, and a value that is no amount as one.
    let told = |entry: &str| json(entry).expect_err("refused").to_string();
    for (key, written) in [
        ("burst_s", r#"{ "burst_s": 10 }"#),
        ("mode", r#"{ "mode": "enforce" }"#),
    ] {
        let unknown = told(written);
        let want = format!("unknown field `{key}`, expected one of ");
        assert!(unknown.starts_with(&want), "{written}: {unknown}");
    }
    let no_number = told(r#"{ "tokens_per_minute": "9" }"#);
    assert!(no_number.contains("expected u32"), "{no_number}");
    assert!(yaml("tokens_per_minute: .nan").is_err(), "not finite");
    let once = "the key `tokens_per_minute` is written twice";
    for dup in [
        r#"{ "tokens_per_minute": 1, "tokens_per_minute": 2 }"#,
        r#"{ "tokens_per_minute": null, "tokens_per_minute": 2 }"#,
    ] {
        let twice = told(dup);
        assert!(twice.starts_with(once), "{dup}: {twice}");
    }
}

/// A document that writes an entry as a list is refused at the entry where it is read, in YAML
/// and in JSON: a list read by position would raise a listed tenant's amounts.
#[cfg(feature = "operator")]
mod as_a_list {
    use super::*;
    use crate::document::operator::{Format, SpecRejected};

    const YAML: &str = r#"apiVersion: smg.policy/v1
profiles:
  default:
    pick: round-robin
admissions:
  held:
    rate_limits:
      - requests_per_minute: 60
        mode: enforce
        tenants:
          "auth:vip": ENTRY
tenants:
  "auth:vip": {}
bindings:
  - match: { model: "*" }
    profile: default
    admission: held
"#;
    const JSON: &str = r#"{
  "apiVersion": "smg.policy/v1",
  "profiles": { "default": { "pick": "round-robin" } },
  "admissions": { "held": { "rate_limits": [
    { "requests_per_minute": 60, "mode": "enforce", "tenants": { "auth:vip": ENTRY } }
  ] } },
  "tenants": { "auth:vip": {} },
  "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "held" }]
}"#;
    const LISTS: [&str; 3] = ["[600]", "[]", "[600, null, null, null, null, null]"];

    /// The entry of `auth:vip` as `document` reads it with `written` in the entry's place, or the
    /// path and the words of the document's refusal.
    fn entry(
        format: Format,
        document: &str,
        written: &str,
    ) -> Result<TenantRateLimit, (String, String)> {
        match format.read(document.replace("ENTRY", written).as_bytes()) {
            Ok(spec) => Ok(spec.admissions["held"].rate_limits[0].tenants["auth:vip"]),
            Err(SpecRejected::Unparsed { path, message, .. }) => Err((path, message)),
            Err(other) => panic!("{other}"),
        }
    }

    /// A map of amounts reads, and each of `lists` in its place is refused at the entry.
    fn refused_each(format: Format, document: &str, lists: &[&str]) {
        let map = entry(format, document, r#"{ "requests_per_minute": 600 }"#);
        assert_eq!(map.map(|entry| entry.requests_per_minute), Ok(Some(600)));
        let no_list = (
            "admissions.held.rate_limits[0].tenants.auth:vip".to_owned(),
            "invalid type: sequence, expected a map".to_owned(),
        );
        for list in lists {
            let read = entry(format, document, list);
            assert_eq!(read, Err(no_list.clone()), "{list:?}");
        }
    }

    #[test]
    fn a_yaml_document_is_refused() {
        let block = "\n            - 600";
        refused_each(Format::Yaml, YAML, &[LISTS[0], LISTS[1], LISTS[2], block]);
    }

    #[test]
    fn a_json_document_is_refused() {
        refused_each(Format::Json, JSON, &LISTS);
    }

    fn refused_unknown(key: &str, yaml_entry: &str, json_entry: &str) {
        for (format, document, written) in [
            (Format::Yaml, YAML, yaml_entry),
            (Format::Json, JSON, json_entry),
        ] {
            let (path, message) = entry(format, document, written).expect_err(written);
            let at = format!("admissions.held.rate_limits[0].tenants.auth:vip.{key}");
            assert_eq!(path, at, "{written}: {message}");
            let want = format!("unknown field `{key}`, expected one of ");
            assert!(message.starts_with(&want), "{written}: {message}");
        }
    }

    #[test]
    fn an_unknown_key_is_refused_by_name() {
        refused_unknown("mode", "{ mode: enforce }", r#"{ "mode": "enforce" }"#);
    }

    #[test]
    fn an_unknown_numeric_key_keeps_its_path() {
        refused_unknown("burst_s", "{ burst_s: 10 }", r#"{ "burst_s": 10 }"#);
    }
}

/// An entry may only state amounts that its limit itself states: stating an amount the limit
/// leaves out is refused at that field with a message naming the entry, the amount and the cure.
#[test]
fn an_entry_cannot_state_an_amount_that_its_limit_leaves_out() {
    const AMOUNTS: [&str; 6] = [
        "requests_per_minute",
        "tokens_per_minute",
        "uncached_tokens_per_minute",
        "cached_tokens_per_minute",
        "output_tokens_per_minute",
        "input_tokens_per_minute",
    ];
    for amount in AMOUNTS {
        let other = if amount == "requests_per_minute" {
            "tokens_per_minute"
        } else {
            "requests_per_minute"
        };
        let limit = json!({
            other: 60,
            "mode": "enforce",
            "tenants": { "team-a": { amount: 1000 } }
        });
        let at = format!("{OF_LIMIT}.team-a.{amount}");
        let doc = naming(limit.clone(), &["team-a"]);
        let refused = match doc.validate_in(&stating(), &[]) {
            Ok(_) => panic!("accepted unstated amount {amount}"),
            Err(err) => err,
        };
        let text = refused.to_string();
        assert_eq!(refused_field(&doc), bad(&at, "1000"), "{amount}");
        assert!(text.contains("team-a"), "{text}");
        assert!(text.contains(amount), "{text}");
        assert!(
            text.contains("state that amount on the limit itself"),
            "{text}"
        );
        let mut off = listing(json!({ "rate_limits": [limit] }));
        off.tenants
            .insert("team-a".to_owned(), TenantSpec::default());
        assert_eq!(refusal(&off).field_path(), at, "{amount}");
        let zero = json!({
            other: 60,
            "tenants": { "team-a": { amount: 0 } }
        });
        let zero_text = refusal(&naming(zero, &["team-a"])).to_string();
        assert!(
            zero_text.contains("state that amount on the limit itself"),
            "{zero_text}"
        );
    }
}

/// The validator holds an entry to its form, each refused by its own path: none under a limit
/// with `shared: true`, none under `"*"`, one amount at least, and each amount from 1.
#[test]
fn an_entry_is_held_to_its_form_at_its_path() {
    let team_a = json!({ "team-a": { "requests_per_minute": 300 } });
    for (scope, written) in [("shared", json!(true)), ("by", json!("admission"))] {
        let mut limit = of_sixty(team_a.clone());
        limit[scope] = written;
        let shared = naming(limit, &["team-a"]);
        assert_eq!(refused_field(&shared), bad(OF_LIMIT, "1 entry"), "{scope}");
    }
    let every_other = of_sixty(json!({ "*": { "requests_per_minute": 300 } }));
    for listed in [&[][..], &["*"][..]] {
        let refused = refused_field(&naming(every_other.clone(), listed));
        assert_eq!(refused, bad(OF_LIMIT, "\"*\""));
    }
    let none = naming(of_sixty(json!({ "team-a": {} })), &["team-a"]);
    let at = format!("{OF_LIMIT}.team-a");
    assert_eq!(refused_field(&none), bad(&at, "no amount"));
    for amount in [
        "requests_per_minute",
        "tokens_per_minute",
        "uncached_tokens_per_minute",
        "cached_tokens_per_minute",
        "output_tokens_per_minute",
        "input_tokens_per_minute",
    ] {
        let with = |n: u32| json!({ amount: 60, "tenants": { "team-a": { amount: n } } });
        let zero = naming(with(0), &["team-a"]);
        let at = format!("{OF_LIMIT}.team-a.{amount}");
        assert_eq!(refused_field(&zero), bad(&at, "0"), "{amount}");
        let one = naming(with(1), &["team-a"]);
        assert!(taken_where_built(&one, &stating()), "{amount}");
    }
}

/// A tenant that a rate limit names is listed under the document's `tenants` by its own id, as
/// one that a binding or a canary names is: `"*"` lists nobody.
#[test]
fn a_tenant_that_a_limit_names_is_listed_under_tenants() {
    let limit = of_sixty(json!({ "team-a": { "requests_per_minute": 300 } }));
    for listed in [&[][..], &["*"][..], &["team-b"][..]] {
        let unlisted = naming(limit.clone(), listed).validate_in(&stating(), &[]);
        let told = SpecError::TenantNotListed {
            path: OF_LIMIT.to_owned(),
            name: "team-a".to_owned(),
        };
        assert_eq!(unlisted.expect_err("an id that is not listed"), told);
    }
    // An admission that no binding names is held to the list too.
    let mut off = listing(json!({ "rate_limits": [limit.clone()] }));
    assert_eq!(refusal(&off).field_path(), OF_LIMIT);
    off.tenants
        .insert("team-a".to_owned(), TenantSpec::default());
    assert!(off.validate().is_ok());
    assert!(taken_where_built(&naming(limit, &["team-a"]), &stating()));
}

/// A limit names 65,536 tenants at the most: as many as the document's `tenants` lists, and as
/// one limit counts.
#[test]
fn a_limit_names_65536_tenants_at_the_most() {
    let entries = |count: usize| {
        let entry = |at: usize| (format!("t{at}"), json!({ "requests_per_minute": 300 }));
        Value::Object((0..count).map(entry).collect())
    };
    let over = listing(json!({ "rate_limits": [of_sixty(entries(65_537))] }));
    assert_eq!(refused_field(&over), bad(OF_LIMIT, "65537 entries"));
    let mut most = listing(json!({ "rate_limits": [of_sixty(entries(65_536))] }));
    let listed = (0..65_536).map(|at| (format!("t{at}"), TenantSpec::default()));
    most.tenants.extend(listed);
    assert!(most.validate().is_ok());
}

/// A limit in `enforce` whose amount times a `share` written as a number is under 1 is refused
/// at its `mode`: an entry's amount counts as the limit's own does.
#[test]
fn an_entrys_amount_under_one_request_a_host_is_refused_as_the_limits_is() {
    let limited = |team_a: u32| {
        let limit = json!({
            "requests_per_minute": 100,
            "mode": "enforce",
            "tenants": { "team-a": { "requests_per_minute": team_a } }
        });
        listed_under(json!({ "share": 0.1, "rate_limits": [limit] }), &["team-a"])
    };
    assert!(taken_where_built(&limited(10), &stating()));
    let told = SpecError::NotInBuild {
        path: "admissions.held.rate_limits[0].mode".to_owned(),
        what: ENFORCED_UNDER_ONE,
    };
    refused_where_built(&limited(9), &stating(), &told);
}

/// The standalone controller, a host whose requests are made of frames, refuses a limit that
/// names tenants in an admission that is on: it copies spending by the limit's own amounts.
#[cfg(feature = "controller")]
#[test]
fn a_host_of_frames_refuses_a_limit_that_names_tenants() {
    let limit = of_sixty(json!({ "team-a": { "requests_per_minute": 300 } }));
    let frames = stating().stating_places_by_frames();
    let refused = naming(limit.clone(), &["team-a"]).validate_in(&frames, &[]);
    let refused = refused.expect_err("a limit that names tenants");
    assert!(matches!(refused, SpecError::NotInBuild { .. }), "{refused}");
    assert_eq!(refused.field_path(), OF_LIMIT);
    let mut off = listing(json!({ "rate_limits": [limit] }));
    off.tenants
        .insert("team-a".to_owned(), TenantSpec::default());
    assert!(off.validate_in(&frames, &[]).is_ok());
}

#[cfg(feature = "in-process")]
mod judged {
    use super::*;
    use crate::engine::{
        decision::LimitAmount,
        framework::limits::{
            judge, judge_estimated, judge_marking, look_ahead, true_up, Charged, EndCounts, Held,
            Limit, NoRoom,
        },
        view::fingerprint,
        Engine,
    };

    const SECOND: u64 = 1_000_000;
    const MINUTE: u64 = 60 * SECOND;

    fn engine(limit: Value, listed: &[&str]) -> Engine {
        let built = naming(limit, listed).validate_in(&stating(), &[]);
        built.expect("a valid limit")
    }

    fn limits(engine: &Engine) -> &[Limit] {
        let admitted = engine.admitted().expect("an active admission");
        admitted.limits_of(0)
    }

    /// What the engine's limits answer one request of `tokens` tokens of the tenant `id` at `now`.
    fn asked(engine: &Engine, id: &str, tokens: u32, now: u64) -> Option<NoRoom> {
        let limits = limits(engine);
        let enforces = limits.iter().any(Limit::enforces);
        judge(
            limits,
            enforces,
            fingerprint(id.as_bytes()),
            tokens,
            now,
            |_| (),
        )
    }

    /// How many of `asks` requests with no token the engine's limits pass for the tenant `id`.
    fn passed(engine: &Engine, id: &str, asks: usize, now: u64) -> usize {
        let passes = |_: &usize| asked(engine, id, 0, now).is_none();
        (0..asks).filter(passes).count()
    }

    /// The amount with no room that such a request's refusal names: `None` where it passes.
    fn lacked(engine: &Engine, id: &str, tokens: u32, now: u64) -> Option<LimitAmount> {
        let refused = asked(engine, id, tokens, now)?;
        Some(refused.amount.expect("a refusal names its amount"))
    }

    /// The target's example: each tenant may send 2 requests a minute, and `team-a` 5.
    #[test]
    fn a_named_tenant_spends_its_own_amount_and_another_tenant_the_limits() {
        let limit = json!({
            "requests_per_minute": 2,
            "mode": "enforce",
            "tenants": { "team-a": { "requests_per_minute": 5 } }
        });
        let engine = engine(limit, &["team-a"]);
        assert_eq!(passed(&engine, "team-a", 9, MINUTE), 5, "its own five");
        assert_eq!(passed(&engine, "team-b", 9, MINUTE), 2, "the limit's two");
        assert_eq!(passed(&engine, "team-c", 9, MINUTE), 2, "the limit's two");
        let counts = limits(&engine)[0].read();
        assert_eq!(
            counts.results[..2],
            [9, 18],
            "nine passed, eighteen refused"
        );
        assert_eq!(counts.counters, 3, "one counter a tenant, named or not");
    }

    /// A tenant's bucket and its refill follow its own amount: under `burst_s: 10` a bucket of
    /// 600 a minute holds 100 and fills by 10 a second, and one of 60 holds 10 and fills by 1.
    #[test]
    fn a_named_tenants_bucket_and_refill_follow_its_own_amount() {
        let limit = json!({
            "requests_per_minute": 60,
            "burst_s": 10,
            "mode": "enforce",
            "tenants": { "team-a": { "requests_per_minute": 600 } }
        });
        let engine = engine(limit, &["team-a"]);
        let both = |now: u64| {
            let named = passed(&engine, "team-a", 1_000, now);
            (named, passed(&engine, "team-b", 1_000, now))
        };
        assert_eq!(both(MINUTE), (100, 10), "each full bucket");
        assert_eq!(
            both(MINUTE + SECOND / 2),
            (5, 0),
            "half a second of each rate"
        );
        assert_eq!(both(MINUTE + SECOND), (5, 1));
        assert_eq!(both(MINUTE + 4 * SECOND), (30, 3));
        assert_eq!(
            both(2 * MINUTE),
            (100, 10),
            "a bucket fills to its own size"
        );
        for id in ["team-a", "team-b"] {
            let lacks = lacked(&engine, id, 0, 2 * MINUTE);
            assert_eq!(lacks, Some(LimitAmount::Requests), "{id}");
        }
    }

    /// It goes amount by amount: the entry's amount where it states one, and the limit's own
    /// where it states none.
    #[test]
    fn a_named_tenant_keeps_the_limits_amount_where_its_entry_states_none() {
        let limit = json!({
            "requests_per_minute": 2,
            "tokens_per_minute": 1000,
            "mode": "enforce",
            "tenants": { "team-a": { "requests_per_minute": 300 } }
        });
        let engine = engine(limit, &["team-a"]);
        let amount = |id: &str, tokens: u32| lacked(&engine, id, tokens, MINUTE);
        for id in ["team-a", "team-b"] {
            assert_eq!(amount(id, 1_001), Some(LimitAmount::Tokens), "{id}");
            assert_eq!(amount(id, 600), None, "{id}");
            assert_eq!(amount(id, 400), None, "{id}");
        }
        // The tokens are spent for both, and a request of no token asks none of them.
        assert_eq!(amount("team-a", 1), Some(LimitAmount::Tokens));
        assert_eq!(amount("team-b", 1), Some(LimitAmount::Requests));
        assert_eq!(
            passed(&engine, "team-a", 400, MINUTE),
            298,
            "of its own 300"
        );
        assert_eq!(
            passed(&engine, "team-b", 400, MINUTE),
            0,
            "of the limit's 2"
        );
    }

    /// A limit that states requests alone counts no tokens even when it names tenants, and an
    /// entry overriding a token amount that its limit states bounds that tenant alone.
    #[test]
    fn a_named_tenants_token_amount_overrides_the_limits_and_requests_alone_counts_no_tokens() {
        let requests = engine(
            json!({
                "requests_per_minute": 600,
                "mode": "enforce",
                "tenants": { "team-a": { "requests_per_minute": 100 } }
            }),
            &["team-a"],
        );
        let limit = &limits(&requests)[0];
        assert!(!limit.counts_tokens() && !limit.counts_by_kind() && !limit.takes_estimate());
        assert_eq!(
            limit.read().states,
            [true, false, false, false, false, false]
        );

        let tokens = engine(
            json!({
                "requests_per_minute": 600,
                "tokens_per_minute": 500,
                "mode": "enforce",
                "tenants": { "team-a": { "tokens_per_minute": 100 } }
            }),
            &["team-a"],
        );
        let amount = |id: &str, asked: u32| lacked(&tokens, id, asked, MINUTE);
        assert_eq!(amount("team-a", 101), Some(LimitAmount::Tokens));
        assert_eq!(amount("team-a", 100), None);
        assert_eq!(amount("team-a", 1), Some(LimitAmount::Tokens));
        assert_eq!(amount("team-b", 500), None, "the limit's 500");
        assert_eq!(amount("team-b", 1), Some(LimitAmount::Tokens));
        let limit = &limits(&tokens)[0];
        assert!(limit.counts_tokens() && !limit.counts_by_kind());
        assert_eq!(
            limit.read().states,
            [true, true, false, false, false, false]
        );
    }

    /// A limit that only counts judges a named tenant by its own amount too: what it would
    /// refuse is counted against the entry's amount.
    #[test]
    fn a_limit_that_only_counts_judges_a_named_tenant_by_its_own_amount() {
        let limit = json!({
            "requests_per_minute": 2,
            "tenants": { "team-a": { "requests_per_minute": 5 } }
        });
        let engine = engine(limit, &["team-a"]);
        assert_eq!(passed(&engine, "team-a", 7, MINUTE), 7, "it refuses none");
        assert_eq!(passed(&engine, "team-b", 4, MINUTE), 4);
        let counts = limits(&engine)[0].read();
        assert_eq!(counts.results[..3], [7, 0, 4], "five and two passed");
        assert_eq!(
            counts.would_refuse[0], 4,
            "two past its five, and two past the two"
        );
    }

    /// A limit that only counts looks at a request that another limit refused by its tenant's
    /// budget: it counts the request as one it would refuse where the tenant's own amount has
    /// no room, and not where the limit's amount alone has none.
    #[test]
    fn a_limit_that_only_counts_looks_at_a_refused_request_by_its_tenants_budget() {
        let enforced = json!({ "shared": true, "requests_per_minute": 5, "mode": "enforce" });
        let counted = json!({
            "requests_per_minute": 2,
            "tenants": {
                "team-a": { "requests_per_minute": 3 },
                "team-b": { "requests_per_minute": 1 }
            }
        });
        let admission = json!({ "rate_limits": [enforced, counted] });
        let document = listed_under(admission, &["team-a", "team-b"]);
        let engine = document.validate_in(&stating(), &[]);
        let engine = engine.expect("valid limits");
        // The five of the first limit: two of `team-a`, one of `team-b` and two of `team-c`.
        assert_eq!(passed(&engine, "team-a", 2, MINUTE), 2);
        assert_eq!(passed(&engine, "team-b", 1, MINUTE), 1);
        assert_eq!(passed(&engine, "team-c", 2, MINUTE), 2);
        let would_refuse = |id: &str| {
            let refused = lacked(&engine, id, 0, MINUTE);
            assert_eq!(refused, Some(LimitAmount::Requests), "{id}");
            limits(&engine)[1].read().would_refuse[0]
        };
        assert_eq!(would_refuse("team-a"), 0, "two of its own three");
        assert_eq!(would_refuse("team-b"), 1, "one of its own one");
        assert_eq!(would_refuse("team-c"), 2, "two of the limit's two");
    }

    /// A good end trues a named tenant's counter up by the tenant's own budget, not the limit's
    /// larger refill: what the tenant spent stays spent from charge to end, and can leave debt.
    #[test]
    fn a_named_tenants_end_trues_its_own_budget_up() {
        let limit = json!({
            "requests_per_minute": 600,
            "tokens_per_minute": 6000,
            "mode": "enforce",
            "tenants": { "team-a": { "tokens_per_minute": 120 } }
        });
        let engine = engine(limit, &["team-a"]);
        let limits = limits(&engine);
        let tenant = fingerprint(b"team-a");
        let charge = |tokens: u32, now: u64| judge_marking(limits, tenant, tokens, now, |_| ());
        let word = charge(60, MINUTE).expect("sixty of its 120");
        // A second later the answer states 70 tokens: 60 less the second's 2, and 70, are 128.
        let end = EndCounts {
            tokens_in: 60,
            tokens_out: 70,
            tokens_cached: 0,
        };
        let ended = MINUTE + SECOND;
        let charged = Charged::first(limits, 0, word, tenant, 60);
        true_up(limits, false, charged, end, || ended);
        let out_of_tokens = NoRoom {
            retry_after_secs: 5,
            amount: Some(LimitAmount::Tokens),
        };
        assert_eq!(charge(1, ended), Err(out_of_tokens), "eight over its 120");
        assert!(charge(1, ended + 4 * SECOND).is_err(), "120 stand spent");
        assert_eq!(charge(1, ended + 5 * SECOND), Ok(1), "118 stand spent");
    }

    /// The look ahead of the estimate reads a named tenant's own budget: it refuses a request
    /// that the tenant's own amount keeps out, and not one that the limit's amount alone would.
    /// So it does beside a second limit, where it first asks whether a limit can refuse.
    #[test]
    fn a_named_tenant_is_refused_ahead_of_the_estimate_by_its_own_budget() {
        let named = json!({
            "requests_per_minute": 3,
            "cached_tokens_per_minute": 1000,
            "mode": "enforce",
            "tenants": {
                "team-a": { "requests_per_minute": 5 },
                "team-b": { "requests_per_minute": 1 }
            }
        });
        let beside = json!({ "shared": true, "requests_per_minute": 1000 });
        for rate_limits in [json!([named.clone()]), json!([named, beside])] {
            let admission = json!({ "rate_limits": rate_limits });
            let document = listed_under(admission, &["team-a", "team-b"]);
            let engine = document.validate_in(&stating(), &[]);
            let engine = engine.expect("valid limits");
            let limits = limits(&engine);
            // What the look ahead answers the tenant `id` once it has spent `spent` requests.
            let ahead = |id: &str, spent: usize| {
                let tenant = fingerprint(id.as_bytes());
                for _ in 0..spent {
                    let charged = judge_estimated(limits, tenant, Held::of(10, 4), MINUTE, |_| ());
                    assert!(charged.is_ok(), "{id}");
                }
                look_ahead(limits, tenant, 10, MINUTE)
            };
            let out_of_requests = |secs: u16| {
                Some(NoRoom {
                    retry_after_secs: secs,
                    amount: Some(LimitAmount::Requests),
                })
            };
            let of = limits.len();
            assert_eq!(ahead("team-a", 3), None, "three of its five, of {of}");
            assert_eq!(ahead("team-b", 1), out_of_requests(60), "its one, of {of}");
            assert_eq!(
                ahead("team-c", 3),
                out_of_requests(20),
                "the three, of {of}"
            );
        }
    }

    /// The sweep drops a counter once its tenant's own amounts have filled it again: a named
    /// tenant's by its entry, and another tenant's by the limit's.
    #[test]
    fn a_named_tenants_counter_is_swept_by_its_own_refill() {
        let limit = json!({
            "requests_per_minute": 60,
            "mode": "enforce",
            "tenants": { "team-a": { "requests_per_minute": 600 } }
        });
        let engine = engine(limit, &["team-a"]);
        assert_eq!(passed(&engine, "team-a", 10, MINUTE), 10);
        assert_eq!(passed(&engine, "team-b", 10, MINUTE), 10);
        let counters = |now: u64| {
            limits(&engine)[0].sweep(now);
            limits(&engine)[0].read().counters
        };
        assert_eq!(counters(MINUTE + SECOND / 2), 2, "neither is full again");
        assert_eq!(
            counters(MINUTE + 2 * SECOND),
            1,
            "ten of 600 a minute fill in a second"
        );
        assert_eq!(
            counters(MINUTE + 9 * SECOND),
            1,
            "ten of 60 a minute take ten"
        );
        assert_eq!(counters(MINUTE + 11 * SECOND), 0);
    }

    /// A named tenant's budgets of the input's two parts are charged by the estimate of its
    /// request, holding it to its own amounts while another tenant keeps the limit's.
    #[test]
    fn a_named_tenants_budget_of_a_part_of_the_input_is_charged_by_the_estimate() {
        let limit = json!({
            "requests_per_minute": 600,
            "uncached_tokens_per_minute": 600,
            "cached_tokens_per_minute": 500,
            "mode": "enforce",
            "tenants": { "team-a": {
                "uncached_tokens_per_minute": 6, "cached_tokens_per_minute": 5
            } }
        });
        let engine = engine(limit, &["team-a"]);
        assert!(engine
            .admitted()
            .expect("an active admission")
            .takes_estimates());
        let charge = |id: &str, tokens: u32, cached: u32| {
            let tenant = fingerprint(id.as_bytes());
            judge_estimated(
                limits(&engine),
                tenant,
                Held::of(tokens, cached),
                MINUTE,
                |_| (),
            )
        };
        assert_eq!(charge("team-a", 10, 4), Ok(1));
        assert!(charge("team-a", 1, 0).is_err(), "no uncached token remains");
        assert_eq!(charge("team-a", 1, 1), Ok(1), "one cached token remains");
        assert!(charge("team-a", 1, 1).is_err(), "no cached token remains");
        assert_eq!(charge("team-b", 500, 200), Ok(1), "within the limit's own");
    }

    /// A pushed spec that changes a named tenant's amounts takes force at once, and the tenant
    /// keeps what it spent: a counter holds what was spent, never what is left.
    #[test]
    fn a_pushed_amount_of_a_named_tenant_applies_at_once_and_keeps_its_spending() {
        let of = |entries: Value| {
            let limit = json!({ "requests_per_minute": 2, "mode": "enforce", "tenants": entries });
            engine(limit, &["team-a"])
        };
        let five = of(json!({ "team-a": { "requests_per_minute": 5 } }));
        assert_eq!(passed(&five, "team-a", 4, MINUTE), 4);
        assert_eq!(passed(&five, "team-b", 1, MINUTE), 1);

        let six = of(json!({ "team-a": { "requests_per_minute": 6 } }));
        six.succeed(&five);
        assert_eq!(
            passed(&six, "team-a", 9, MINUTE),
            2,
            "four of the six were spent"
        );
        assert_eq!(
            passed(&six, "team-b", 9, MINUTE),
            1,
            "one of the two was spent"
        );

        // The entry leaves: the tenant is held to the limit's two, with six spent.
        let none = of(json!({}));
        none.succeed(&six);
        assert_eq!(passed(&none, "team-a", 9, MINUTE), 0);
        assert_eq!(
            passed(&none, "team-a", 9, 3 * MINUTE),
            0,
            "four are paid of the six"
        );
        assert_eq!(passed(&none, "team-a", 9, 3 * MINUTE + 30 * SECOND), 1);

        // The entry comes back: the room of its own amount opens at once.
        let back = of(json!({ "team-a": { "requests_per_minute": 6 } }));
        back.succeed(&none);
        assert_eq!(passed(&back, "team-a", 9, 3 * MINUTE + 30 * SECOND), 4);
    }

    /// Under `share: auto` a named tenant's amounts follow the count of hosts as the limit's do:
    /// nothing passes until a first count, and then each host hands out its part.
    #[test]
    fn a_named_tenants_amounts_follow_the_count_of_hosts() {
        let limit = json!({
            "requests_per_minute": 60,
            "burst_s": 30,
            "mode": "enforce",
            "tenants": { "team-a": { "requests_per_minute": 600 } }
        });
        let host = stating().stating_hosts();
        let engine = naming(limit, &["team-a"]).validate_in(&host, &[]);
        let engine = engine.expect("a valid limit");
        let both = |now: u64| {
            let named = passed(&engine, "team-a", 1_000, now);
            (named, passed(&engine, "team-b", 1_000, now))
        };
        assert_eq!(both(MINUTE), (0, 0), "no count of hosts yet");
        limits(&engine)[0].turn(2, MINUTE);
        assert_eq!(
            both(MINUTE),
            (150, 15),
            "half of each bucket of thirty seconds"
        );
        assert_eq!(both(MINUTE + SECOND), (5, 0), "half of each rate");
        limits(&engine)[0].turn(1, MINUTE + 2 * SECOND);
        assert_eq!(
            both(MINUTE + 2 * SECOND),
            (155, 16),
            "the whole bucket, less what stands spent"
        );
    }
}
