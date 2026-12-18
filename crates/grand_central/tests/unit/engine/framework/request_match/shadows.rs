//! When request facts select the binding, the live decision must retain its position for the
//! shadow. A model alone cannot identify it. A canary decision skips the binding's shadow.

use super::*;

/// With request matching, callers supply no separate holder rows for a single-profile shadow.
#[test]
fn a_shadow_beside_a_request_match_is_taken_where_it_reads_no_holder() {
    let sized = r#"{"match":{"model":"m","prompt_tokens":{"min":8}},"profile":"first"}"#;
    let shadowed = r#"{"profile":"second","shadow":"third"}"#;
    let asking = concat!(
        r#"{"match":{"model":"m","prompt_tokens":{"min":8}},"profile":"first","#,
        r#""shadow":"third"},{"profile":"second"}"#
    );
    // The host supplies tenants for canary selection.
    let built = |bindings: &str| {
        let mut document = document(bindings);
        let fourth = r#"{"filter":["healthy"],"pick":"random"}"#;
        let fourth = serde_json::from_str(fourth).expect("a profile");
        document.profiles.insert("fourth".to_owned(), fourth);
        document.validate_in(&stating(), &[])
    };
    for bindings in [format!("{sized},{shadowed}"), asking.to_owned()] {
        assert!(built(&bindings).is_ok(), "{bindings}");
    }
    assert!(built(shadowed).is_ok());
    #[cfg(feature = "in-process")]
    {
        let sized_request = |tokens| RequestFacts {
            model: "m",
            prompt_tokens: tokens,
            ..RequestFacts::default()
        };
        // Profile numbers follow name order (`first`, `fourth`, `second`, `third`).
        let said = |engine: &Engine, facts: &RequestFacts<'_>| {
            let (rows, cx, of_pool) = (pool(), Constraints::default(), PoolFacts::default());
            let mut scratch = Scratch::new();
            let under = |decision: &Decision| decision.pick().map(|pick| pick.trace.profile);
            let live = engine.decide_keeping_by_request(facts, &of_pool, &rows, &cx, &mut scratch);
            let found = engine.shadow_found(&scratch).map(|(at, _)| at);
            let shadow = engine.shadow_kept(facts, &of_pool, &rows, &cx, &mut scratch);
            (under(&live), found, shadow.as_ref().and_then(under))
        };
        let shadowed_at = |at: u32| (Some(2_u16), Some(at), Some(3_u16));
        let unshadowed = (Some(0_u16), None, None);
        let engine = built(&format!("{sized},{shadowed}")).expect("the document validates");
        let at = engine.binding_position("m", Phase::Single);
        assert_eq!(at, None);
        let word = engine.list_word_at(at, "m", Phase::Single);
        assert_eq!(word, Some(Engine::SHADOW_BY_REQUEST));
        assert_eq!(said(&engine, &sized_request(7)), shadowed_at(1));
        assert_eq!(said(&engine, &sized_request(8)), unshadowed);
        let engine = built(asking).expect("the document validates");
        let word = engine.list_word_at(None, "m", Phase::Single);
        assert_eq!(word, Some(Engine::SHADOW_BY_REQUEST));
        assert_eq!(
            said(&engine, &sized_request(8)),
            (Some(0), Some(0), Some(3))
        );
        assert_eq!(said(&engine, &sized_request(7)), (Some(2), None, None));
        let with_canary = concat!(
            r#"{"match":{"model":"m","prompt_tokens":{"min":8}},"profile":"first"},"#,
            r#"{"profile":"second","shadow":"third","#,
            r#""canary":{"profile":"fourth","tenants":["acme"]}}"#
        );
        let engine = built(with_canary).expect("the document validates");
        let word = engine.list_word_at(None, "m", Phase::Single);
        assert_eq!(word, Some(Engine::SHADOW_BY_REQUEST));
        let of_tenant = |tenant| RequestFacts {
            tenant: Identity::plain(tenant),
            ..sized_request(7)
        };
        assert_eq!(said(&engine, &of_tenant("acme")), (Some(1), None, None));
        assert_eq!(said(&engine, &of_tenant("other")), shadowed_at(1));
        assert_eq!(said(&engine, &sized_request(7)), shadowed_at(1));
        assert_eq!(said(&engine, &sized_request(8)), unshadowed);
        let (rows, cx, of_pool) = (pool(), Constraints::default(), PoolFacts::default());
        let mut scratch = Scratch::new();
        let short = sized_request(7);
        assert!(engine
            .shadow_kept(&short, &of_pool, &rows, &cx, &mut scratch)
            .is_none());
        assert!(engine
            .shadow(&short, &of_pool, &rows, &cx, &mut scratch)
            .is_none());
    }
    let holding = |bindings: &str| {
        let mut document = document(bindings);
        document.profiles.insert("aware".to_owned(), aware());
        document.validate().map(|_| ())
    };
    let by_holders = r#"{"profile":"second","shadow":"aware"}"#;
    assert_eq!(
        holding(&format!("{sized},{by_holders}")).err(),
        Some(SpecError::NotInBuild {
            path: "bindings[1].shadow".to_owned(),
            what: concat!(
                "a shadow that reads who holds a prompt in a document that matches by a fact ",
                "of the request"
            ),
        })
    );
    assert_eq!(holding(by_holders), Ok(()));
}

/// All rows fail the live overload filter before key lookup. The shadow must see the current pin.
#[cfg(feature = "in-process")]
#[test]
fn a_keeping_decision_by_a_request_that_read_no_key_leaves_no_earlier_reading() {
    use crate::tracking::lease::{Lease, Side};

    let text = r#"{"apiVersion":"smg.policy/v1","view":{"headers":["x-talk"]},
        "profiles":{
          "guarded":{"filter":["healthy","not-overloaded"],
                     "score":["least-requests"],"pick":"best"},
          "open":{"filter":["healthy"],"score":["least-requests"],"pick":"best"},
          "rest":{"filter":["healthy"],"pick":"random"}},
        "sessions":{"sticky":{"sticky_header":"x-talk"}},
        "bindings":[
          {"match":{"model":"m","prompt_tokens":{"min":8}},"profile":"guarded",
           "shadow":"open","sessions":"sticky"},
          {"match":{"model":"m"},"profile":"rest"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let by_binding = StageRegistry::builtin().keying_by_binding();
    let engine = document.validate_in(&by_binding, &[]);
    let engine = engine.expect("the document validates");
    let facts = RequestFacts {
        model: "m",
        prompt_tokens: 8,
        session_key: Identity::hashed(61),
        now_micros: 71,
        ..RequestFacts::default()
    };
    let mut rows = pool();
    for (row, in_flight) in rows.iter_mut().zip([1, 3, 5]) {
        row.in_flight = in_flight;
    }
    let (of_pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    let live = engine.decide_keeping_by_request(&facts, &of_pool, &rows, &cx, &mut scratch);
    let pick = live.pick().expect("a pick");
    let target = pick.targets.as_slice()[0];
    assert_eq!(target.id, rows[0].id);
    let lease = Lease {
        session: facts.session(),
        session_verdict: pick.session_verdict,
        issued_micros: facts.now_micros,
        ..Lease::default()
    };
    engine.on_dispatched(&lease, &target, Side::Single, 0);
    rows[0].in_flight = 9;
    for row in &mut rows {
        row.health.overloaded = true;
    }
    let _ = engine.decide_keeping_by_request(&facts, &of_pool, &rows, &cx, &mut scratch);
    assert!(!scratch.sessions_found.is_of(facts.session().get(), &facts));
    let shadow = engine
        .shadow_kept(&facts, &of_pool, &rows, &cx, &mut scratch)
        .expect("a shadow decision");
    let first = shadow.pick().and_then(|pick| pick.targets.first());
    assert_eq!(first.map(|target| target.id), Some(rows[0].id));
}

/// Opens a scope over the rows as a plugin would.
#[derive(Debug)]
struct Shown;

impl Lifecycle for Shown {}

impl DecisionScope for Shown {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}

    fn close(&self) {}
}

impl Filter for Shown {
    fn name(&self) -> &'static str {
        "shown"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self)
    }
}

/// A shadow shares live rows. Showing them to a plugin rules out a veto alongside those rows.
#[test]
fn a_shadow_that_shows_its_rows_gives_a_matched_model_its_word() {
    const SHADOW: &str = r#","shadow":"seen""#;
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("shown", || Box::new(Shown))
        .expect("a free name");
    let written = |long: &str, rest: &str| {
        let sized = r#"{"match":{"model":"m","prompt_tokens":{"min":8}},"profile":"first""#;
        let bindings = format!(r#"{sized}{long}}},{{"profile":"second"{rest}}}"#);
        let mut document = document(&bindings);
        let seen = r#"{"filter":["healthy","shown"],"pick":"random"}"#;
        let seen = serde_json::from_str(seen).expect("a profile");
        document.profiles.insert("seen".to_owned(), seen);
        let engine = document.validate_in(&catalog, &[]);
        let engine = engine.expect("the document validates");
        engine.reads_for("m", Phase::Single).1
    };
    assert!(!written("", ""));
    assert!(written(SHADOW, ""));
    assert!(written("", SHADOW));
}
