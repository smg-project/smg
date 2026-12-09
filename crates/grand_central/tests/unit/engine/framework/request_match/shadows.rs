//! Cases of a shadow beside a request match: the shadow of a binding of
//! one profile, what it reads behind a keeping decision that read no key,
//! and a shadow that shows its rows.

use super::*;

/// The shadow of a binding of one profile is taken beside a match on the
/// request, over the stock catalog, on a binding that asks nothing and on
/// the one that asks: the engine asks it of a request behind the decision
/// that finds the request's binding. A list keeps the third word of such
/// a model, with a canary on another of its bindings or with none, and
/// the request's own binding says its shadow's word. A shadow whose
/// profile reads who holds a prompt is refused by the shadow's path: no
/// caller names such a shadow rows of its own there. A document that
/// states no request field takes it as before.
#[test]
fn a_shadow_beside_a_request_match_is_taken_where_it_reads_no_holder() {
    let sized = r#"{"match":{"model":"m","prompt_tokens":{"min":8}},"profile":"first"}"#;
    let shadowed = r#"{"profile":"second","shadow":"third"}"#;
    let asking = concat!(
        r#"{"match":{"model":"m","prompt_tokens":{"min":8}},"profile":"first","#,
        r#""shadow":"third"},{"profile":"second"}"#
    );
    // A fourth profile, for a canary. The catalog is one whose host states
    // a tenant: a canary names its requests by their tenants over it.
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
        // What one request's decisions say: the profile its live decision
        // ran under, the place that decision kept where the binding there
        // names a shadow, and the profile the shadow ran under, read at
        // that place. The profiles stand in their names' order: `first`,
        // `fourth`, `second`, `third`.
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
        // The shadow on the binding that asks nothing: a short prompt's
        // own binding names it, and a long prompt's names none.
        let engine = built(&format!("{sized},{shadowed}")).expect("the document validates");
        let at = engine.binding_position("m", Phase::Single);
        assert_eq!(at, None);
        let word = engine.list_word_at(at, "m", Phase::Single);
        assert_eq!(word, Some(Engine::SHADOW_BY_REQUEST));
        assert_eq!(said(&engine, &sized_request(7)), shadowed_at(1));
        assert_eq!(said(&engine, &sized_request(8)), unshadowed);
        // On the binding that asks.
        let engine = built(asking).expect("the document validates");
        let word = engine.list_word_at(None, "m", Phase::Single);
        assert_eq!(word, Some(Engine::SHADOW_BY_REQUEST));
        assert_eq!(
            said(&engine, &sized_request(8)),
            (Some(0), Some(0), Some(3))
        );
        assert_eq!(said(&engine, &sized_request(7)), (Some(2), None, None));
        // A canary beside the shadow, which takes one tenant's requests:
        // the model keeps the shadow's word, a request the canary decides
        // asks no shadow, and every other request of the binding asks it.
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
        // The shadow asked with no keeping decision by a request ahead of
        // it finds no place, and the entry of a model alone answers none
        // for such a model.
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
    // A shadow that reads who holds a prompt.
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

/// A keeping decision by a request that answers before it reads its key
/// leaves no reading of an earlier one, as the keeping entry of a model
/// alone leaves none. Here a long prompt's binding pins a session and
/// names a shadow. The first decision reads the key, and its commit pins
/// a worker. The same request is decided again over a pool every worker
/// of which is overloaded: the live filters keep nobody, and the decision
/// answers before it reads its key. Its shadow, whose filters keep the
/// pool, reads the pins as they stand: the pinned worker, where its own
/// stages would place another.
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

/// A filter of a host's own build that opens a scope over the rows, as a
/// plugin's stage does. It keeps every row.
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

/// A shadow profile that shows its rows to a plugin gives a matched model
/// the word that its rows are written, as it gives the model of one
/// binding. A shadow reads the rows its live decision read, and the engine
/// declines a profile that shows its rows over a veto stated beside them.
/// The word is the model's, over the bindings a request of it can take:
/// the binding that asks names the shadow, or the one behind it does.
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
