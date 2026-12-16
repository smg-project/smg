//! The Explain call: what the leader answers for a decision's key, and
//! what it refuses.

use super::*;

const EXPLAIN_GATEWAY: &str = "gateway-a";

fn explain_request(id: u8) -> Request<proto::ExplainRequest> {
    from(
        "operator-a",
        proto::ExplainRequest {
            key: Some(proto::explain_request::Key::RequestId(vec![id])),
            gateway_id: EXPLAIN_GATEWAY.to_owned(),
        },
    )
}

fn explain_spec(service: &Service, profile: &str, sample: u32) {
    let document = format!(
        "apiVersion: smg.policy/v1\nprofiles:\n  a-other: {{pick: random}}\n  {profile}: {{filter: [healthy], score: [least-load], pick: best}}\nbindings:\n  - match: {{model: other}}\n    profile: a-other\n  - profile: {profile}\nexplain: {{sample: {sample}}}"
    );
    service
        .shared
        .generations
        .apply(document.into_bytes(), Format::Yaml)
        .expect("a valid document");
}

pub(super) async fn decide_for_explain(
    service: &Service,
    request: proto::DecideRequest,
) -> proto::Decision {
    let (answers, mut received) = mpsc::channel(1);
    let job = Job {
        request: Checked::new(request).expect("a frame"),
        gateway: gateway_id(EXPLAIN_GATEWAY),
        received: Instant::now(),
        answers,
    };
    assert!(service.shared.deciders.submit(job).is_none());
    let answered = tokio::time::timeout(Duration::from_secs(5), received.recv())
        .await
        .expect("an answer in time")
        .expect("an answer")
        .frame();
    match answered.answer {
        Some(proto::decide_answer::Answer::Decision(decision)) => decision,
        other => panic!("a decision: {other:?}"),
    }
}

#[tokio::test]
async fn explain_echoes_the_key_and_decision_and_names_only_the_standing_generation() {
    let (_elector, _standing, control) = electing(true);
    let _ = bed::fleet(&control.shared.store, &control.shared.objects);
    explain_spec(&control, "z-first", 1);

    for (model, id) in [(bed::MODEL, 1), ("empty", 2)] {
        let frame = bed::frame_for(model, id, u64::from(id));
        let mut decided = decide_for_explain(&control, frame).await;
        assert_eq!(!decided.leases.is_empty(), model == bed::MODEL);
        decided.leases.clear();
        let record = control
            .explain(explain_request(id))
            .await
            .expect("a hit")
            .into_inner();
        assert_eq!(record.request_id, [id]);
        assert_eq!(record.gateway_id, EXPLAIN_GATEWAY);
        assert_eq!((record.generation, record.binding), (1, 1));
        assert_eq!(record.decision, Some(decided));
        assert!(record.at_unix_micros > 0);
        // A model no worker serves is shed before a profile is chosen:
        // its record names none.
        let served = model == bed::MODEL;
        let (profile, picker): (&str, &str) = if served {
            ("z-first", "best")
        } else {
            ("", "")
        };
        let (filters, scorers): (&[&str], &[&str]) = if served {
            (&["healthy"], &["least-load"])
        } else {
            (&[], &[])
        };
        assert_eq!(record.profile_name, profile);
        assert_eq!(record.picker_name, picker);
        assert_eq!(record.filter_names, filters);
        assert_eq!(record.scorer_names, scorers);
        if served {
            assert_eq!(record.plan_name, "single");
        }
        assert_eq!((record.decision_id, record.view_digest), (0, 0));
        assert!(record.candidates.is_empty() && record.projections.is_empty());
        assert!(record.request.is_none() && record.outcome.is_none());
    }

    let mut wrong_gateway = explain_request(1);
    "gateway-b".clone_into(&mut wrong_gateway.get_mut().gateway_id);
    let miss = control
        .explain(wrong_gateway)
        .await
        .expect_err("a different gateway");
    assert_eq!(miss.code(), Code::NotFound);

    explain_spec(&control, "z-second", 0);
    let _ = decide_for_explain(&control, bed::frame(3, 3)).await;
    let miss = control
        .explain(explain_request(3))
        .await
        .expect_err("sampling off");
    assert_eq!(miss.code(), Code::NotFound);
    let old = control
        .explain(explain_request(1))
        .await
        .expect("an older hit")
        .into_inner();
    assert_eq!((old.generation, old.binding), (1, 1));
    assert_eq!(
        old.decision
            .expect("the decision")
            .trace
            .expect("the trace")
            .profile,
        1
    );
    assert!(old.profile_name.is_empty() && old.plan_name.is_empty() && old.picker_name.is_empty());
    assert!(old.filter_names.is_empty() && old.scorer_names.is_empty());
}

/// A decision under a spec that matches by the prompt's size is kept
/// under the binding its request resolved to. The answer names that
/// binding, with its plan, its profile and the profile's stages: the
/// model's first binding answers for no request of another size.
#[tokio::test]
async fn explain_names_the_binding_a_request_resolved_to_by_its_prompt_size() {
    let (_elector, _standing, control) = electing(true);
    let _ = bed::fleet(&control.shared.store, &control.shared.objects);
    let document = "apiVersion: smg.policy/v1\nprofiles:\n  long: {filter: [healthy], score: [least-load], pick: best}\n  short: {filter: [healthy], pick: random}\nbindings:\n  - match: {prompt_tokens: {min: 64}}\n    profile: long\n  - profile: short\nexplain: {sample: 1}";
    let generations = &control.shared.generations;
    generations
        .apply(document.as_bytes().to_vec(), Format::Yaml)
        .expect("a valid document");

    for (id, tokens, binding, profile, picker, scorers) in [
        (1, 64, 0, "long", "best", &["least-load"][..]),
        (2, 63, 1, "short", "random", &[][..]),
    ] {
        let mut frame = bed::frame(id, u64::from(id));
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = tokens;
        let decided = decide_for_explain(&control, frame).await;
        assert!(!decided.leases.is_empty(), "{tokens}");
        let record = control
            .explain(explain_request(id))
            .await
            .expect("a hit")
            .into_inner();
        assert_eq!((record.generation, record.binding), (1, binding));
        assert_eq!(record.plan_name, "single");
        assert_eq!(record.profile_name, profile);
        assert_eq!(record.picker_name, picker);
        assert_eq!(record.filter_names, ["healthy"]);
        assert_eq!(record.scorer_names, scorers);
    }
}

/// A frame's one header, the first of its view's list, with `value`.
fn first_header(value: &str) -> Vec<proto::Header> {
    vec![proto::Header {
        name: 0,
        value: value.to_owned(),
    }]
}

/// So is a decision under a spec that matches by a header: the answer
/// names the binding each frame's headers resolved to, and the last
/// binding for a frame that carries none.
#[tokio::test]
async fn explain_names_the_binding_a_request_resolved_to_by_its_header() {
    let (_elector, _standing, control) = electing(true);
    let _ = bed::fleet(&control.shared.store, &control.shared.objects);
    let bindings = [
        "  - match: {header: {name: x-tier, values: [gold]}}\n    profile: reserved",
        "  - match: {header: {name: x-tier}}\n    profile: tiered",
        "  - profile: shared",
    ];
    let document = |bindings: &[&str]| {
        let text = format!(
            "apiVersion: smg.policy/v1\nview: {{headers: [x-tier]}}\nprofiles:\n  \
             reserved: {{filter: [healthy], score: [least-load], pick: best}}\n  \
             shared: {{filter: [healthy], pick: random}}\n  \
             tiered: {{filter: [healthy], pick: round-robin}}\nbindings:\n{}\n\
             explain: {{sample: 1}}",
            bindings.join("\n")
        );
        text.into_bytes()
    };
    let generations = &control.shared.generations;
    generations
        .apply(document(&bindings), Format::Yaml)
        .expect("a valid document");

    for (id, value, binding, profile) in [
        (1, Some("gold"), 0, "reserved"),
        (2, Some("bronze"), 1, "tiered"),
        (3, None, 2, "shared"),
    ] {
        let mut frame = bed::frame(id, u64::from(id));
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.headers = value.map(first_header).unwrap_or_default();
        let decided = decide_for_explain(&control, frame).await;
        assert!(!decided.leases.is_empty(), "{id}");
        let record = control
            .explain(explain_request(id))
            .await
            .expect("a hit")
            .into_inner();
        assert_eq!((record.generation, record.binding), (1, binding), "{id}");
        assert_eq!(record.profile_name, profile, "{id}");
    }
}

/// So is a decision under a spec that matches by a tenant or by a priority
/// band, over the catalog a controller validates a document over: the
/// answer names the binding each frame's tenant and band resolved to, the
/// first in the document's order that takes the frame. A tenant is found by
/// its plain key and by its fingerprint. A frame that states no tenant, a
/// fingerprint of zero or an empty name is of no tenant, and a frame that
/// states no band is in band zero: each passes to the next binding that
/// takes it. Every tenant's cap is 200 so the frames keep their stated bands.
/// The stock catalog lacks the tenant matcher and refuses the document there.
/// It also refuses a canary by tenants, which the controller takes.
#[tokio::test]
async fn explain_names_the_binding_a_request_resolved_to_by_its_tenant_and_its_band() {
    use proto::identity::Form;

    let document = "apiVersion: smg.policy/v1\nprofiles:\n  \
                    named: {filter: [healthy], score: [least-load], pick: best}\n  \
                    raised: {filter: [healthy], pick: round-robin}\n  \
                    shared: {filter: [healthy], pick: random}\ntenants:\n  \
                    acme: {}\n  \"*\": {max_priority: 200}\nbindings:\n  \
                    - match: {tenant: acme}\n    profile: named\n  \
                    - match: {priority: {min: 100}}\n    profile: raised\n  \
                    - profile: shared\nexplain: {sample: 1}";

    let (_elector, _standing, stock) = electing(true);
    let refused = stock
        .shared
        .generations
        .apply(document.as_bytes().to_vec(), Format::Yaml)
        .expect_err("the stock table states no tenant");
    assert_eq!(
        refused.to_string(),
        "bindings[0].match.tenant: the tenant matcher is not in this build"
    );

    let catalog = controller::Controller::served_catalog(StageRegistry::builtin());
    let (_elector, _standing, control) = electing_in(true, catalog);
    let _ = bed::fleet(&control.shared.store, &control.shared.objects);
    control
        .shared
        .generations
        .apply(document.as_bytes().to_vec(), Format::Yaml)
        .expect("a controller takes a document that matches by a tenant and by a band");

    let stated = |form: Form| Some(proto::Identity { form: Some(form) });
    let acme = crate::engine::fingerprint(b"acme");
    for (id, tenant, band, binding, profile) in [
        (1, stated(Form::Plain("acme".to_owned())), 0, 0, "named"),
        (2, stated(Form::Hash(acme)), 0, 0, "named"),
        // The first binding that takes a frame decides it.
        (3, stated(Form::Plain("acme".to_owned())), 200, 0, "named"),
        (4, stated(Form::Plain("other".to_owned())), 0, 2, "shared"),
        (5, stated(Form::Plain("other".to_owned())), 100, 1, "raised"),
        // A frame of no tenant: none stated, a fingerprint of zero, an
        // empty name.
        (6, None, 0, 2, "shared"),
        (7, stated(Form::Hash(0)), 0, 2, "shared"),
        (8, stated(Form::Plain(String::new())), 0, 2, "shared"),
        (9, None, 200, 1, "raised"),
        (10, None, -100, 2, "shared"),
    ] {
        let mut frame = bed::frame(id, u64::from(id));
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.tenant = tenant;
        facts.priority = band;
        let decided = decide_for_explain(&control, frame).await;
        assert!(!decided.leases.is_empty(), "{id}");
        let record = control
            .explain(explain_request(id))
            .await
            .expect("a hit")
            .into_inner();
        assert_eq!((record.generation, record.binding), (1, binding), "{id}");
        assert_eq!(record.profile_name, profile, "{id}");
    }

    // A canary by tenants finds the tenant's word said there too: the
    // stock table refuses it at its tenants, and a controller takes it.
    let canary = "apiVersion: smg.policy/v1\nprofiles:\n  named: {pick: random}\n  \
                  next: {pick: random}\ntenants: {acme: {}}\nbindings:\n  - profile: named\n    \
                  canary: {profile: next, tenants: [acme]}";
    let refused = stock
        .shared
        .generations
        .apply(canary.as_bytes().to_vec(), Format::Yaml)
        .expect_err("the stock table says no tenant");
    assert_eq!(
        refused.to_string(),
        "bindings[0].canary.tenants: a canary by tenants is not in this build"
    );
    control
        .shared
        .generations
        .apply(canary.as_bytes().to_vec(), Format::Yaml)
        .expect("a controller takes a canary by tenants");
}

/// A spec that states a tenant's highest band (`tenants`) cuts each
/// frame's band to it ahead of every match, by the controller's own table:
/// the answer names the binding that the cut band resolved to. A tenant is
/// found by its plain key and by its fingerprint, and `"*"` bounds every
/// frame that no id names, one of no tenant too. The controller's page
/// counts each first frame whose band it lowered, from zero, and a retry's
/// frame counts nothing.
#[tokio::test]
async fn a_frame_is_matched_by_its_band_as_cut_to_its_tenants_highest() {
    use proto::identity::Form;

    let document = "apiVersion: smg.policy/v1\nprofiles:\n  \
                    raised: {filter: [healthy], pick: round-robin}\n  \
                    shared: {filter: [healthy], pick: random}\ntenants:\n  \
                    acme: {max_priority: 50}\n  \
                    \"*\": {max_priority: 150}\nbindings:\n  \
                    - match: {priority: {min: 100}}\n    profile: raised\n  \
                    - profile: shared\nexplain: {sample: 1}";

    let catalog = controller::Controller::served_catalog(StageRegistry::builtin());
    let (_elector, _standing, control) = electing_in(true, catalog);
    let _ = bed::fleet(&control.shared.store, &control.shared.objects);
    control
        .shared
        .generations
        .apply(document.as_bytes().to_vec(), Format::Yaml)
        .expect("a controller takes a spec that states a tenant's highest band");

    // The requests the controller counted as cut, off its engine's page.
    let cut = || {
        let mut page = String::new();
        let store = &control.shared.store;
        store.deciding(|world| world.applied().render_series(&mut page));
        let family = "smg_policy_tenant_priority_cut_total ";
        let row = page.lines().find_map(|row| row.strip_prefix(family));
        let count = row.unwrap_or_else(|| panic!("the family is shown: {page}"));
        count.parse::<u64>().expect("a count")
    };
    assert_eq!(cut(), 0, "shown ahead of any frame");

    let stated = |form: Form| Some(proto::Identity { form: Some(form) });
    let acme = || stated(Form::Plain("acme".to_owned()));
    let other = || stated(Form::Plain("other".to_owned()));
    let hashed = stated(Form::Hash(crate::engine::fingerprint(b"acme")));
    for (id, tenant, band, attempt, binding, profile, counted) in [
        (1, acme(), 200, 0, 1, "shared", 1),
        (2, hashed, 100, 0, 1, "shared", 2),
        // A band at the tenant's highest, or under it, stands.
        (3, acme(), 50, 0, 1, "shared", 2),
        // Every other frame reads the band of `"*"`.
        (4, other(), 120, 0, 0, "raised", 2),
        (5, other(), 200, 0, 0, "raised", 3),
        (6, None, 200, 0, 0, "raised", 4),
        // A retry's frame is cut too, and counts nothing.
        (7, acme(), 200, 1, 1, "shared", 4),
    ] {
        let mut frame = bed::frame(id, u64::from(id));
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.tenant = tenant;
        facts.priority = band;
        facts.attempt = attempt;
        let decided = decide_for_explain(&control, frame).await;
        assert!(!decided.leases.is_empty(), "{id}");
        let record = control
            .explain(explain_request(id))
            .await
            .expect("a hit")
            .into_inner();
        assert_eq!((record.generation, record.binding), (1, binding), "{id}");
        assert_eq!(record.profile_name, profile, "{id}");
        assert_eq!(cut(), counted, "{id}");
    }
}

/// A controller takes a sessions rule beside a match on a fact of the
/// request: its catalog says that a request is keyed by its own binding,
/// by its clients' word. The stock table says no such word: it takes the
/// two rules of one key, and refuses two rules of two keys by the later
/// rule's path, with the place of the first binding. The controller's
/// catalog takes them. A decision takes the key its frame states and
/// derives none. So one session's frames under two bindings go to one
/// worker, each under the binding its prompt's size resolved to, and a
/// frame that states no key is decided by its binding's profile.
///
/// Each rule states no cap. The case ends no request, so the session's
/// frames stay in flight together: under a cap its third one would be
/// placed again, as the rule says of a key at its cap.
#[tokio::test]
async fn a_controller_takes_a_sessions_rule_beside_a_match_and_pins_by_the_key_a_frame_states() {
    use std::collections::BTreeSet;

    use proto::identity::Form;

    let ruled = "apiVersion: smg.policy/v1\nview: {headers: [x-talk]}\nprofiles:\n  \
                 named: {pick: random}\nsessions:\n  \
                 first: {sticky_header: x-talk, inflight_cap: 65535}\n  \
                 second: {sticky_header: x-talk, inflight_cap: 65535}\nbindings:\n  \
                 - match: {prompt_tokens: {min: 8}}\n    profile: named\n    \
                 sessions: first\n  \
                 - profile: named\n    \
                 sessions: second\n\
                 explain: {sample: 1}";

    // The same document with another header on its first rule: two keys.
    let two_keys = ruled
        .replace("headers: [x-talk]", "headers: [x-talk, x-chat]")
        .replacen("sticky_header: x-talk", "sticky_header: x-chat", 1);
    let (_elector, _standing, stock) = electing(true);
    let refused = stock
        .shared
        .generations
        .apply(two_keys.as_bytes().to_vec(), Format::Yaml)
        .expect_err("the stock table does not say the word");
    assert_eq!(
        refused.to_string(),
        "bindings[1].sessions: a sessions key chosen by a fact of the request is not in \
         this build: it differs from that of bindings[0], which takes requests of the same \
         model"
    );
    stock
        .shared
        .generations
        .apply(ruled.as_bytes().to_vec(), Format::Yaml)
        .expect("the stock table takes two rules of one key");

    let served = || controller::Controller::served_catalog(StageRegistry::builtin());
    let (_elector, _standing, taking) = electing_in(true, served());
    taking
        .shared
        .generations
        .apply(two_keys.as_bytes().to_vec(), Format::Yaml)
        .expect("a controller takes two keys by its clients' word");
    let (_elector, _standing, control) = electing_in(true, served());
    let _ = bed::fleet(&control.shared.store, &control.shared.objects);
    control
        .shared
        .generations
        .apply(ruled.as_bytes().to_vec(), Format::Yaml)
        .expect("a controller takes a sessions rule beside a match");

    // The worker a frame of `tokens` prompt tokens is decided, under the
    // session key it states, with the binding its decision was kept under.
    let decided = async |id: u8, tokens: u32, key: Option<u64>| {
        let mut frame = bed::frame(id, u64::from(id));
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = tokens;
        facts.session_key = key.map(|key| proto::Identity {
            form: Some(Form::Hash(key)),
        });
        let decision = decide_for_explain(&control, frame).await;
        let Some(proto::decision::Outcome::Pick(pick)) = decision.outcome else {
            panic!("frame {id}: no pick");
        };
        let worker = pick.targets.first().expect("a target").id;
        let record = control.explain(explain_request(id)).await;
        (worker, record.expect("a hit").into_inner().binding)
    };

    // One session: long prompts under the first binding, short ones under
    // the second, one worker.
    let (owner, binding) = decided(1, 300, Some(7)).await;
    assert_eq!(binding, 0);
    for (id, tokens, under) in [(2, 4, 1), (3, 300, 0), (4, 4, 1), (5, 4, 1), (6, 300, 0)] {
        assert_eq!(decided(id, tokens, Some(7)).await, (owner, under), "{id}");
    }
    // Frames that state no key take the profile's draw, under either
    // binding: they reach more than the session's worker.
    let mut reached = BTreeSet::new();
    for id in 10..42 {
        let tokens = if id % 2 == 0 { 300 } else { 4 };
        reached.insert(decided(id, tokens, None).await.0);
    }
    assert!(reached.len() > 1, "{reached:?}");
    // The session's pin stands behind them.
    assert_eq!(decided(50, 4, Some(7)).await, (owner, 1));
}

#[tokio::test]
async fn explain_names_only_the_plan_for_a_shed_ahead_of_the_first_profile() {
    let (_elector, _standing, control) = electing(true);
    let _ = bed::fleet(&control.shared.store, &control.shared.objects);
    explain_spec(&control, "a-first", 1);

    let mut frame = bed::frame(1, 1);
    frame.constraints = Some(proto::Constraints {
        subset_hint: Some(0),
        ..proto::Constraints::default()
    });
    let decision = decide_for_explain(&control, frame).await;
    assert!(matches!(
        decision.outcome,
        Some(proto::decision::Outcome::Shed(shed)) if shed.emptied_by == "subset-hint"
    ));

    let record = control
        .explain(explain_request(1))
        .await
        .expect("the sampled shed")
        .into_inner();
    assert_eq!(record.plan_name, "single");
    assert!(record.profile_name.is_empty(), "{}", record.profile_name);
    assert!(record.picker_name.is_empty());
    assert!(record.filter_names.is_empty());
    assert!(record.scorer_names.is_empty());
    let trace = record
        .decision
        .and_then(|decision| decision.trace)
        .expect("the trace");
    assert_eq!((trace.profile, trace.no_profile), (0, true));
}

#[tokio::test]
async fn explain_refuses_unsupported_or_incomplete_keys_by_field() {
    use proto::explain_request::Key;

    let (_elector, _standing, control) = electing(true);
    for (key, gateway, field) in [
        (Some(Key::DecisionId(0)), "", "decision_id"),
        (None, EXPLAIN_GATEWAY, "request_id"),
        (Some(Key::RequestId(vec![])), EXPLAIN_GATEWAY, "request_id"),
        (
            Some(Key::RequestId(vec![0; 257])),
            EXPLAIN_GATEWAY,
            "request_id",
        ),
        (Some(Key::RequestId(vec![1])), "", "gateway_id"),
    ] {
        let request = from(
            "operator-a",
            proto::ExplainRequest {
                key,
                gateway_id: gateway.to_owned(),
            },
        );
        let refused = control.explain(request).await.expect_err("an invalid key");
        assert_eq!(refused.code(), Code::InvalidArgument);
        assert_eq!(refused.message().split(':').next(), Some(field));
    }
}

#[tokio::test]
async fn explain_is_for_the_leader_and_a_new_term_starts_empty() {
    let (mut elector, standing, control) = electing(true);
    explain_spec(&control, "z-first", 1);
    let _ = decide_for_explain(&control, bed::frame_for("empty", 1, 1)).await;
    assert!(control.explain(explain_request(1)).await.is_ok());
    let no_principal = control
        .explain(Request::new(explain_request(1).into_inner()))
        .await;
    assert_eq!(
        no_principal.expect_err("the call needs a principal").code(),
        Code::Unauthenticated
    );
    let gateway = Service::new(vec![Scope::Gateway], Arc::clone(&control.shared));
    assert_eq!(
        gateway
            .explain(explain_request(1))
            .await
            .expect_err("control scope only")
            .code(),
        Code::PermissionDenied
    );

    assert!(elector.release().expect("the release"));
    standing.send_replace(saw("controller-1@10.0.0.8:30100", 2));
    let mut invalid = explain_request(1);
    invalid.get_mut().key = None;
    for request in [explain_request(1), invalid] {
        let lost = control
            .explain(request)
            .await
            .expect_err("this replica follows");
        assert_eq!(lost.code(), Code::FailedPrecondition);
        let details = RpcStatus::decode(lost.details()).expect("a google.rpc.Status");
        let [detail] = details.details.as_slice() else {
            panic!("one detail: {details:?}");
        };
        let named = proto::NotLeader::decode(detail.value.as_slice()).expect("a NotLeader");
        assert_eq!(named.leader_address, "10.0.0.8:30100");
    }

    elector.lead_at(Instant::now());
    control.shared.store.set_term(2);
    let miss = control
        .explain(explain_request(1))
        .await
        .expect_err("a new lead");
    assert_eq!(miss.code(), Code::NotFound);
    let _ = decide_for_explain(&control, bed::frame_for("empty", 2, 2)).await;
    assert!(control.explain(explain_request(2)).await.is_ok());
    let miss = control
        .explain(explain_request(1))
        .await
        .expect_err("the old record stayed gone");
    assert_eq!(miss.code(), Code::NotFound);
}
