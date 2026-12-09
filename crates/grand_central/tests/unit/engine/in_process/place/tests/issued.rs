//! The cases of a session id a host issues ([`IssuedSession`]).

use super::*;
use crate::{
    document::{spec::Bounds, ISSUED_SESSION},
    engine::IssuedSession,
    tracking::Placed,
};

/// The header the rules below read their key from.
const HEADER: &str = "x-session-id";

/// The header that holds the host's own id of a request.
const OWN: &str = "x-request-id";

/// A sessions rule that reads its key from [`HEADER`] and issues an id.
const ISSUES: &str =
    r#"{ "sticky_header": "x-session-id", "inflight_cap": 65535, "issue_session_id": true }"#;

/// The same rule, which issues none.
const SILENT: &str = r#"{ "sticky_header": "x-session-id", "inflight_cap": 65535 }"#;

/// A block of sources: [`HEADER`], and
/// behind it the request's own id.
const BEHIND_AN_ID: &str =
    r#", "routing_key": { "sources": [{ "header": "x-session-id" }, { "rid": true }] }"#;

/// A block whose target's header hands a
/// session's key too. [`HEADER`] stands behind it.
const BESIDE_A_TARGET: &str = r#", "routing_key": { "sources": [{ "header": "x-worker" },
    { "header": "x-worker", "target": true }, { "header": "x-session-id" }] }"#;

const ISSUES_BY_KEY: &str = r#"{ "inflight_cap": 65535, "issue_session_id": true }"#;

/// A spec of one binding over a rotation, with its sessions rule and key sources.
fn spec(rule: &str, key: &str) -> PolicySpec {
    let text = format!(
        r#"{{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "view": {{ "headers": ["x-session-id"] }},
            "profiles": {{ "turns": {{ "filter": ["healthy"], "pick": "round-robin" }} }},
            "sessions": {{ "sticky": {rule} }},
            "bindings": [{{ "profile": "turns", "sessions": "sticky"{key} }}]
        }}"#
    );
    serde_json::from_str(&text).expect("the spec parses")
}

/// `document` in the engine of a host that issues session ids, as its
/// catalog says. Over the stock catalog the validator refuses a rule that
/// says `issue_session_id`.
fn issuing(document: &PolicySpec) -> &'static InProcess {
    let catalog = StageRegistry::builtin().issuing_session_ids();
    let spec = AppliedSpec::validate_in(document, &catalog, &[]);
    hosted(InProcess::new(spec.expect("the document validates")))
}

/// A request over a list, as its host states it for [`went`].
struct Stated<'a> {
    engine: &'static InProcess,
    list: &'a [Arc<dyn Worker>],
    members: &'a PublishedList,
    request_id: Option<&'a str>,
}

/// The place in the list of the worker a request with `headers` went to,
/// and the routing key its placement names. `issued` is the value its host
/// lends it, where it lends one.
fn placed_of(
    stated: &Stated<'_>,
    headers: &dyn HeaderRead,
    issued: Option<&IssuedSession<'_>>,
) -> (usize, Option<String>) {
    let request = PlaceRequest {
        headers,
        issued_session: issued,
        request_id: stated.request_id,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(stated.members.lent()))
    };
    let mut placement = stated.engine.place(&request).expect("a placement");
    placement.sent(Side::Single);
    let at = stated
        .list
        .iter()
        .position(|worker| Arc::ptr_eq(worker, &placement.worker));
    let key = placement.routing_key.map(str::to_owned);
    (at.expect("a worker of the list"), key)
}

/// [`placed_of`] for a request that is lent no value.
fn went(stated: &Stated<'_>, headers: &dyn HeaderRead) -> (usize, Option<String>) {
    placed_of(stated, headers, None)
}

/// [`placed_of`] for a request that its host lends `issued`.
fn lent(
    stated: &Stated<'_>,
    headers: &dyn HeaderRead,
    issued: &IssuedSession<'_>,
) -> (usize, Option<String>) {
    placed_of(stated, headers, Some(issued))
}

/// Headers that keep each name they are asked, in the order of the asks.
struct Recorded<'a> {
    held: &'a [(&'a str, &'a str)],
    asked: RefCell<Vec<String>>,
}

impl<'a> Recorded<'a> {
    fn of(held: &'a [(&'a str, &'a str)]) -> Self {
        Self {
            held,
            asked: RefCell::default(),
        }
    }

    /// How often the headers were asked `name`.
    fn asks_of(&self, name: &str) -> usize {
        let asked = self.asked.borrow();
        asked.iter().filter(|asked| *asked == name).count()
    }

    /// Whether the headers were asked a name of an issued id's form.
    fn asked_an_issued_name(&self) -> bool {
        let asked = self.asked.borrow();
        asked.iter().any(|name| name.starts_with(ISSUED_SESSION))
    }
}

impl HeaderRead for Recorded<'_> {
    fn header(&self, name: &str) -> Option<&[u8]> {
        self.asked.borrow_mut().push(name.to_owned());
        let (_, value) = self.held.iter().find(|(held, _)| *held == name)?;
        Some(value.as_bytes())
    }
}

/// The keys the engine's session table holds.
fn pins(engine: &'static InProcess) -> usize {
    engine.in_force().spec.engine().sessions().len()
}

/// Whether `places` are the turns of one rotation over `workers`: each the
/// worker behind the one before it.
fn rotates(places: &[usize], workers: usize) -> bool {
    places
        .windows(2)
        .all(|turn| turn[1] == (turn[0] + 1) % workers)
}

/// A request that brings no key is issued one: thirty-two lowercase hex
/// digits derived of its own id, which its placement names as its routing
/// key. The rule pins the id. A request that brings it back under the
/// rule's header follows the pin, whatever turn the rotation is at and
/// whatever its own id, and is issued nothing.
#[test]
fn a_request_that_brings_no_key_is_issued_one_and_the_id_follows_its_pin() {
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let stated = Stated {
        engine: issuing(&spec(ISSUES, "")),
        list: &list,
        members: &members,
        request_id: None,
    };
    let mut sessions = Vec::new();
    for request in 0..6 {
        let own_id = format!("request-{request}");
        let own = [(OWN, own_id.as_str())];
        let issued = IssuedSession::over(&own, OWN);
        let (home, key) = lent(&stated, &own, &issued);
        let id = issued.id().expect("an issued id").to_owned();
        assert_eq!(key.as_deref(), Some(id.as_str()), "the placement's key");
        let hex = |digit: u8| digit.is_ascii_digit() || (b'a'..=b'f').contains(&digit);
        assert!(id.len() == 32 && id.bytes().all(hex), "{id}");
        sessions.push((id, home));
    }
    let ids: BTreeSet<&str> = sessions.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids.len(), sessions.len(), "an id an own id");
    let homes: Vec<usize> = sessions.iter().map(|(_, home)| *home).collect();
    assert!(rotates(&homes, 8), "{homes:?}: the profile placed each");
    for turn in 0..3 {
        for (id, home) in &sessions {
            let brought = [(HEADER, id.as_str()), (OWN, "a-later-request")];
            let issued = IssuedSession::over(&brought, OWN);
            let (at, key) = lent(&stated, &brought, &issued);
            assert_eq!(at, *home, "turn {turn}: {id} follows its pin");
            assert_eq!(key.as_deref(), Some(id.as_str()), "turn {turn}");
            assert_eq!(issued.id(), None, "a key the request brought");
        }
    }
    assert_eq!(pins(stated.engine), sessions.len(), "a pin an id");
}

/// No id is issued where the rule issues none, and none where the host
/// lends a request no value under a rule that issues one. None is issued
/// to a request that bears no own id, or an empty one: the id is derived
/// of nothing else. Each request is placed as a request with no key is:
/// by the profile, with no pin.
#[test]
fn no_id_is_issued_where_the_rule_the_host_or_the_request_hands_none() {
    let own = [(OWN, "request-1")];
    let empty = [(OWN, "")];
    let silent = hosted(engine_of(&spec(SILENT, "")));
    let issues = || issuing(&spec(ISSUES, ""));
    let rows: [(&'static InProcess, &dyn HeaderRead, bool); 4] = [
        (silent, &own, true),
        (issues(), &own, false),
        (issues(), &(), true),
        (issues(), &empty, true),
    ];
    for (row, (engine, brought, lends)) in rows.into_iter().enumerate() {
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let stated = Stated {
            engine,
            list: &list,
            members: &members,
            request_id: None,
        };
        let mut places = Vec::new();
        for turn in 0..8 {
            let issued = IssuedSession::over(brought, OWN);
            let (at, key) = if lends {
                lent(&stated, brought, &issued)
            } else {
                went(&stated, brought)
            };
            assert_eq!((key, issued.id()), (None, None), "row {row}, turn {turn}");
            places.push(at);
        }
        assert!(rotates(&places, 4), "row {row}: {places:?}");
        assert_eq!(pins(engine), 0, "row {row}: no pin");
    }
}

/// One own id is one session id, at every call. A host lends a request a
/// new value at each attempt, as a retry does. Each value answers the id
/// the first call was issued, and the request goes where its pin is. The
/// id is the same in every build: the case holds two by their digits.
/// Ahead of a call a value holds no id. The call asks the value at the
/// issued source alone: the request's headers are asked no name of that
/// form, and the value reads the own id off them once.
#[test]
fn one_own_id_is_one_session_id_at_every_call() {
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let stated = Stated {
        engine: issuing(&spec(ISSUES, "")),
        list: &list,
        members: &members,
        request_id: None,
    };
    let held = [(OWN, "request-1"), ("x-other", "kept")];
    let own = Recorded::of(&held);
    let issued = IssuedSession::over(&own, OWN);
    assert_eq!(issued.id(), None, "no id ahead of a call");
    assert_eq!(own.asks_of(OWN), 0, "and no read of the own id");
    let first = lent(&stated, &own, &issued);
    let id = issued.id().map(str::to_owned);
    assert_eq!(id.as_deref(), Some("e88b927ae857f22932b4b0568a51e25b"));
    assert_eq!(first.1, id, "the placement's key is the id");
    assert!(!own.asked_an_issued_name(), "the value is asked, not they");
    assert_eq!(own.asks_of(OWN), 1, "the id is derived once");
    assert_eq!(own.asks_of("x-other"), 0, "a header no source names");
    for attempt in 1..4 {
        let again = IssuedSession::over(&own, OWN);
        assert_eq!(lent(&stated, &own, &again), first, "attempt {attempt}");
        assert_eq!(again.id().map(str::to_owned), id, "attempt {attempt}");
    }
    let read = issued.asked(HEADER);
    assert_eq!(read, id.as_deref().map(str::as_bytes), "a later ask");
    assert_eq!(own.asks_of(OWN), 4, "a read a value, and none a later ask");
    assert_eq!(pins(stated.engine), 1, "one pin");

    let other = [(OWN, "request-2")];
    let issued = IssuedSession::over(&other, OWN);
    let second = lent(&stated, &other, &issued);
    assert_eq!(issued.id(), Some("bd42d35f2e8f74acaaebc1d87f68d202"));
    assert_eq!(
        second.1.as_deref(),
        issued.id(),
        "another own id, another key"
    );
    assert_eq!(pins(stated.engine), 2, "a pin an own id");
}

/// The id is read behind every source of the binding's key. Under a block
/// that reads the request's own id behind its header, a request that
/// states an id of its own keys by it and is issued nothing. The same
/// request that states none is issued one, of the own id its host holds
/// among its headers.
#[test]
fn an_id_is_issued_behind_every_source_of_the_key() {
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let engine = issuing(&spec(ISSUES_BY_KEY, BEHIND_AN_ID));
    let held = [(OWN, "request-7")];
    let own = Stated {
        engine,
        list: &list,
        members: &members,
        request_id: Some("request-7"),
    };
    let issued = IssuedSession::over(&held, OWN);
    let (_, key) = lent(&own, &held, &issued);
    assert_eq!(key.as_deref(), Some("request-7"));
    assert_eq!(issued.id(), None, "the request's own id is its key");

    let none = Stated {
        request_id: None,
        ..own
    };
    let issued = IssuedSession::over(&held, OWN);
    let (home, key) = lent(&none, &held, &issued);
    let id = issued.id().expect("an issued id").to_owned();
    assert_eq!(key.as_deref(), Some(id.as_str()));
    let brought = [(HEADER, id.as_str())];
    for stated in [&own, &none] {
        let (at, key) = went(stated, &brought);
        assert_eq!(at, home, "the id follows its pin ahead of a request's id");
        assert_eq!(key.as_deref(), Some(id.as_str()));
    }
}

/// An id comes back under no header that names a worker. Under a block
/// whose target's header hands a session's key too, the id is asked under
/// the next header of the key. The request that brings it back there names
/// no worker and follows its pin. Under the target's header an id is no
/// number, and a request that bears one there reaches no worker.
#[test]
fn an_issued_id_comes_back_under_no_header_that_names_a_worker() {
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let stated = Stated {
        engine: issuing(&spec(ISSUES_BY_KEY, BESIDE_A_TARGET)),
        list: &list,
        members: &members,
        request_id: None,
    };
    let own = [(OWN, "request-7")];
    let issued = IssuedSession::over(&own, OWN);
    let (home, key) = lent(&stated, &own, &issued);
    let id = issued.id().expect("an issued id").to_owned();
    let under = issued.issued().map(|(_, under)| under);
    assert_eq!(under, Some(HEADER), "the header behind the target's");
    assert_eq!(key.as_deref(), Some(id.as_str()));
    let brought = [(HEADER, id.as_str())];
    for turn in 0..3 {
        let (at, key) = went(&stated, &brought);
        assert_eq!(at, home, "turn {turn}: the id follows its pin");
        assert_eq!(key.as_deref(), Some(id.as_str()));
    }
    let names_none = [("x-worker", id.as_str())];
    let request = PlaceRequest {
        headers: &names_none,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    assert!(stated.engine.place(&request).is_err(), "no number");
}

/// A request that names its profile is issued an id as any other is
/// ([`InProcess::place_overriding`]). The named profile places it and the
/// binding's rule pins the id. A plain request that brings the id back
/// follows the pin.
#[test]
fn a_request_that_names_its_profile_is_issued_an_id_too() {
    let text = format!(
        r#"{{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "view": {{ "headers": ["x-session-id"] }},
            "profiles": {{
                "first": {{ "filter": ["healthy"], "pick": "passthrough" }},
                "turns": {{ "filter": ["healthy"], "pick": "round-robin" }}
            }},
            "sessions": {{ "sticky": {ISSUES} }},
            "bindings": [{{ "profile": "first", "override": "allowed", "sessions": "sticky" }}]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("the spec parses");
    let catalog = StageRegistry::builtin()
        .naming_profiles()
        .issuing_session_ids();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let mut sessions = Vec::new();
    for request in 0..4 {
        let own_id = format!("request-{request}");
        let own = [(OWN, own_id.as_str())];
        let issued = IssuedSession::over(&own, OWN);
        let request = PlaceRequest {
            headers: &own,
            issued_session: Some(&issued),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placed = engine.place_overriding(&request, b"turns");
        let mut placement = placed.expect("a placement");
        placement.sent(Side::Single);
        assert_eq!(placement.profile, "turns");
        let id = issued.id().expect("an issued id").to_owned();
        assert_eq!(placement.routing_key, Some(id.as_str()));
        sessions.push((id, placement.id()));
    }
    for (id, home) in &sessions {
        let brought = [(HEADER, id.as_str())];
        let request = PlaceRequest {
            headers: &brought,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Single);
        assert_eq!(placement.id(), *home, "{id} follows its pin");
    }
}

/// The `manual` preset whose rule issues an id, in the engine of a host
/// that issues ids. The rule's assignment is `random`: the engine asks a
/// request's maker whether the request states a key, and decides one that
/// states none by one pick.
fn manual_issuing() -> &'static InProcess {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    document.generation = 1;
    let rule = document.rule_mut(0);
    rule.expect("the stock rule").issue_session_id = true;
    issuing(&document)
}

/// Under a rule of assignment `random` the id is asked at the maker's word
/// ([`RequestMaker::states_session_key`]): the request states a key, and
/// its making takes the key that word derived. So the request is made,
/// issued and pinned, and the id brought back follows the pin.
#[test]
fn an_id_is_asked_at_the_makers_word_under_a_rule_of_assignment_random() {
    let engine = manual_issuing();
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let own = [(OWN, "request-0")];
    let issued = IssuedSession::over(&own, OWN);
    let request = PlaceRequest {
        headers: &own,
        issued_session: Some(&issued),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let spec = engine.standing_spec();
    let made = Made::new(engine, &request, &[]);
    assert_eq!(issued.id(), None, "no id ahead of the word");
    assert!(made.states_session_key(spec), "its issued id is its key");
    let id = issued.id().expect("asked at the word").to_owned();
    let key = made.make(spec).facts.session_key;
    assert_eq!(key.plain, Some(id.as_str()), "the making's key");

    let stated = Stated {
        engine,
        list: &list,
        members: &members,
        request_id: None,
    };
    let mut sessions = Vec::new();
    for request in 1..7 {
        let own_id = format!("request-{request}");
        let own = [(OWN, own_id.as_str())];
        let issued = IssuedSession::over(&own, OWN);
        let (home, key) = lent(&stated, &own, &issued);
        let id = issued.id().expect("an issued id").to_owned();
        assert_eq!(key.as_deref(), Some(id.as_str()), "the placement's key");
        sessions.push((id, home));
    }
    assert_eq!(pins(engine), sessions.len(), "a pin an id");
    for (id, home) in &sessions {
        let brought = [(MANUAL_SESSION_HEADER, id.as_str())];
        for turn in 0..3 {
            let (at, _) = went(&stated, &brought);
            assert_eq!(at, *home, "turn {turn}: {id} follows its pin");
        }
    }
}

/// Under the same rule a request that its host lends no value holds none
/// under the reserved name, and its headers are asked no name of that
/// form. The maker says the request states no key, so the engine decides
/// it by one pick, as it did: with no key and no pin.
#[test]
fn a_request_lent_no_value_keeps_its_one_pick_under_a_rule_that_issues() {
    let engine = manual_issuing();
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let held = [(OWN, "request-0")];
    let own = Recorded::of(&held);
    let request = PlaceRequest {
        headers: &own,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let spec = engine.standing_spec();
    let made = Made::new(engine, &request, &[]);
    assert!(!made.states_session_key(spec), "no value under the name");
    let stated = Stated {
        engine,
        list: &list,
        members: &members,
        request_id: None,
    };
    for turn in 0..16 {
        let (_, key) = went(&stated, &own);
        assert_eq!(key, None, "turn {turn}");
    }
    assert_eq!(pins(engine), 0, "no pin");
    assert!(!own.asked_an_issued_name(), "nobody is asked the name");
    assert_eq!(own.asks_of(OWN), 0, "and the own id is read for no id");
}

/// The engine says by one word whether a binding of the document in force
/// issues an id ([`InProcess::issues_session_ids`]), and the word turns
/// with the document: a host asks it at each request.
#[test]
fn the_engine_says_whether_its_document_issues_ids() {
    let catalog = StageRegistry::builtin().issuing_session_ids();
    let under = |rules: &str, generation: u64| {
        let mut document = spec(rules, "");
        document.generation = generation;
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("the document validates")
    };
    let engine = hosted(InProcess::new(under(SILENT, 1)));
    assert!(!engine.issues_session_ids(), "a rule that issues none");
    engine.apply(under(ISSUES, 2)).expect("the next generation");
    assert!(engine.issues_session_ids(), "a rule that issues one");
    engine.apply(under(SILENT, 3)).expect("the next generation");
    assert!(!engine.issues_session_ids(), "the word turned back");
}

/// A prompt the first binding of [`two_headers`] takes, and one it leaves
/// to the second.
const LONG: &[u32] = &[7; 8];
const SHORT: &[u32] = &[7; 7];

/// The header the long prompts' binding reads its key from.
const LONG_HEADER: &str = "x-long-session";

/// A spec of two bindings that each issue an id, by two headers. A prompt
/// of eight token ids or more keys by [`LONG_HEADER`], and every other
/// request by [`HEADER`].
fn two_headers() -> PolicySpec {
    let mut document = spec(ISSUES, "");
    document.view.headers.push(LONG_HEADER.to_owned());
    let mut long = document.bindings[0].clone();
    long.matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    let mut rule = document.rule(0).cloned().expect("the rule");
    rule.sticky_header = LONG_HEADER.to_owned();
    long.sessions = Some("long".to_owned());
    document.bindings.insert(0, long);
    document.set_rule(0, Some(rule));
    document
}

/// The owned answer of a request that was issued an id says the id and
/// the header it goes back under, off the value its host lent the request
/// ([`Placed::issuing`]). The header is the taking binding's, as the
/// call's own ask named it: under a spec of two bindings that issue by two
/// headers, each request's answer names its own. A spec put in force
/// behind the calls moves neither.
#[test]
fn an_answer_says_the_id_its_request_was_issued_under_the_taking_bindings_header() {
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .issuing_session_ids();
    let spec = AppliedSpec::validate_in(&two_headers(), &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let own = [(OWN, "request-1")];
    let mut answers = Vec::new();
    for (tokens, header) in [(LONG, LONG_HEADER), (SHORT, HEADER)] {
        let issued = IssuedSession::over(&own, OWN);
        let mut request = PlaceRequest {
            headers: &own,
            issued_session: Some(&issued),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        request.prompt.tokens = Some(tokens);
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Single);
        let worker = Arc::clone(&placement.worker);
        let answer = Placed::by_engine(worker, None, placement.routing_key).issuing(&issued);
        assert_eq!(answer.issued_session(), issued.id(), "{header}");
        assert_eq!(answer.issued_session_header(), Some(header));
        answers.push((answer, header));
    }
    let mut silent = self::spec(SILENT, "");
    silent.generation = 2;
    let silent = AppliedSpec::validate_in(&silent, &catalog, &[]);
    let applied = engine.apply(silent.expect("the document validates"));
    applied.expect("the next generation");
    assert!(
        !engine.issues_session_ids(),
        "the spec in force issues none"
    );
    for (answer, header) in &answers {
        let id = answer.issued_session();
        assert_eq!(id, Some("e88b927ae857f22932b4b0568a51e25b"), "{header}");
        assert_eq!(answer.issued_session_header(), Some(*header));
    }
}

/// A value that was asked no id leaves an answer as it stands, and both
/// readers say none: here a request that brought its key. An answer of the
/// host's own pick stays one, and tells the engine nothing.
#[test]
fn an_answer_whose_request_was_issued_no_id_stands_as_it_was() {
    let engine = issuing(&spec(ISSUES, ""));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let brought = [(HEADER, "conv-1"), (OWN, "request-1")];
    let issued = IssuedSession::over(&brought, OWN);
    let request = PlaceRequest {
        headers: &brought,
        issued_session: Some(&issued),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let mut placement = engine.place(&request).expect("a placement");
    placement.sent(Side::Single);
    assert_eq!(placement.routing_key, Some("conv-1"));
    let worker = Arc::clone(&placement.worker);
    let answer = Placed::by_engine(worker, None, placement.routing_key).issuing(&issued);
    let said = (answer.issued_session(), answer.issued_session_header());
    assert_eq!(said, (None, None), "the request brought its key");

    let unasked = IssuedSession::over(&(), OWN);
    let picked = Placed::from(Arc::clone(&list[0])).issuing(&unasked);
    assert!(!picked.tells_end(), "an answer of the host's own pick");
    assert_eq!(picked.issued_session(), None);
}

/// A spec of two bindings that each issue an id under a block of sources,
/// one header each. A prompt of eight token ids or more keys by
/// [`LONG_HEADER`], and every other request by [`HEADER`].
fn two_blocks() -> PolicySpec {
    let text = r#"{
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": { "headers": ["x-session-id", "x-long-session"] },
        "profiles": { "turns": { "filter": ["healthy"], "pick": "round-robin" } },
        "sessions": { "sticky": { "inflight_cap": 65535, "issue_session_id": true } },
        "bindings": [
            { "match": { "prompt_tokens": { "min": 8 } }, "profile": "turns",
              "routing_key": { "sources": [{ "header": "x-long-session" }] },
              "sessions": "sticky" },
            { "profile": "turns",
              "routing_key": { "sources": [{ "header": "x-session-id" }] },
              "sessions": "sticky" }
        ]
    }"#;
    serde_json::from_str(text).expect("the spec parses")
}

/// Where a request of `tokens` with `headers` went, the routing key its
/// placement names, and the header its answer says an issued id goes back
/// under. Its host lends it `issued`.
fn went_by_size(
    stated: &Stated<'_>,
    tokens: &'static [u32],
    headers: &dyn HeaderRead,
    issued: &IssuedSession<'_>,
) -> (usize, Option<String>, Option<String>) {
    let mut request = PlaceRequest {
        headers,
        issued_session: Some(issued),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(stated.members.lent()))
    };
    request.prompt.tokens = Some(tokens);
    let mut placement = stated.engine.place(&request).expect("a placement");
    placement.sent(Side::Single);
    let at = stated
        .list
        .iter()
        .position(|worker| Arc::ptr_eq(worker, &placement.worker));
    let key = placement.routing_key.map(str::to_owned);
    let worker = Arc::clone(&placement.worker);
    let answer = Placed::by_engine(worker, None, placement.routing_key).issuing(issued);
    let header = answer.issued_session_header().map(str::to_owned);
    (at.expect("a worker of the list"), key, header)
}

/// An id is issued beside a match on a fact of the request too, under the
/// block of sources of the binding that takes the request. A host that
/// keys a request by the request's own binding and issues ids takes such a
/// spec: two bindings that each issue an id behind one header of their
/// own, the first for the long prompts. A long request that brings no key
/// is issued an id that goes back under the long binding's header, and a
/// short one under the other's. Each id is held under its own binding: a
/// request that brings it back under that binding's header follows its pin
/// and is issued nothing. Under the other binding's header it is no key of
/// the request, which is issued an id of its own.
#[test]
fn an_id_is_issued_under_the_block_of_the_binding_that_takes_the_request() {
    let catalog = StageRegistry::builtin()
        .keying_by_binding()
        .issuing_session_ids();
    let spec = AppliedSpec::validate_in(&two_blocks(), &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let stated = Stated {
        engine,
        list: &list,
        members: &members,
        request_id: None,
    };
    // A request that brings no key, of each size.
    let mut sessions = Vec::new();
    for (tokens, header, own_id) in [
        (LONG, LONG_HEADER, "request-1"),
        (SHORT, HEADER, "request-2"),
    ] {
        let own = [(OWN, own_id)];
        let issued = IssuedSession::over(&own, OWN);
        let (home, key, back) = went_by_size(&stated, tokens, &own, &issued);
        let id = issued.id().expect("an issued id").to_owned();
        assert_eq!(key.as_deref(), Some(id.as_str()), "{header}: the key");
        assert_eq!(back.as_deref(), Some(header), "the taking binding's");
        sessions.push((tokens, header, id, home));
    }
    assert_eq!(pins(engine), 2, "a pin an id");
    for (tokens, header, id, home) in &sessions {
        // Brought back under its own binding's header, at any turn.
        for turn in 0..3 {
            let brought = [(*header, id.as_str()), (OWN, "a-later-request")];
            let issued = IssuedSession::over(&brought, OWN);
            let (at, key, back) = went_by_size(&stated, tokens, &brought, &issued);
            assert_eq!(at, *home, "turn {turn}: {id} follows its pin");
            assert_eq!(key.as_deref(), Some(id.as_str()), "turn {turn}");
            assert_eq!((issued.id(), back), (None, None), "a key it brought");
        }
        // Under the other binding's header it is no source of this one.
        let other = if *header == HEADER {
            LONG_HEADER
        } else {
            HEADER
        };
        let own_id = format!("later-under-{other}");
        let brought = [(other, id.as_str()), (OWN, own_id.as_str())];
        let issued = IssuedSession::over(&brought, OWN);
        let (_, key, back) = went_by_size(&stated, tokens, &brought, &issued);
        let own = issued.id().expect("an id of its own").to_owned();
        assert_ne!(&own, id, "{header}");
        assert_eq!(key.as_deref(), Some(own.as_str()), "{header}");
        assert_eq!(back.as_deref(), Some(*header), "{header}");
    }
}
