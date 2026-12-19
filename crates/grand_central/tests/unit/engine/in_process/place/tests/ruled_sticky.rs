//! Ruled single requests under row-ordering scorers and turn-taking pickers try the
//! indexed sticky-pin path (`follow_pin`) before scanning the worker list (`hold_ahead`).
//! A healthy sticky hit checks `admits` once; every fallback path reaches `hold_ahead`
//! and the full scan with identical results.

use super::{
    prompt_entry::{stating, Entry},
    *,
};
use crate::{
    engine::{framework::DecisionScope, in_process::single::tests::lending, view::PoolFacts},
    tracking::lease::TransportClass,
};

const STICKY_HEADER: &str = "x-session-id";

fn sticky_spec(profile_json: &str, rule_placed: bool, inflight_cap: u16) -> PolicySpec {
    let placed = if rule_placed { "told" } else { "untold" };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
        "view":{{"headers":["{STICKY_HEADER}"]}},
        "profiles":{{"p":{profile_json}}},
        "sessions":{{"sticky":{{
            "sticky_header":"{STICKY_HEADER}",
            "assignment":"delegate",
            "rule_placed":"{placed}",
            "inflight_cap":{inflight_cap}
        }}}},
        "bindings":[{{"match":{{"model":"*"}},"profile":"p","sessions":"sticky"}}]}}"#
    );
    serde_json::from_str(&text).expect("valid sticky policy spec")
}

fn pin_session(engine: &'static InProcess, members: &PublishedList, key: &str) -> WorkerId {
    let headers = [(STICKY_HEADER, key)];
    let req = PlaceRequest {
        headers: &headers,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let mut placement = engine.place(&req).expect("initial placement");
    let id = placement.id();
    placement.sent(Side::Single);
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    id
}

#[derive(Debug)]
struct RowOrderingScorer;

impl Lifecycle for RowOrderingScorer {}

impl Scorer for RowOrderingScorer {
    fn name(&self) -> &'static str {
        "row-ordering"
    }

    fn orders_by_its_rows(&self) -> bool {
        true
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        for (slot, &at) in out.iter_mut().zip(kept) {
            *slot = 1.0 / (1.0 + candidates[at as usize].in_flight as f32);
        }
        TieBand(0.0)
    }
}

#[derive(Debug)]
struct CountingScope(Arc<AtomicU32>);

impl Lifecycle for CountingScope {}

impl DecisionScope for CountingScope {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {
        self.0.fetch_add(1, atomic::Ordering::Relaxed);
    }

    fn close(&self) {}
}

impl Filter for CountingScope {
    fn name(&self) -> &'static str {
        "counting-scope"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self)
    }
}

#[derive(Debug)]
struct LeaseSpy(Heard);

impl Lifecycle for LeaseSpy {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        self.0.lock().push(("issued".into(), lease.booked));
    }

    fn on_dispatched(&self, _: &Lease, target: &Target, _: Side, _: u32) {
        self.0.lock().push(("dispatched".into(), target.id));
    }

    fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
        self.0
            .lock()
            .push((format!("released:{reason:?}"), lease.booked));
    }
}

impl Scorer for LeaseSpy {
    fn name(&self) -> &'static str {
        "lease-spy"
    }

    fn orders_by_its_rows(&self) -> bool {
        true
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        for (slot, &at) in out.iter_mut().zip(kept) {
            *slot = 1.0 / (1.0 + candidates[at as usize].in_flight as f32);
        }
        TieBand(0.0)
    }
}

#[test]
fn sticky_hit_checks_admits_once_for_row_ordering_and_turn_taking_profiles() {
    let profiles = [
        (
            "least-load",
            r#"{"filter":["healthy","not-tried"],"score":["least-load"],"pick":"best"}"#,
        ),
        (
            "session-affinity+least-load",
            r#"{"filter":["healthy","not-tried"],"score":["session-affinity","least-load"],"pick":"best"}"#,
        ),
        (
            "resident-work",
            r#"{"filter":["healthy","not-tried"],"score":[{"resident-work":{"request_tokens":0}}],"pick":"best"}"#,
        ),
        (
            "round-robin",
            r#"{"filter":["healthy","not-tried"],"pick":"round-robin"}"#,
        ),
    ];

    for (name, profile_json) in profiles {
        let doc = sticky_spec(profile_json, false, u16::MAX);
        let engine = hosted(engine_of(&doc));
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let pinned = pin_session(engine, &members, "sess-hit");

        let asked = RefCell::new(Vec::new());
        let rule = |worker: &dyn Worker| {
            asked.borrow_mut().push(worker_id(worker));
            true
        };
        let headers = [(STICKY_HEADER, "sess-hit")];
        let req = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placement = engine.place(&req).expect("sticky hit placement");
        assert_eq!(placement.id(), pinned, "{name}: must follow pinned worker");
        assert_eq!(
            asked.borrow().len(),
            1,
            "{name}: sticky hit should check admits once"
        );
        assert_eq!(
            *asked.borrow(),
            vec![pinned],
            "{name}: should only check the pinned worker"
        );
    }
}

#[test]
fn sticky_hit_checks_admits_once_for_custom_row_ordering_scorer() {
    let mut stages = StageRegistry::builtin();
    stages
        .scorer("row-ordering", || Box::new(RowOrderingScorer))
        .expect("register scorer");
    let doc = sticky_spec(
        r#"{"filter":["healthy","not-tried"],"score":["row-ordering"],"pick":"best"}"#,
        false,
        u16::MAX,
    );
    let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid spec");
    let engine = hosted(InProcess::new(spec));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let pinned = pin_session(engine, &members, "sess-custom");

    let checks = Cell::new(0usize);
    let rule = |_: &dyn Worker| {
        checks.set(checks.get() + 1);
        true
    };
    let headers = [(STICKY_HEADER, "sess-custom")];
    let req = PlaceRequest {
        headers: &headers,
        admits: Some(&rule),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placed = engine.place(&req).expect("sticky hit").id();
    assert_eq!(placed, pinned);
    assert_eq!(checks.get(), 1, "sticky hit should check admits once");
}

#[test]
fn sticky_hit_checks_admits_once_under_by_request_binding() {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
        "view":{{"headers":["{STICKY_HEADER}"]}},
        "profiles":{{
          "p":{{"filter":["healthy","not-tried"],"score":["least-load"],"pick":"best"}},
          "r":{{"filter":["healthy"],"pick":"random"}}}},
        "sessions":{{"sticky":{{"sticky_header":"{STICKY_HEADER}","assignment":"delegate","inflight_cap":65535}}}},
        "bindings":[
          {{"match":{{"model":"{MODEL}","prompt_tokens":{{"min":8}}}},"profile":"p","sessions":"sticky"}},
          {{"match":{{"model":"*"}},"profile":"r","sessions":"sticky"}}
        ]}}"#
    );
    let doc: PolicySpec = serde_json::from_str(&text).expect("valid by-request spec");
    let engine = hosted(engine_of(&doc));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..16).collect();
    let headers = [(STICKY_HEADER, "sess-by-req")];
    let make_req = |admits| {
        let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
        req.headers = &headers;
        req.prompt.tokens = Some(&tokens);
        req.admits = admits;
        req
    };
    let mut first = engine.place(&make_req(None)).expect("first");
    let pinned = first.id();
    first.sent(Side::Single);

    let checks = Cell::new(0usize);
    let rule = |_: &dyn Worker| {
        checks.set(checks.get() + 1);
        true
    };
    let hit = engine.place(&make_req(Some(&rule))).expect("sticky hit");
    assert_eq!(hit.id(), pinned);
    assert_eq!(checks.get(), 1);
}

#[test]
fn fallback_paths_reach_full_scan_with_identical_results() {
    // 1. Miss (unpinned key) under round-robin rotates only the admitted subset.
    {
        let doc = sticky_spec(
            r#"{"filter":["healthy","not-tried"],"pick":"round-robin"}"#,
            false,
            u16::MAX,
        );
        let engine = hosted(engine_of(&doc));
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        // Seed one unrelated pin so SessionTable is non-empty.
        let _ = pin_session(engine, &members, "other-sess");

        let refused = worker_id(list[0].as_ref());
        let asked = RefCell::new(Vec::new());
        let rule = |w: &dyn Worker| {
            asked.borrow_mut().push(worker_id(w));
            worker_id(w) != refused
        };
        let headers = [(STICKY_HEADER, "fresh-miss")];
        let req = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placed = engine.place(&req).expect("miss placement").id();
        assert_ne!(placed, refused);
        // hold_ahead scanned all 4 workers once, then walk checked the chosen worker.
        assert_eq!(asked.borrow().len(), 5, "miss must reach hold_ahead scan");
    }

    // 2. Ineligible pin (pinned worker becomes NotReady) falls back to full scan.
    {
        let doc = sticky_spec(
            r#"{"filter":["healthy","not-tried"],"score":["least-load"],"pick":"best"}"#,
            false,
            u16::MAX,
        );
        let engine = hosted(engine_of(&doc));
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let pinned = pin_session(engine, &members, "sess-unready");
        let pinned_idx = list
            .iter()
            .position(|w| worker_id(w.as_ref()) == pinned)
            .expect("pinned idx");
        list[pinned_idx].set_status(WorkerStatus::NotReady);
        let refused_idx = (pinned_idx + 1) % 4;
        let refused = worker_id(list[refused_idx].as_ref());
        let asked = RefCell::new(Vec::new());
        let rule = |w: &dyn Worker| {
            asked.borrow_mut().push(worker_id(w));
            worker_id(w) != refused
        };
        let headers = [(STICKY_HEADER, "sess-unready")];
        let req = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placed = engine.place(&req).expect("ineligible fallback").id();
        assert_ne!(placed, pinned);
        assert_ne!(placed, refused);
        assert_eq!(
            asked.borrow().len(),
            5,
            "ineligible pin must fall back to hold_ahead scan"
        );
    }

    // 3. Capped pin (inflight_cap == 1) falls back to full scan and respects admits.
    {
        let doc = sticky_spec(
            r#"{"filter":["healthy","not-tried"],"score":["least-load"],"pick":"best"}"#,
            false,
            1,
        );
        let engine = hosted(engine_of(&doc));
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let pinned = pin_session(engine, &members, "sess-cap");
        let pinned_idx = list
            .iter()
            .position(|w| worker_id(w.as_ref()) == pinned)
            .expect("pinned idx");
        list[pinned_idx].increment_load();
        list[pinned_idx].increment_routing_key_load("sess-cap");
        let refused_idx = (pinned_idx + 1) % 4;
        let refused = worker_id(list[refused_idx].as_ref());
        let asked = RefCell::new(Vec::new());
        let rule = |w: &dyn Worker| {
            asked.borrow_mut().push(worker_id(w));
            worker_id(w) != refused
        };
        let headers = [(STICKY_HEADER, "sess-cap")];
        let req = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placed = engine.place(&req).expect("capped fallback").id();
        assert_ne!(placed, pinned, "capped pin must respill");
        assert_ne!(placed, refused, "respill must obey admits");
        assert_eq!(
            asked.borrow().len(),
            5,
            "capped pin must fall back to hold_ahead scan"
        );
    }

    // 4. Shadow binding falls back to full scan and still records shadow counts.
    {
        let mut doc = sticky_spec(
            r#"{"filter":["healthy","not-tried"],"score":["least-load"],"pick":"best"}"#,
            false,
            u16::MAX,
        );
        let twin = doc.profiles["p"].clone();
        doc.profiles.insert("shadow_p".into(), twin);
        doc.bindings[0].shadow = Some(ShadowSpec::Profile("shadow_p".into()));
        let engine = hosted(engine_of(&doc));
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let pinned = pin_session(engine, &members, "sess-shadow");

        let asked = RefCell::new(Vec::new());
        let rule = |w: &dyn Worker| {
            asked.borrow_mut().push(worker_id(w));
            true
        };
        let headers = [(STICKY_HEADER, "sess-shadow")];
        let req = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placed = engine.place(&req).expect("shadow hit").id();
        assert_eq!(placed, pinned);
        assert_eq!(
            asked.borrow().len(),
            5,
            "shadow binding must fall back to hold_ahead scan"
        );
        let mut shadows = 0u64;
        engine.shadow_counts(|c| shadows += c.count);
        assert!(shadows >= 2, "shadow must run on both requests");
    }

    // 5. Scoped profile falls back to full scan and opens scope.
    {
        let opened = Arc::new(AtomicU32::new(0));
        let opened_ref = Arc::clone(&opened);
        let mut stages = StageRegistry::builtin();
        stages
            .filter("counting-scope", move || {
                Box::new(CountingScope(Arc::clone(&opened_ref)))
            })
            .expect("register filter");
        let doc = sticky_spec(
            r#"{"filter":["healthy","counting-scope"],"score":["least-load"],"pick":"best"}"#,
            false,
            u16::MAX,
        );
        let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid spec");
        let engine = hosted(InProcess::new(spec));
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let pinned = pin_session(engine, &members, "sess-scope");
        let before = opened.load(atomic::Ordering::Relaxed);

        let asked = RefCell::new(Vec::new());
        let rule = |w: &dyn Worker| {
            asked.borrow_mut().push(worker_id(w));
            true
        };
        let headers = [(STICKY_HEADER, "sess-scope")];
        let req = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placed = engine.place(&req).expect("scoped hit").id();
        assert_eq!(placed, pinned);
        assert_eq!(
            asked.borrow().len(),
            5,
            "scoped profile must fall back to hold_ahead scan"
        );
        assert_eq!(
            opened.load(atomic::Ordering::Relaxed),
            before + 1,
            "scope must open on full pass"
        );
    }

    // 6. Refusal: admits rejects the pinned worker -> releases pin lease, scans, picks admitted.
    {
        let heard = Heard::default();
        let spy_heard = Arc::clone(&heard);
        let mut stages = StageRegistry::builtin();
        stages
            .scorer("lease-spy", move || {
                Box::new(LeaseSpy(Arc::clone(&spy_heard)))
            })
            .expect("register spy");
        let doc = sticky_spec(
            r#"{"filter":["healthy","not-tried"],"score":["lease-spy"],"pick":"best"}"#,
            true,
            u16::MAX,
        );
        let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid spec");
        let engine = hosted(InProcess::new(spec));
        let list = pool(4);
        // Make worker 2 least loaded among non-pinned workers.
        list[1].increment_load();
        list[1].increment_load();
        list[3].increment_load();
        list[3].increment_load();
        let members = PublishedList::new(Arc::clone(&list));
        let pinned = pin_session(engine, &members, "sess-refuse");
        heard.lock().clear();

        let rule = |w: &dyn Worker| worker_id(w) != pinned;
        let headers = [(STICKY_HEADER, "sess-refuse")];
        let req = PlaceRequest {
            headers: &headers,
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let mut placed = engine.place(&req).expect("refused pin fallback");
        assert_ne!(placed.id(), pinned);
        placed.sent(Side::Single);

        let events = heard.lock().clone();
        assert_eq!(
            events[0],
            ("issued".into(), pinned),
            "pin attempt issued lease"
        );
        assert_eq!(
            events[1],
            ("released:CommitFailed".into(), pinned),
            "refused pin lease released on CommitFailed"
        );
        assert_eq!(events[2].0, "issued");
        assert_eq!(events[3].0, "dispatched");
        assert_eq!(events[2].1, placed.id());
        assert_eq!(events[3].1, placed.id());
    }

    // 7. Refusal of ALL workers sheds under admits (`taken_by_none`).
    {
        let doc = sticky_spec(
            r#"{"filter":["healthy","not-tried"],"score":["least-load"],"pick":"best"}"#,
            false,
            u16::MAX,
        );
        let engine = hosted(engine_of(&doc));
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let _ = pin_session(engine, &members, "sess-all-refused");
        let nobody = |_: &dyn Worker| false;
        let headers = [(STICKY_HEADER, "sess-all-refused")];
        let req = PlaceRequest {
            headers: &headers,
            admits: Some(&nobody),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let shed = Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "admits",
            retry_after_secs: 1,
            side: None,
        };
        assert_eq!(engine.place(&req).err(), Some(shed));
    }
}

#[test]
fn sticky_refusal_matches_narrowed_list_under_cache_aware_spill_gate() {
    use super::prompt_entry::holders;

    let mut doc = PolicySpec::preset("cache_aware").expect("preset");
    doc.generation = 1;
    doc.view.headers.push(STICKY_HEADER.into());
    let rule: SessionsSpec = serde_json::from_str(&format!(
        r#"{{"sticky_header":"{STICKY_HEADER}","assignment":"delegate","rule_placed":"told","inflight_cap":65535}}"#
    ))
    .expect("valid session spec");
    doc.sessions.insert("sticky".into(), rule);
    doc.bindings[0].sessions = Some(serde_json::from_str(r#""sticky""#).expect("session ref"));
    let spec = AppliedSpec::validate(&doc).expect("valid spec");
    let (engine, tree) = lending(spec);
    let engine = hosted(engine);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..1_600).collect();
    let entry = Entry::of(&tokens);
    let headers = [(STICKY_HEADER, "sess-spill")];
    let mut first_req = stating(&members, &entry, None);
    first_req.headers = &headers;
    let mut first = engine.place(&first_req).expect("first");
    let pinned = first.id();
    first.sent(Side::Single);

    // Healthy sticky hit with prompt entry checks admits once (inside sends_to) and keeps holder.
    let checks = Cell::new(0usize);
    let allow = |_: &dyn Worker| {
        checks.set(checks.get() + 1);
        true
    };
    let mut hit_req = stating(&members, &entry, Some(&allow));
    hit_req.headers = &headers;
    assert_eq!(engine.place(&hit_req).expect("sticky hit").id(), pinned);
    assert_eq!(checks.get(), 1);
    assert_eq!(holders(&tree, &tokens), [pinned]);

    // Refused sticky pin does not store prompt on refused worker and picks an admitted worker.
    let refused = |w: &dyn Worker| worker_id(w) != pinned;
    let tokens2: Vec<u32> = (10_000..11_600).collect();
    let entry2 = Entry::of(&tokens2);
    let mut req = stating(&members, &entry2, Some(&refused));
    req.headers = &headers;
    let placed = engine.place(&req).expect("fallback placement").id();
    assert_ne!(placed, pinned);
    assert_eq!(holders(&tree, &tokens2), [placed]);
}

#[test]
fn round_robin_sticky_hit_keeps_turn_and_refusal_rotates_admitted_set() {
    let doc = sticky_spec(
        r#"{"filter":["healthy","not-tried"],"pick":"round-robin"}"#,
        false,
        u16::MAX,
    );
    let engine = hosted(engine_of(&doc));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let pinned = pin_session(engine, &members, "sess-rr");

    let word = &engine.members_of(members.lent()).rotation.0;
    let before = word.load(atomic::Ordering::Relaxed);
    let checks = Cell::new(0usize);
    let allow = |_: &dyn Worker| {
        checks.set(checks.get() + 1);
        true
    };
    let headers = [(STICKY_HEADER, "sess-rr")];
    let hit_req = PlaceRequest {
        headers: &headers,
        admits: Some(&allow),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    assert_eq!(engine.place(&hit_req).expect("rr hit").id(), pinned);
    assert_eq!(checks.get(), 1);
    assert_eq!(
        word.load(atomic::Ordering::Relaxed),
        before,
        "sticky hit must not advance whole-list rotation"
    );

    // Refusing the pinned worker rotates the admitted subset without advancing whole-list turn.
    let refuse_pin = |w: &dyn Worker| worker_id(w) != pinned;
    let ref_req = PlaceRequest {
        headers: &headers,
        admits: Some(&refuse_pin),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placed = engine.place(&ref_req).expect("rr refusal fallback").id();
    assert_ne!(placed, pinned);
    assert_eq!(
        word.load(atomic::Ordering::Relaxed),
        before,
        "refused pin fallback must rotate admitted subset, not whole list"
    );
}

#[test]
fn refusal_of_primary_pin_reaches_failover_pin_under_original_recovery() {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
        "view":{{"headers":["{STICKY_HEADER}"]}},
        "profiles":{{"p":{{"filter":["healthy","not-tried"],"score":["least-load"],"pick":"best"}}}},
        "sessions":{{"sticky":{{
            "sticky_header":"{STICKY_HEADER}",
            "assignment":"delegate",
            "recovery":"original",
            "inflight_cap":65535
        }}}},
        "bindings":[{{"match":{{"model":"*"}},"profile":"p","sessions":"sticky"}}]}}"#
    );
    let doc: PolicySpec = serde_json::from_str(&text).expect("valid spec");
    let engine = hosted(engine_of(&doc));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let primary = pin_session(engine, &members, "sess-failover");
    let primary_idx = list
        .iter()
        .position(|w| worker_id(w.as_ref()) == primary)
        .expect("primary idx");

    // Take primary down briefly to establish a failover pin, then restore primary.
    list[primary_idx].set_status(WorkerStatus::NotReady);
    let failover = pin_session(engine, &members, "sess-failover");
    assert_ne!(failover, primary);
    list[primary_idx].set_status(WorkerStatus::Ready);

    // Load failover heavily so scoring alone would pick a third worker; refusal of primary
    // must still reach the failover pin through the full pass.
    let failover_idx = list
        .iter()
        .position(|w| worker_id(w.as_ref()) == failover)
        .expect("failover idx");
    for _ in 0..10 {
        list[failover_idx].increment_load();
    }
    let refuse_primary = |w: &dyn Worker| worker_id(w) != primary;
    let headers = [(STICKY_HEADER, "sess-failover")];
    let req = PlaceRequest {
        headers: &headers,
        admits: Some(&refuse_primary),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placed = engine.place(&req).expect("failover placement").id();
    assert_eq!(
        placed, failover,
        "must follow failover pin when primary refused"
    );
}

#[test]
fn demands_and_taken_by_none_preserved_with_sticky_sessions() {
    let doc = sticky_spec(
        r#"{"filter":["healthy","not-tried"],"score":["least-load"],"pick":"best"}"#,
        false,
        u16::MAX,
    );
    let engine = hosted(engine_of(&doc));
    let list = pool(4);
    let members = PublishedList::with_facts(Arc::clone(&list), |_| {
        let mut facts = FixedFacts::default();
        facts.demands.runtime = 1;
        facts
    });
    let pinned = pin_session(engine, &members, "sess-demand");

    // All workers meet demand 1 -> sticky hit checks admits once.
    let checks = Cell::new(0usize);
    let all_ok = |_: &dyn Worker| {
        checks.set(checks.get() + 1);
        true
    };
    let headers = [(STICKY_HEADER, "sess-demand")];
    let req_met = PlaceRequest {
        headers: &headers,
        admits: Some(&all_ok),
        demands: Demands {
            runtime: 1,
            ..Demands::default()
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    assert_eq!(engine.place(&req_met).expect("placed").id(), pinned);
    assert_eq!(checks.get(), 1);

    // No worker meets demand 2 + admits rejects all -> taken_by_none sheds under `wires`.
    let nobody = |_: &dyn Worker| false;
    let req_unmet = PlaceRequest {
        headers: &headers,
        admits: Some(&nobody),
        demands: Demands {
            runtime: 2,
            ..Demands::default()
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "wires",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&req_unmet).err(), Some(shed));
}

#[test]
fn rate_limits_are_charged_once_and_never_bypassed_with_sticky_sessions() {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
        "view":{{"headers":["{STICKY_HEADER}"]}},
        "profiles":{{"p":{{"filter":["healthy","not-tried"],"score":["least-load"],"pick":"best"}}}},
        "sessions":{{"sticky":{{"sticky_header":"{STICKY_HEADER}","assignment":"delegate","inflight_cap":65535}}}},
        "admissions":{{"lim":{{"rate_limits":[{{"by":"admission","requests_per_minute":2,"mode":"enforce"}}]}}}},
        "bindings":[{{"match":{{"model":"*"}},"profile":"p","sessions":"sticky","admission":"lim"}}]}}"#
    );
    let doc: PolicySpec = serde_json::from_str(&text).expect("valid rate-limit spec");
    let engine = hosted(engine_of(&doc));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let headers = [(STICKY_HEADER, "sess-rl")];

    // All-refusing admits must shed under `admits` without spending the rate limit.
    let nobody = |_: &dyn Worker| false;
    let req_none = PlaceRequest {
        headers: &headers,
        admits: Some(&nobody),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    assert!(matches!(
        engine.place(&req_none),
        Err(Unplaced::Shed {
            emptied_by: "admits",
            ..
        })
    ));

    // Request 1 (miss): spends 1 of 2 and pins the session.
    let allow = |_: &dyn Worker| true;
    let req = PlaceRequest {
        headers: &headers,
        admits: Some(&allow),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let mut first = engine.place(&req).expect("first allowed");
    let pinned = first.id();
    first.sent(Side::Single);

    // Request 2 (sticky hit): spends 2 of 2 and follows the pin.
    let second = engine.place(&req).expect("second allowed");
    assert_eq!(second.id(), pinned);

    // Request 3 (sticky hit, limit exhausted): must shed under rate limit, not bypass it.
    let third = engine.place(&req);
    assert!(
        matches!(
            third,
            Err(Unplaced::Shed {
                emptied_by: ADMISSION_LIMIT,
                ..
            })
        ),
        "expected rate-limit shed, got {third:?}"
    );
}

#[test]
fn admits_panic_propagates_and_releases_lease_on_sticky_hit() {
    // 1. Panic in `walk` (profile without prompt holders).
    {
        let heard = Heard::default();
        let spy_heard = Arc::clone(&heard);
        let mut stages = StageRegistry::builtin();
        stages
            .scorer("lease-spy", move || {
                Box::new(LeaseSpy(Arc::clone(&spy_heard)))
            })
            .expect("register spy");
        let doc = sticky_spec(
            r#"{"filter":["healthy","not-tried"],"score":["lease-spy"],"pick":"best"}"#,
            true,
            u16::MAX,
        );
        let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid spec");
        let engine = hosted(InProcess::new(spec));
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let pinned = pin_session(engine, &members, "sess-panic-walk");
        heard.lock().clear();
        let faults_before = engine.faults();

        let boom = |_: &dyn Worker| -> bool { panic!("walk-admits-boom") };
        let headers = [(STICKY_HEADER, "sess-panic-walk")];
        let req = PlaceRequest {
            headers: &headers,
            admits: Some(&boom),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let caught = catch_unwind(AssertUnwindSafe(|| engine.place(&req)));
        let msg = caught
            .expect_err("panic must propagate")
            .downcast_ref::<&str>()
            .copied();
        assert_eq!(msg, Some("walk-admits-boom"));
        assert_eq!(engine.faults(), faults_before, "no engine fault counted");
        let events = heard.lock().clone();
        assert_eq!(
            events,
            vec![
                ("issued".into(), pinned),
                ("released:CommitFailed".into(), pinned),
            ]
        );
    }

    // 2. Panic inside `sends_to` (`overlap::decide_behind` on cache_aware with prompt entry).
    {
        let mut doc = PolicySpec::preset("cache_aware").expect("preset");
        doc.generation = 1;
        doc.view.headers.push(MANUAL_SESSION_HEADER.into());
        let rule: SessionsSpec = serde_json::from_str(&format!(
            r#"{{"sticky_header":"{MANUAL_SESSION_HEADER}","assignment":"delegate","rule_placed":"told","inflight_cap":65535}}"#
        ))
        .expect("valid session spec");
        doc.sessions.insert("sticky".into(), rule);
        doc.bindings[0].sessions = Some(serde_json::from_str(r#""sticky""#).expect("session ref"));
        let spec = AppliedSpec::validate(&doc).expect("valid spec");
        let (engine, _tree) = lending(spec);
        let engine = hosted(engine);
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let tokens: Vec<u32> = (0..1_600).collect();
        let entry = Entry::of(&tokens);
        let headers = [(MANUAL_SESSION_HEADER, "sess-panic-sends")];
        let mut first_req = stating(&members, &entry, None);
        first_req.headers = &headers;
        let mut first = engine.place(&first_req).expect("first");
        first.sent(Side::Single);

        let faults_before = engine.faults();
        let boom = |_: &dyn Worker| -> bool { panic!("sends-to-admits-boom") };
        let mut req = stating(&members, &entry, Some(&boom));
        req.headers = &headers;
        let caught = catch_unwind(AssertUnwindSafe(|| engine.place(&req)));
        let msg = caught
            .expect_err("panic must propagate")
            .downcast_ref::<&str>()
            .copied();
        assert_eq!(msg, Some("sends-to-admits-boom"));
        assert_eq!(engine.faults(), faults_before, "no engine fault counted");
    }
}

#[test]
fn refused_pin_preserves_three_held_asks_budget() {
    let doc = sticky_spec(
        r#"{"filter":["healthy","not-tried"],"score":["least-load"],"pick":"best"}"#,
        false,
        u16::MAX,
    );
    let engine = hosted(engine_of(&doc));
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let pinned = pin_session(engine, &members, "sess-budget");

    // Reject the pin always; accept every other worker during `hold_ahead`, then refuse
    // the first 8 workers (2 full held asks of 4 targets) during `walk` so placement needs
    // the 3rd held ask.
    let held_seen = RefCell::new(std::collections::HashSet::new());
    let walk_refusals = Cell::new(0usize);
    let rule = |w: &dyn Worker| {
        let id = worker_id(w);
        if id == pinned {
            return false;
        }
        if held_seen.borrow_mut().insert(id) {
            return true;
        }
        let n = walk_refusals.get();
        if n < 8 {
            walk_refusals.set(n + 1);
            return false;
        }
        true
    };
    let headers = [(STICKY_HEADER, "sess-budget")];
    let req = PlaceRequest {
        headers: &headers,
        admits: Some(&rule),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placed = engine
        .place(&req)
        .expect("all three held asks must remain after a refused pin");
    assert_ne!(placed.id(), pinned);
    assert_eq!(walk_refusals.get(), 8);
}

#[test]
fn keyless_and_non_session_ruled_requests_skip_extra_making() {
    struct CountingHeaders<'a> {
        entries: &'a [(&'a str, &'a str)],
        tracked: &'a str,
        reads: Cell<usize>,
    }

    impl HeaderRead for CountingHeaders<'_> {
        fn header(&self, name: &str) -> Option<&[u8]> {
            if name == self.tracked {
                self.reads.set(self.reads.get() + 1);
            }
            self.entries
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| v.as_bytes())
        }
    }

    // 1. Keyless ruled request while another session is pinned builds the request once.
    {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"headers":["{STICKY_HEADER}","x-other"]}},
            "profiles":{{"p":{{"filter":["healthy","not-tried"],"score":["least-load"],"pick":"best"}}}},
            "sessions":{{"sticky":{{"sticky_header":"{STICKY_HEADER}","assignment":"delegate","inflight_cap":65535}}}},
            "bindings":[{{"match":{{"model":"*"}},"profile":"p","sessions":"sticky"}}]}}"#
        );
        let doc: PolicySpec = serde_json::from_str(&text).expect("valid spec");
        let engine = hosted(engine_of(&doc));
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let _ = pin_session(engine, &members, "other-sess");

        let headers = CountingHeaders {
            entries: &[("x-other", "val")],
            tracked: "x-other",
            reads: Cell::new(0),
        };
        let allow = |_: &dyn Worker| true;
        let req = PlaceRequest {
            headers: &headers,
            admits: Some(&allow),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let _ = engine.place(&req).expect("keyless ruled placement");
        assert_eq!(
            headers.reads.get(),
            1,
            "keyless ruled request must not build a Request twice"
        );
    }

    // 2. Ruled request whose binding has no sessions rule skips extra making even with a live pin
    //    and a request routing key from view.routing_key.
    {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"headers":["{STICKY_HEADER}","x-other"],
                     "routing_key":{{"sources":[{{"header":"{STICKY_HEADER}"}}]}}}},
            "profiles":{{"p":{{"filter":["healthy","not-tried"],"score":["least-load"],"pick":"best"}}}},
            "sessions":{{"sticky":{{"assignment":"delegate","inflight_cap":65535}}}},
            "bindings":[
              {{"match":{{"model":"sticky-model"}},"profile":"p","sessions":"sticky"}},
              {{"match":{{"model":"*"}},"profile":"p"}}
            ]}}"#
        );
        let doc: PolicySpec = serde_json::from_str(&text).expect("valid spec");
        let engine = hosted(engine_of(&doc));
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let pin_headers = [(STICKY_HEADER, "pinned-elsewhere")];
        let mut init = PlaceRequest::of("sticky-model", WorkerLists::Single(members.lent()));
        init.headers = &pin_headers;
        let mut first = engine.place(&init).expect("seed pin on sticky-model");
        first.sent(Side::Single);
        first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));

        let headers = CountingHeaders {
            entries: &[(STICKY_HEADER, "pinned-elsewhere"), ("x-other", "val")],
            tracked: "x-other",
            reads: Cell::new(0),
        };
        let allow = |_: &dyn Worker| true;
        let req = PlaceRequest {
            headers: &headers,
            admits: Some(&allow),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let _ = engine.place(&req).expect("non-session binding placement");
        assert_eq!(
            headers.reads.get(),
            1,
            "binding without sessions rule must not build a Request twice"
        );
    }
}
