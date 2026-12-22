use smg_worker::test_support::ready_worker;

use super::*;

const MODEL: &str = "model-a";

fn worker(at: usize) -> Arc<dyn Worker> {
    ready_worker(&format!("http://worker-{at}:8000"), MODEL)
}

#[test]
fn an_answer_of_the_hosts_own_pick_keeps_nothing() {
    let picked = worker(0);
    let placed = Placed::from(Arc::clone(&picked));
    assert!(Arc::ptr_eq(placed.worker(), &picked));
    assert_eq!(placed.url(), "http://worker-0:8000");
    assert!(!placed.tells_end());
    assert!(!placed.owed_behind_prefill());
    assert!(!placed.keeps_side());
    assert_eq!(placed.stated(), Stated::nothing());

    let guard = placed.guard_keeping_end(Some("key"));
    assert!(guard.counts(&picked));
    assert!(guard.kept().is_none());
    assert_eq!(picked.load(), 1);
    let end = RequestEnd::of(&guard);
    assert!(end.is_empty());
    end.report(500, || panic!("an empty handle asks nothing"));
    end.report_with(|| panic!("an empty handle reads nothing"));
    placed.ended(500, || panic!("the host's own pick tells no end"));
    let asked = placed.end_of(|| panic!("the host's own pick asks for no end"));
    assert!(asked.is_empty());
    assert!(RequestEnd::kept_by_replica_of(&guard).kept().is_none());

    let (worker, unsent, _) = placed.unsent();
    assert!(Arc::ptr_eq(&worker, &picked));
    assert!(unsent.is_none());
    drop(guard);
    assert_eq!(picked.load(), 0);
}

#[test]
fn a_decode_of_the_hosts_own_pick_is_asked_nothing_again() {
    let picked = worker(0);
    let placed = Placed::from(Arc::clone(&picked));
    let ahead = placed.ahead(None);
    assert_eq!(picked.load(), 1);
    let (moved, ahead) = placed.decode_again(ahead, |_, _, _| panic!("no side to ask on"));
    assert!(moved.is_none());
    let sent = placed.sent(ahead);
    assert!(sent.counts(&picked));
    assert!(sent.kept().is_none());
    assert_eq!(picked.load(), 1);
    assert!(Arc::ptr_eq(&placed.into_guarded_worker(), &picked));
}

#[test]
fn the_records_a_host_builds_are_made_by_their_calls() {
    assert_eq!(Stated::of_limit(Some(64)).max_output_tokens, 64);
    assert_eq!(Stated::of_limit(None), Stated::nothing());
    let (prefill, decode) = (worker(0), worker(1));
    let runtime = prefill.metadata().spec.runtime_type;
    let pair = PlacedPair::of(
        Placed::from(Arc::clone(&prefill)),
        Placed::from(Arc::clone(&decode)),
        runtime,
    );
    assert!(Arc::ptr_eq(pair.prefill.worker(), &prefill));
    assert!(Arc::ptr_eq(pair.decode.worker(), &decode));
    assert_eq!(pair.runtime, runtime);
}

#[test]
fn an_answer_that_states_keeps_no_side() {
    let stated = Stated::of_limit(Some(64));
    let placed = Placed::stating(worker(0), None, stated);
    assert!(placed.owed_behind_prefill());
    assert!(!placed.keeps_side());
    assert_eq!(placed.stated(), stated);
    assert!(placed.guard(Some("key")).kept().is_none());

    let plain = Placed::stating(worker(1), None, Stated::nothing());
    assert!(!plain.owed_behind_prefill());
}

#[test]
fn a_callers_facts_ride_with_the_limit_a_request_states() {
    let caller = Stated::nothing().of_caller(7, -1);
    assert_eq!(
        (caller.tenant, caller.priority, caller.max_output_tokens),
        (7, -1, 0)
    );
    let both = caller.limited(Some(64));
    assert_eq!(
        (both.tenant, both.priority, both.max_output_tokens),
        (7, -1, 64)
    );
    assert_eq!(both.limited(None), both);
    assert_eq!(Stated::of_limit(Some(64)).of_caller(7, -1), both);
}

#[test]
fn an_answer_that_was_issued_no_id_keeps_its_size() {
    assert_eq!(size_of::<Named>(), size_of::<Option<Box<str>>>());
    assert_eq!(size_of::<Placed>(), size_of::<(Arc<dyn Worker>, usize)>());
}

/// The engine never names an empty key, but `Named` must distinguish it from `None`.
#[test]
fn an_issued_id_leaves_an_answers_routing_value_as_it_stood() {
    let issued = IssuedId {
        id: *b"0123456789abcdef0123456789abcdef",
        under: "x-session-id".into(),
    };
    for key in [None, Some("conv-1"), Some("")] {
        let mut named = Named::of(key);
        assert_eq!(named.key(), key);
        assert!(named.issued().is_none(), "{key:?}");
        named.issue(issued.clone());
        assert_eq!(named.key(), key, "behind the issue");
        let kept = named.issued().expect("the issued id");
        assert_eq!((&kept.id, &*kept.under), (&issued.id, "x-session-id"));
    }
}

/// The host's token count uses the same zero for an unstated body size and an explicit zero.
#[test]
fn a_bodys_own_size_rides_with_the_limit_and_the_caller_a_request_states() {
    let caller = Stated::of_limit(Some(64)).of_caller(7, -1);
    assert_eq!(caller.body_tokens, 0);
    let whole = caller.sized(48);
    assert_eq!(whole.body_tokens, 48);
    assert_eq!(
        (whole.tenant, whole.priority, whole.max_output_tokens),
        (7, -1, 64)
    );
    assert_eq!(whole.sized(0), caller);
    assert_eq!(Stated::nothing().sized(u32::MAX).body_tokens, u32::MAX);
}

mod kept_send {
    use std::{
        future::Future,
        panic::{catch_unwind, AssertUnwindSafe},
        pin::pin,
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        },
        task::{Context, Poll, Wake, Waker},
        thread,
        time::Instant,
    };

    use serde_json::json;
    use smg_worker::{
        identity::basic::Worker,
        test_support::{ready_worker, without_runtime_state},
    };

    use super::*;
    use crate::{
        document::{AppliedSpec, PolicySpec},
        engine::{
            decision::Targets,
            framework::{Picker, TieBand},
            records::worker_id,
            view::{Candidate, RequestFacts},
            IssuedSession, PairAdmission, PairLists, PartnerClasses, PlaceRequest, PublishedList,
            Ticket, Turn, Unplaced, WorkerLists,
        },
        stages::{pickers::push_drawn, Lifecycle, StageRegistry},
        tracking::{
            placement::{Encoders, Unleased},
            rank_credit::SendSize,
            EventKind, EventSet, Lease, ReleaseReason, Side,
        },
    };

    #[derive(Debug)]
    struct Open;

    impl PairAdmission for Open {
        fn has_capacity(&self, _: usize) -> bool {
            true
        }

        fn has_room(&self, _: usize) -> bool {
            true
        }
    }

    struct RecordingWake(AtomicBool);

    impl Wake for RecordingWake {
        fn wake(self: Arc<Self>) {
            self.0.store(true, Ordering::SeqCst);
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    fn recording_waker() -> (Arc<RecordingWake>, Waker) {
        let wake = Arc::new(RecordingWake(AtomicBool::new(false)));
        let waker = Waker::from(Arc::clone(&wake));
        (wake, waker)
    }

    fn catalog() -> StageRegistry {
        StageRegistry::builtin()
            .holding_requests()
            .counting_worker_load()
    }

    fn validated(document: &PolicySpec) -> AppliedSpec {
        AppliedSpec::validate_in(document, &catalog(), &[]).expect("document validates")
    }

    fn hosted(document: &PolicySpec) -> &'static InProcess {
        Box::leak(Box::new(InProcess::new(validated(document))))
    }

    fn least_cost_sent_spec() -> PolicySpec {
        serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "p": {
                    "filter": ["healthy"],
                    "score": [{
                        "least-cost": {
                            "terms": { "sent.requests": 1 },
                            "unreported": "missing-as-zero"
                        }
                    }],
                    "pick": "best"
                }
            },
            "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
        }))
        .expect("least-cost sent.requests spec")
    }

    fn power_of_two_spec() -> PolicySpec {
        let mut spec = PolicySpec::preset("power_of_two").expect("preset");
        spec.generation = 1;
        spec
    }

    fn sent_requests_limit_spec() -> PolicySpec {
        let mut spec = power_of_two_spec();
        let mut doc = serde_json::to_value(&spec).expect("spec serializes");
        doc["admissions"] = json!({
            "gated": {
                "load_limits": {
                    "single": [{
                        "limit": 4,
                        "metrics": [{ "name": "sent.requests" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                }
            }
        });
        doc["bindings"] = json!([
            { "match": { "model": "plain" }, "profile": "power_of_two" },
            { "match": { "model": "gated" }, "profile": "power_of_two", "admission": "gated" }
        ]);
        spec = serde_json::from_value(doc).expect("sent.requests load-limit spec");
        spec
    }

    fn candidate_in_flight_limit_spec(generation: u64, limit: u32) -> PolicySpec {
        serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": generation,
            "profiles": {
                "p": { "filter": ["healthy"], "pick": "random" }
            },
            "admissions": {
                "batch": {
                    "load_limits": {
                        "single": [{
                            "limit": limit,
                            "metrics": [{ "name": "candidate.in_flight" }]
                        }]
                    },
                    "scheduler": {
                        "mode": "enforce",
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                    }
                }
            },
            "bindings": [
                { "match": { "model": "*" }, "profile": "p", "admission": "batch" }
            ]
        }))
        .expect("candidate.in_flight spec")
    }

    fn single_pool(workers: Vec<Arc<dyn Worker>>) -> PublishedList {
        PublishedList::new(Arc::from(workers))
    }

    fn req<'a>(
        model: &'a str,
        members: &'a PublishedList,
        ticket: Option<Ticket>,
    ) -> PlaceRequest<'a> {
        let mut r = PlaceRequest::of(model, WorkerLists::Single(members.lent()));
        r.priority = -100;
        r.ticket = ticket;
        r
    }

    fn sends_for(engine: &InProcess, w: &dyn Worker) -> u32 {
        let row = Candidate {
            id: worker_id(w),
            ..Candidate::default()
        };
        let pass = engine.standing_spec().engine().sent_credits[0].pass(&RequestFacts::default());
        pass.of(&row).requests
    }

    fn ended_for(engine: &InProcess, w: &dyn Worker) -> (i64, i64) {
        let key = (worker_id(w), 0);
        let tally = engine.standing_spec().engine().sent_credits[0]
            .credits()
            .tally
            .load();
        tally.get(&key).map_or((0, 0), |row| row.ended_so_far())
    }

    #[tokio::test]
    async fn a_kept_send_extra_guard_wakes_candidate_in_flight_waiters_after_reload() {
        let engine = hosted(&power_of_two_spec());
        let raw = ready_worker("http://w-extra:8000", MODEL);
        let custom = without_runtime_state(raw);
        let members = single_pool(vec![Arc::clone(&custom)]);

        let placement = engine
            .place(&req(MODEL, &members, None))
            .expect("gen1 power_of_two places");
        let placed = Placed::try_from(placement).expect("single");
        assert!(matches!(placed.engine.as_deref(), Some(Kept::Send(_))));

        engine
            .apply(validated(&candidate_in_flight_limit_spec(2, 1)))
            .expect("gen2 candidate.in_flight applies");

        let g1 = placed.guard(None);
        let g2 = placed.guard(None);
        assert_eq!(custom.load(), 2);

        let Err(Unplaced::Held(ticket)) = engine.place(&req(MODEL, &members, None)) else {
            panic!("gen2 arrival must wait at load 2/1");
        };
        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        drop(g1);
        assert_eq!(custom.load(), 1);
        assert!(turn.as_mut().poll(&mut cx).is_pending());
        woke.0.store(false, Ordering::SeqCst);

        drop(g2);
        assert_eq!(custom.load(), 0);
        assert!(
            woke.0.load(Ordering::SeqCst),
            "dropping extra guard on Kept::Send after reload to candidate.in_flight must wake waiter"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        drop(
            engine
                .place(&req(MODEL, &members, Some(ticket)))
                .expect("woken ticket places"),
        );
    }

    #[tokio::test]
    async fn a_kept_send_ahead_guard_wakes_candidate_in_flight_waiters_after_reload() {
        let engine = hosted(&power_of_two_spec());
        let raw = ready_worker("http://w-ahead:8000", MODEL);
        let custom = without_runtime_state(raw);
        let members = single_pool(vec![Arc::clone(&custom)]);

        let placement = engine
            .place(&req(MODEL, &members, None))
            .expect("gen1 power_of_two places");
        let placed = Placed::try_from(placement).expect("single");
        assert!(matches!(placed.engine.as_deref(), Some(Kept::Send(_))));

        engine
            .apply(validated(&candidate_in_flight_limit_spec(2, 1)))
            .expect("gen2 candidate.in_flight applies");

        let ahead = placed.ahead(None);
        assert_eq!(custom.load(), 1);

        let Err(Unplaced::Held(ticket)) = engine.place(&req(MODEL, &members, None)) else {
            panic!("gen2 arrival must wait at load 1/1 behind ahead guard");
        };
        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());
        woke.0.store(false, Ordering::SeqCst);

        drop(ahead);
        assert_eq!(custom.load(), 0);
        assert!(
            woke.0.load(Ordering::SeqCst),
            "dropping unsent ahead guard on Kept::Send after reload to candidate.in_flight must wake waiter"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        drop(
            engine
                .place(&req(MODEL, &members, Some(ticket)))
                .expect("woken ticket places"),
        );
    }

    #[tokio::test]
    async fn issuing_after_sending_a_kept_send_preserves_in_flight_target_for_extra_guards() {
        let engine = hosted(&power_of_two_spec());
        let raw = ready_worker("http://w-issued-extra:8000", MODEL);
        let custom = without_runtime_state(raw);
        let members = single_pool(vec![Arc::clone(&custom)]);

        let placement = engine
            .place(&req(MODEL, &members, None))
            .expect("gen1 power_of_two places");
        let placed = Placed::try_from(placement).expect("single");
        assert!(matches!(placed.engine.as_deref(), Some(Kept::Send(_))));

        let g1 = placed.guard(None);
        let mut headers = http::HeaderMap::new();
        headers.insert("x-request-id", http::HeaderValue::from_static("req-1"));
        let issued = IssuedSession::over(&headers, "x-request-id");
        assert!(issued.asked("x-session-id").is_some());
        let placed = placed.issuing(&issued);
        assert!(placed.issued_session().is_some());

        engine
            .apply(validated(&candidate_in_flight_limit_spec(2, 1)))
            .expect("gen2 candidate.in_flight applies");

        let g2 = placed.guard(None);
        assert_eq!(custom.load(), 2);

        let Err(Unplaced::Held(ticket)) = engine.place(&req(MODEL, &members, None)) else {
            panic!("gen2 arrival must wait at load 2/1");
        };
        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        drop(g1);
        assert_eq!(custom.load(), 1);
        assert!(turn.as_mut().poll(&mut cx).is_pending());
        woke.0.store(false, Ordering::SeqCst);

        drop(g2);
        assert_eq!(custom.load(), 0);
        assert!(
            woke.0.load(Ordering::SeqCst),
            "extra guard after issuing() on sent Kept::Send must still wake candidate.in_flight waiter"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        drop(
            engine
                .place(&req(MODEL, &members, Some(ticket)))
                .expect("woken ticket places"),
        );
    }

    #[tokio::test]
    async fn issuing_after_sending_a_kept_send_wakes_candidate_in_flight_waiter_when_first_guard_drops_last(
    ) {
        let engine = hosted(&power_of_two_spec());
        let raw = ready_worker("http://w-issued-g1-last:8000", MODEL);
        let custom = without_runtime_state(raw);
        let members = single_pool(vec![Arc::clone(&custom)]);

        let placement = engine
            .place(&req(MODEL, &members, None))
            .expect("gen1 power_of_two places");
        let placed = Placed::try_from(placement).expect("single");
        assert!(matches!(placed.engine.as_deref(), Some(Kept::Send(_))));

        let g1 = placed.guard(None);
        let mut headers = http::HeaderMap::new();
        headers.insert(
            "x-request-id",
            http::HeaderValue::from_static("req-g1-last"),
        );
        let issued = IssuedSession::over(&headers, "x-request-id");
        assert!(issued.asked("x-session-id").is_some());
        let placed = placed.issuing(&issued);
        assert!(placed.issued_session().is_some());

        engine
            .apply(validated(&candidate_in_flight_limit_spec(2, 1)))
            .expect("gen2 candidate.in_flight applies");

        let g2 = placed.guard(None);
        assert_eq!(custom.load(), 2);

        let Err(Unplaced::Held(ticket)) = engine.place(&req(MODEL, &members, None)) else {
            panic!("gen2 arrival must wait at load 2/1");
        };
        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        drop(g2);
        assert_eq!(custom.load(), 1);
        assert!(turn.as_mut().poll(&mut cx).is_pending());
        woke.0.store(false, Ordering::SeqCst);

        drop(g1);
        assert_eq!(custom.load(), 0);
        assert!(
            woke.0.load(Ordering::SeqCst),
            "pre-reload g1 dropping last after issuing() must wake candidate.in_flight waiter"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        drop(
            engine
                .place(&req(MODEL, &members, Some(ticket)))
                .expect("woken ticket places"),
        );
    }

    #[tokio::test]
    async fn a_kept_send_first_guard_before_reload_wakes_candidate_in_flight_waiter() {
        let engine = hosted(&power_of_two_spec());
        let custom = without_runtime_state(ready_worker("http://w-pre-g1:8000", MODEL));
        let members = single_pool(vec![Arc::clone(&custom)]);

        let placed = Placed::try_from(engine.place(&req(MODEL, &members, None)).expect("places"))
            .expect("single");
        assert!(matches!(placed.engine.as_deref(), Some(Kept::Send(_))));
        let g1 = placed.guard(None);
        assert_eq!(custom.load(), 1);

        engine
            .apply(validated(&candidate_in_flight_limit_spec(2, 1)))
            .expect("gen2 candidate.in_flight applies");

        let Err(Unplaced::Held(ticket)) = engine.place(&req(MODEL, &members, None)) else {
            panic!("gen2 arrival must wait at load 1/1");
        };
        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());
        woke.0.store(false, Ordering::SeqCst);

        drop(g1);
        assert_eq!(custom.load(), 0);
        assert!(
            woke.0.load(Ordering::SeqCst),
            "pre-reload first guard on unobservable worker must wake candidate.in_flight waiter"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        drop(
            engine
                .place(&req(MODEL, &members, Some(ticket)))
                .expect("woken ticket places"),
        );

        let engine_obs = hosted(&least_cost_sent_spec());
        let obs = ready_worker("http://w-pre-obs:8000", MODEL);
        let obs_members = single_pool(vec![Arc::clone(&obs)]);
        let placed_obs = Placed::try_from(
            engine_obs
                .place(&req(MODEL, &obs_members, None))
                .expect("places"),
        )
        .expect("single");
        let g_obs = placed_obs.guard(None);
        assert!(g_obs.kept().is_none(), "BasicWorker keeps a bare guard");
        assert!(RequestEnd::of(&g_obs).is_empty());
        assert!(placed_obs
            .end_of(|| panic!("non-least-load Kept::Send end_of must not invoke ask"))
            .is_empty());
        engine_obs
            .apply(validated(&candidate_in_flight_limit_spec(2, 1)))
            .expect("gen2 applies");
        let Err(Unplaced::Held(obs_ticket)) = engine_obs.place(&req(MODEL, &obs_members, None))
        else {
            panic!("gen2 arrival must wait at load 1/1");
        };
        let mut obs_turn = pin!(engine_obs.turn(obs_ticket));
        let (obs_woke, obs_waker) = recording_waker();
        let mut obs_cx = Context::from_waker(&obs_waker);
        assert!(obs_turn.as_mut().poll(&mut obs_cx).is_pending());
        obs_woke.0.store(false, Ordering::SeqCst);
        drop(g_obs);
        assert!(obs_woke.0.load(Ordering::SeqCst));
        assert_eq!(obs_turn.as_mut().poll(&mut obs_cx), Poll::Ready(Turn::Now));
        drop(
            engine_obs
                .place(&req(MODEL, &obs_members, Some(obs_ticket)))
                .expect("woken ticket places"),
        );
    }

    #[tokio::test]
    async fn a_kept_send_extra_guard_before_reload_wakes_candidate_in_flight_waiter() {
        let engine = hosted(&power_of_two_spec());
        let custom = without_runtime_state(ready_worker("http://w-pre-extra:8000", MODEL));
        let members = single_pool(vec![Arc::clone(&custom)]);

        let placed = Placed::try_from(engine.place(&req(MODEL, &members, None)).expect("places"))
            .expect("single");
        assert!(matches!(placed.engine.as_deref(), Some(Kept::Send(_))));
        let g1 = placed.guard(None);
        let g2 = placed.guard(None);
        assert_eq!(custom.load(), 2);

        engine
            .apply(validated(&candidate_in_flight_limit_spec(2, 1)))
            .expect("gen2 candidate.in_flight applies");

        let Err(Unplaced::Held(ticket)) = engine.place(&req(MODEL, &members, None)) else {
            panic!("gen2 arrival must wait at load 2/1");
        };
        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        drop(g1);
        assert_eq!(custom.load(), 1);
        assert!(turn.as_mut().poll(&mut cx).is_pending());
        woke.0.store(false, Ordering::SeqCst);

        drop(g2);
        assert_eq!(custom.load(), 0);
        assert!(
            woke.0.load(Ordering::SeqCst),
            "pre-reload extra guard on unobservable worker must wake candidate.in_flight waiter"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        drop(
            engine
                .place(&req(MODEL, &members, Some(ticket)))
                .expect("woken ticket places"),
        );
    }

    #[tokio::test]
    async fn a_kept_send_ahead_guard_before_reload_wakes_candidate_in_flight_waiter() {
        let engine = hosted(&power_of_two_spec());
        let custom = without_runtime_state(ready_worker("http://w-pre-ahead:8000", MODEL));
        let members = single_pool(vec![Arc::clone(&custom)]);

        let placed = Placed::try_from(engine.place(&req(MODEL, &members, None)).expect("places"))
            .expect("single");
        assert!(matches!(placed.engine.as_deref(), Some(Kept::Send(_))));
        let ahead = placed.ahead(None);
        assert_eq!(custom.load(), 1);

        engine
            .apply(validated(&candidate_in_flight_limit_spec(2, 1)))
            .expect("gen2 candidate.in_flight applies");

        let Err(Unplaced::Held(ticket)) = engine.place(&req(MODEL, &members, None)) else {
            panic!("gen2 arrival must wait at load 1/1 behind pre-reload ahead guard");
        };
        let mut turn = pin!(engine.turn(ticket));
        let (woke, waker) = recording_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(turn.as_mut().poll(&mut cx).is_pending());
        woke.0.store(false, Ordering::SeqCst);

        drop(ahead);
        assert_eq!(custom.load(), 0);
        assert!(
            woke.0.load(Ordering::SeqCst),
            "pre-reload ahead guard on unobservable worker must wake candidate.in_flight waiter"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        drop(
            engine
                .place(&req(MODEL, &members, Some(ticket)))
                .expect("woken ticket places"),
        );
    }

    #[test]
    fn a_paired_placement_keeps_its_booked_decode_when_passed_to_single_conversion() {
        #[derive(Debug)]
        struct RecordRelease(Arc<Mutex<Vec<(Side, ReleaseReason)>>>);

        impl Lifecycle for RecordRelease {
            fn hears(&self) -> EventSet {
                EventSet::of([EventKind::Released])
            }

            fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
                self.0.lock().push((lease.side, reason));
            }
        }

        impl Picker for RecordRelease {
            fn name(&self) -> &'static str {
                "record-release"
            }

            fn pick(
                &self,
                _: &RequestFacts<'_>,
                candidates: &[Candidate],
                kept: &[u32],
                _: &[f32],
                _: TieBand,
                out: &mut Targets,
            ) {
                push_drawn(candidates, kept, out);
            }
        }

        let released = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&released);
        let mut stages = catalog();
        stages
            .picker("record-release", move || {
                Box::new(RecordRelease(Arc::clone(&recorded)))
            })
            .expect("free stage name");

        let mut spec = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        spec.generation = 1;
        spec.profiles
            .get_mut("decode")
            .expect("decode profile")
            .pick = "record-release".into();
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(
            AppliedSpec::validate_in(&spec, &stages, &[]).expect("pair spec validates"),
        )));

        let prefill = ready_worker("http://p-pair:8000", MODEL);
        let decode = ready_worker("http://d-pair:8000", MODEL);
        let prefill_list = single_pool(vec![Arc::clone(&prefill)]);
        let decode_list = single_pool(vec![Arc::clone(&decode)]);
        let classes = PartnerClasses::number(1, [&[0][..]]);
        let request = PlaceRequest::of(
            MODEL,
            WorkerLists::Pair(PairLists {
                prefill: prefill_list.lent(),
                decode: decode_list.lent(),
                classes: &classes,
                admission: &Open,
                prefill_places: None,
                decode_places: None,
                prefill_stalled: &[],
                prefill_held: &[],
                decode_stalled: &[],
                decode_held: &[],
            }),
        );

        let p1 = engine.place(&request).expect("first pair places");
        assert!(p1.decode.is_some());
        assert!(p1.leased());
        let Err(returned) = Placed::try_from(p1) else {
            panic!("Placed::try_from must reject a paired placement");
        };
        assert_eq!(
            *released.lock(),
            Vec::<(Side, ReleaseReason)>::new(),
            "single conversion must not release a paired placement's decode as abandoned"
        );
        let pair = PlacedPair::by_engine(returned, Stated::nothing()).expect("pair stays intact");
        assert!(pair.prefill.keeps_side() && pair.decode.keeps_side());
        drop((pair.prefill.guard(None), pair.decode.guard(None)));
        assert_eq!(*released.lock(), Vec::<(Side, ReleaseReason)>::new());

        let mut unleased_spec =
            PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        unleased_spec.generation = 1;
        let unleased_engine = hosted(&unleased_spec);
        let p_unleased = unleased_engine.place(&request).expect("unleased pair");
        assert!(p_unleased.decode.is_some() && !p_unleased.owes_events());
        let Err(returned) = Placed::try_from(p_unleased) else {
            panic!("Placed::try_from must reject an unleased paired placement");
        };
        assert!(PlacedPair::by_engine(returned, Stated::nothing()).is_some());
    }

    #[test]
    fn unleased_end_at_zero_issued_micros_matches_send_owed_end_said() {
        let engine_side = hosted(&sent_requests_limit_spec());
        let engine_fast = hosted(&sent_requests_limit_spec());
        let w = ready_worker("http://w-zero-micros:8000", "plain");
        let id = worker_id(w.as_ref());
        let now = Instant::now();
        let stated = Unleased {
            size: SendSize::stated(10),
            issued_micros: 0,
        };

        let mut p_side = Placement::alone(Arc::clone(&w), "");
        p_side.encoders = Encoders::owing(engine_side, (id, 0), stated, now);
        let side = Box::new(p_side.kept().sides().0);
        let placed_side = Placed::by_engine(Arc::clone(&w), Some(side), None);
        drop(placed_side.guard(None));

        let mut p_fast = Placement::alone(Arc::clone(&w), "");
        p_fast.encoders = Encoders::owing(engine_fast, (id, 0), stated, now);
        let placed_fast = Placed::try_from(p_fast).expect("single");
        assert!(matches!(placed_fast.engine.as_deref(), Some(Kept::Send(_))));
        drop(placed_fast.guard(None));

        assert_eq!(
            ended_for(engine_fast, w.as_ref()),
            ended_for(engine_side, w.as_ref()),
            "Kept::Send attach_end must date its end by issued_micros, matching SendOwed::end_said"
        );
    }

    #[test]
    fn kept_send_records_dispatch_once_across_all_lifecycle_paths() {
        let engine = hosted(&power_of_two_spec());
        let w = ready_worker("http://w-life:8000", MODEL);
        let members = single_pool(vec![Arc::clone(&w)]);
        let place = || {
            Placed::try_from(engine.place(&req(MODEL, &members, None)).expect("places"))
                .expect("single")
        };

        let unsent = place();
        assert!(matches!(unsent.engine.as_deref(), Some(Kept::Send(_))));
        assert!(unsent.keeps_side());
        assert!(unsent.tells_end());
        assert!(unsent.owed_behind_prefill());
        drop(unsent);
        assert_eq!(sends_for(engine, w.as_ref()), 0);

        let p = place();
        let bare = p.guard(None);
        assert!(
            bare.kept().is_none(),
            "Kept::Send guard(None) keeps a bare guard even when counting ended"
        );
        assert!(RequestEnd::of(&bare).is_empty());
        assert!(!p.end_of(|| RequestEnd::of(&bare)).is_empty());
        drop((bare, p));

        let p = place();
        let g1 = p.guard_keeping_end(Some("k"));
        assert!(!p.keeps_side());
        assert!(!RequestEnd::of(&g1).is_empty());
        assert!(!p.end_of(|| RequestEnd::of(&g1)).is_empty());
        p.ended(500, || panic!("Kept::Send ended must not invoke answered"));
        let g2 = p.guard(None);
        assert_eq!(sends_for(engine, w.as_ref()), 2);
        assert!(Arc::ptr_eq(&p.into_guarded_worker(), &w));
        drop((g1, g2));
        assert_eq!(sends_for(engine, w.as_ref()), 2);

        let p = place();
        let a = p.ahead(None);
        assert_eq!(sends_for(engine, w.as_ref()), 2);
        drop((a, p));
        assert_eq!(sends_for(engine, w.as_ref()), 2);

        let p = place();
        let a = p.ahead(None);
        assert_eq!(sends_for(engine, w.as_ref()), 2);
        let g = p.sent(a);
        assert_eq!(sends_for(engine, w.as_ref()), 3);
        drop((g, p));

        let (_, u, _) = place().unsent();
        drop(u.expect("Kept::Send yields Unsent"));
        assert_eq!(sends_for(engine, w.as_ref()), 3);

        let (worker, u, _) = place().unsent();
        let g = u
            .expect("Kept::Send yields Unsent")
            .sent(WorkerLoadGuard::with_key(worker, None));
        assert_eq!(sends_for(engine, w.as_ref()), 4);
        drop(g);

        let mut headers = http::HeaderMap::new();
        headers.insert("x-request-id", http::HeaderValue::from_static("req-2"));
        let issued = IssuedSession::over(&headers, "x-request-id");
        assert!(issued.asked("x-session-id").is_some());
        let p = place().issuing(&issued);
        assert!(p.issued_session().is_some());
        drop(p.guard(None));
        assert_eq!(sends_for(engine, w.as_ref()), 5);
    }

    #[test]
    fn kept_send_reports_end_once_under_load_limit() {
        let engine = hosted(&sent_requests_limit_spec());
        let w = ready_worker("http://w-end-limit:8000", "plain");
        let members = single_pool(vec![Arc::clone(&w)]);

        let unsent = Placed::try_from(engine.place(&req("plain", &members, None)).expect("places"))
            .expect("single");
        assert!(matches!(unsent.engine.as_deref(), Some(Kept::Send(_))));
        drop(unsent);
        assert_eq!(sends_for(engine, w.as_ref()), 0);
        assert_eq!(ended_for(engine, w.as_ref()), (0, 0));

        let placed = Placed::try_from(engine.place(&req("plain", &members, None)).expect("places"))
            .expect("single");
        assert!(matches!(placed.engine.as_deref(), Some(Kept::Send(_))));
        let g1 = placed.guard(None);
        let g2 = placed.guard(None);
        assert_eq!(sends_for(engine, w.as_ref()), 1);
        assert_eq!(ended_for(engine, w.as_ref()), (0, 0));

        drop(g1);
        assert_eq!(ended_for(engine, w.as_ref()).0, 1);
        drop(g2);
        assert_eq!(ended_for(engine, w.as_ref()).0, 1);
    }

    #[test]
    fn kept_send_slot_reuse_isolates_concurrent_placements_frees_overflow_handles_cross_thread_drop_and_unwinds(
    ) {
        let engine = hosted(&power_of_two_spec());
        let w0 = ready_worker("http://w-slot-0:8000", MODEL);
        let w1 = ready_worker("http://w-slot-1:8000", MODEL);
        let m0 = single_pool(vec![Arc::clone(&w0)]);
        let m1 = single_pool(vec![Arc::clone(&w1)]);

        let p0 =
            Placed::try_from(engine.place(&req(MODEL, &m0, None)).expect("w0")).expect("single");
        let p1 =
            Placed::try_from(engine.place(&req(MODEL, &m1, None)).expect("w1")).expect("single");
        assert!(matches!(p0.engine.as_deref(), Some(Kept::Send(_))));
        assert!(matches!(p1.engine.as_deref(), Some(Kept::Send(_))));
        drop(p0.guard(None));
        assert_eq!(
            (
                sends_for(engine, w0.as_ref()),
                sends_for(engine, w1.as_ref())
            ),
            (1, 0)
        );
        drop(p1.guard(None));
        assert_eq!(
            (
                sends_for(engine, w0.as_ref()),
                sends_for(engine, w1.as_ref())
            ),
            (1, 1)
        );
        drop((p0, p1));

        let burst: Vec<_> = (0..64)
            .map(|_| {
                Placed::try_from(engine.place(&req(MODEL, &m0, None)).expect("burst"))
                    .expect("single")
            })
            .collect();
        drop(burst);
        assert!(KEPT_SLOT.with(|s| {
            let held = s.take();
            let occupied = held.is_some();
            s.set(held);
            occupied
        }));

        for _ in 0..8 {
            let p_a = Placed::try_from(engine.place(&req(MODEL, &m0, None)).expect("cross a"))
                .expect("single");
            let p_b = Placed::try_from(engine.place(&req(MODEL, &m1, None)).expect("cross b"))
                .expect("single");
            thread::spawn(move || {
                drop(p_a.guard(None));
                drop(p_b.guard(None));
                drop((p_a, p_b));
            })
            .join()
            .expect("worker thread exits cleanly with populated KEPT_SLOT");
        }
        assert_eq!(sends_for(engine, w0.as_ref()), 9);
        assert_eq!(sends_for(engine, w1.as_ref()), 9);

        let p_panic =
            Placed::try_from(engine.place(&req(MODEL, &m0, None)).expect("panic")).expect("single");
        let res = catch_unwind(AssertUnwindSafe(move || {
            let _held = p_panic;
            panic!("simulated panic between take and guard");
        }));
        assert!(res.is_err());
        assert_eq!(sends_for(engine, w0.as_ref()), 9);

        let p_after = Placed::try_from(engine.place(&req(MODEL, &m0, None)).expect("after panic"))
            .expect("single");
        drop(p_after.guard(None));
        assert_eq!(sends_for(engine, w0.as_ref()), 10);
    }

    #[test]
    fn placed_from_falls_back_to_by_engine_when_placement_is_not_an_unsent_send() {
        let mut rr_spec = PolicySpec::preset("round_robin").expect("preset");
        rr_spec.generation = 1;
        let rr_engine = hosted(&rr_spec);
        let w = ready_worker("http://w-fallback:8000", MODEL);
        let members = single_pool(vec![Arc::clone(&w)]);
        let rr_placed = Placed::try_from(rr_engine.place(&req(MODEL, &members, None)).expect("rr"))
            .expect("single");
        assert!(rr_placed.engine.is_none());
        assert!(!rr_placed.tells_end());
        assert!(!rr_placed.keeps_side());

        let engine = hosted(&power_of_two_spec());
        let mut p_keyed = engine.place(&req(MODEL, &members, None)).expect("p2c");
        p_keyed.routing_key = Some("engine-key");
        let placed_keyed = Placed::try_from(p_keyed).expect("single");
        assert!(matches!(
            placed_keyed.engine.as_deref(),
            Some(Kept::Engine(_))
        ));
        let g = placed_keyed.guard(Some("route-key"));
        assert_eq!(w.routing_key_inflight("engine-key"), 1);
        assert_eq!(w.routing_key_inflight("route-key"), 0);
        drop(g);

        let limit_engine = hosted(&sent_requests_limit_spec());
        let w_lim = ready_worker("http://w-already-sent:8000", "plain");
        let m_lim = single_pool(vec![Arc::clone(&w_lim)]);
        let mut p_sent = limit_engine
            .place(&req("plain", &m_lim, None))
            .expect("places");
        p_sent.sent(Side::Single);
        assert_eq!(sends_for(limit_engine, w_lim.as_ref()), 1);
        let placed_sent = Placed::try_from(p_sent).expect("single");
        assert!(matches!(
            placed_sent.engine.as_deref(),
            Some(Kept::Engine(_))
        ));
        let g = placed_sent.guard(None);
        assert_eq!(sends_for(limit_engine, w_lim.as_ref()), 1);
        assert_eq!(ended_for(limit_engine, w_lim.as_ref()).0, 0);
        drop(g);
        assert_eq!(ended_for(limit_engine, w_lim.as_ref()).0, 1);

        // Unleased power_of_two placement converted after reload to candidate.in_flight falls back via
        // take_unsent_send's !s.door.reads_in_flight() exclusion, not held.guard().is_none().
        let reload_engine = hosted(&power_of_two_spec());
        let p_if = reload_engine
            .place(&req(MODEL, &members, None))
            .expect("unleased power_of_two");
        assert!(p_if.held.guard().is_none() && p_if.decode.is_none() && p_if.routing_key.is_none());
        reload_engine
            .apply(validated(&candidate_in_flight_limit_spec(2, 4)))
            .expect("gen2 candidate.in_flight applies");
        let placed_if = Placed::try_from(p_if).expect("single");
        assert!(matches!(placed_if.engine.as_deref(), Some(Kept::Engine(_))));
    }

    #[test]
    fn unleased_credit_concurrent_marks_never_double_fire_or_credit_after_fail() {
        use std::{sync::atomic::AtomicUsize, time::Duration};

        use smg_worker::{
            load::state::LoadSnapshot,
            test_support::WorkerRegistry,
            worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
        };

        let engine = hosted(&power_of_two_spec());
        let w = ready_worker("http://w-cas:8000", MODEL);
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&w)).expect("registered");
        engine.set_registry(registry);
        let members = single_pool(vec![Arc::clone(&w)]);

        let placed = Placed::try_from(engine.place(&req(MODEL, &members, None)).expect("places"))
            .expect("single");
        drop(placed.guard(None));

        thread::sleep(Duration::from_millis(2));
        let sampled_at = Instant::now();
        let snap = LoadSnapshot::from_loads_with_sources_for_test(
            vec![(
                w.url().to_owned(),
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    sampled_at: Some(sampled_at),
                    loads: vec![SchedulerLoadSnapshot {
                        dp_rank: 0,
                        num_running_reqs: 10,
                        sampled_at: Some(sampled_at),
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            )],
            |_| Some(Arc::clone(&w)),
        );
        let pub_id = snap
            .scored_coverage_for(w.as_ref())
            .expect("scored coverage")
            .0;
        engine.reported(&snap, sampled_at);
        thread::sleep(Duration::from_millis(2));

        let rank = (worker_id(w.as_ref()), 0);
        let sent_at = 1u64;
        let (credit_map, delay) = engine
            .standing_spec()
            .engine()
            .counting_ended()
            .next()
            .expect("power_of_two counts ended");
        let done_now = || {
            let tally = credit_map.credits().tally.load();
            tally
                .get(&rank)
                .map_or(0, |row| row.release_counting(0, pub_id, delay))
        };

        // 1. Concurrent Ok+Ok records exactly once on drop; concurrent Ok+Fail records zero.
        let rounds = 200usize;
        for (other_ok, label) in [(true, "ok-vs-ok"), (false, "ok-vs-fail")] {
            for round in 0..rounds {
                let credit = Arc::new(UnleasedCredit {
                    door: engine,
                    worker: Arc::clone(&w),
                    rank,
                    sent_micros: sent_at,
                    ended_micros: AtomicU64::new(0),
                    state: AtomicU8::new(0),
                });
                let before = done_now();
                let go = Arc::new(AtomicUsize::new(0));
                let c1 = Arc::clone(&credit);
                let g1 = Arc::clone(&go);
                let t = thread::spawn(move || {
                    g1.fetch_add(1, Ordering::AcqRel);
                    while g1.load(Ordering::Acquire) < 2 {
                        std::hint::spin_loop();
                    }
                    c1.mark_outcome(other_ok);
                    drop(c1);
                });
                go.fetch_add(1, Ordering::AcqRel);
                while go.load(Ordering::Acquire) < 2 {
                    std::hint::spin_loop();
                }
                credit.mark_outcome(true);
                drop(credit);
                t.join().expect("racer joined");

                let delta = done_now() - before;
                let expected = u32::from(other_ok);
                assert_eq!(
                    delta, expected,
                    "{label} round {round}: final drop must credit {expected}"
                );
            }
        }

        // 2. Sequential 200 on clone 1 then 503 on clone 2 after guard drop must suppress credit.
        // Publish a covering report AFTER dispatch so premature credit on clone 1 would show up.
        let publish_covering = || {
            thread::sleep(Duration::from_millis(2));
            let at = Instant::now();
            let snap = LoadSnapshot::from_loads_with_sources_for_test(
                vec![(
                    w.url().to_owned(),
                    WorkerLoadResponse {
                        dp_rank_count: 1,
                        sampled_at: Some(at),
                        loads: vec![SchedulerLoadSnapshot {
                            dp_rank: 0,
                            num_running_reqs: 10,
                            sampled_at: Some(at),
                            ..Default::default()
                        }],
                        ..Default::default()
                    },
                )],
                |_| Some(Arc::clone(&w)),
            );
            let pub_id = snap
                .scored_coverage_for(w.as_ref())
                .expect("scored coverage")
                .0;
            engine.reported(&snap, at);
            thread::sleep(Duration::from_millis(2));
            pub_id
        };
        let done_for = |pid: u64| {
            credit_map
                .credits()
                .tally
                .load()
                .get(&rank)
                .map_or(0, |row| row.release_counting(0, pid, delay))
        };

        let p_multi = Placed::try_from(engine.place(&req(MODEL, &members, None)).expect("places"))
            .expect("single");
        let g_multi = p_multi.guard_keeping_end(None);
        let debug_str = format!("{p_multi:?}");
        assert!(
            !debug_str.contains("InProcess"),
            "Placed Debug must not dump InProcess: {debug_str}"
        );
        let pub_multi = publish_covering();
        let e1 = RequestEnd::of(&g_multi);
        let e2 = e1.clone();
        drop((p_multi, g_multi));
        e1.report(200, || true);
        drop(e1);
        assert_eq!(
            done_for(pub_multi),
            0,
            "credit must wait until outstanding RequestEnd clones drop"
        );
        e2.report(503, || false);
        drop(e2);
        assert_eq!(
            done_for(pub_multi),
            0,
            "failure reported by another RequestEnd clone must suppress credit"
        );

        // Success-only control: same dispatch -> covering report -> cloned handles must credit once
        // only when the last clone drops.
        let p_ok = Placed::try_from(engine.place(&req(MODEL, &members, None)).expect("places"))
            .expect("single");
        let g_ok = p_ok.guard_keeping_end(None);
        let pub_ok = publish_covering();
        let ok1 = RequestEnd::of(&g_ok);
        let ok2 = ok1.clone();
        drop((p_ok, g_ok));
        ok1.report(200, || true);
        drop(ok1);
        assert_eq!(
            done_for(pub_ok),
            0,
            "success-only control must still wait until the last RequestEnd clone drops"
        );
        drop(ok2);
        assert_eq!(
            done_for(pub_ok),
            1,
            "success-only control must credit exactly once on final clone drop"
        );

        // 3. Slow downstream client: guard dropped AFTER a newer report must use the report-time
        // timestamp from upstream EOF, so it does NOT discount the newer report.
        let p_slow = Placed::try_from(engine.place(&req(MODEL, &members, None)).expect("places"))
            .expect("single");
        let g_slow = p_slow.guard_keeping_end(None);
        let e_slow = RequestEnd::of(&g_slow);
        drop(p_slow);
        thread::sleep(Duration::from_millis(2));
        let t_mid = Instant::now();
        let snap_mid = LoadSnapshot::from_loads_with_sources_for_test(
            vec![(
                w.url().to_owned(),
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    sampled_at: Some(t_mid),
                    loads: vec![SchedulerLoadSnapshot {
                        dp_rank: 0,
                        num_running_reqs: 10,
                        sampled_at: Some(t_mid),
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            )],
            |_| Some(Arc::clone(&w)),
        );
        engine.reported(&snap_mid, t_mid);
        thread::sleep(Duration::from_millis(2));
        // Upstream EOF reports 200 NOW (before snap_later is published).
        e_slow.report(200, || true);
        drop(e_slow);

        // Newer report arrives while downstream client still holds g_slow.
        thread::sleep(Duration::from_millis(2));
        let t_later = Instant::now();
        let snap_later = LoadSnapshot::from_loads_with_sources_for_test(
            vec![(
                w.url().to_owned(),
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    sampled_at: Some(t_later),
                    loads: vec![SchedulerLoadSnapshot {
                        dp_rank: 0,
                        num_running_reqs: 10,
                        sampled_at: Some(t_later),
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            )],
            |_| Some(Arc::clone(&w)),
        );
        let pub_later = snap_later
            .scored_coverage_for(w.as_ref())
            .expect("later coverage")
            .0;
        engine.reported(&snap_later, t_later);
        thread::sleep(Duration::from_millis(2));
        // Slow client finally drops g_slow after snap_later: must NOT discount snap_later!
        drop(g_slow);
        let done_later = credit_map
            .credits()
            .tally
            .load()
            .get(&rank)
            .map_or(0, |row| row.release_counting(0, pub_later, delay));
        assert_eq!(
            done_later, 0,
            "slow downstream guard drop must use upstream EOF timestamp and not discount newer report"
        );
    }

    #[test]
    fn concurrent_guard_keeping_end_and_end_of_share_single_credit() {
        use std::{
            sync::atomic::{AtomicUsize, Ordering},
            thread,
            time::{Duration, Instant},
        };

        use smg_worker::{
            load::state::LoadSnapshot,
            test_support::WorkerRegistry,
            worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
        };

        use crate::engine::records::worker_id;

        let engine = hosted(&power_of_two_spec());
        let w = ready_worker("http://placed-race-credit:8000", MODEL);
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&w)).expect("registered");
        engine.set_registry(registry);
        let members = single_pool(vec![Arc::clone(&w)]);
        let rank = (worker_id(w.as_ref()), 0);
        let (credit_map, delay) = engine
            .standing_spec()
            .engine()
            .counting_ended()
            .next()
            .expect("power_of_two counts ended");
        let publish_covering = || {
            thread::sleep(Duration::from_millis(1));
            let at = Instant::now();
            let snap = LoadSnapshot::from_loads_with_sources_for_test(
                vec![(
                    w.url().to_owned(),
                    WorkerLoadResponse {
                        dp_rank_count: 1,
                        sampled_at: Some(at),
                        loads: vec![SchedulerLoadSnapshot {
                            dp_rank: 0,
                            num_running_reqs: 10,
                            sampled_at: Some(at),
                            ..Default::default()
                        }],
                        ..Default::default()
                    },
                )],
                |_| Some(Arc::clone(&w)),
            );
            let pub_id = snap
                .scored_coverage_for(w.as_ref())
                .expect("scored coverage")
                .0;
            engine.reported(&snap, at);
            thread::sleep(Duration::from_millis(1));
            pub_id
        };
        let done_for = |pub_id: u64| {
            credit_map
                .credits()
                .tally
                .load()
                .get(&rank)
                .map_or(0, |row| row.release_counting(0, pub_id, delay))
        };

        for (other_ok, label) in [(true, "ok-vs-ok"), (false, "ok-vs-fail")] {
            for round in 0..300usize {
                let placed = Arc::new(
                    Placed::try_from(engine.place(&req(MODEL, &members, None)).expect("places"))
                        .expect("single"),
                );
                let go = Arc::new(AtomicUsize::new(0));
                let p2 = Arc::clone(&placed);
                let g2 = Arc::clone(&go);
                let t = thread::spawn(move || {
                    g2.fetch_add(1, Ordering::AcqRel);
                    while g2.load(Ordering::Acquire) < 2 {
                        std::hint::spin_loop();
                    }
                    let extra = p2.guard(None);
                    let end = p2.end_of(|| RequestEnd::of(&extra));
                    (extra, end)
                });
                go.fetch_add(1, Ordering::AcqRel);
                while go.load(Ordering::Acquire) < 2 {
                    std::hint::spin_loop();
                }
                let primary = placed.guard_keeping_end(None);
                let (extra, end) = t.join().expect("racer joined");
                assert!(
                    !end.is_empty(),
                    "{label} round {round}: concurrent end_of must return an active handle"
                );
                let pub_id = publish_covering();
                let before = done_for(pub_id);
                end.report(if other_ok { 200 } else { 503 }, || other_ok);
                placed.ended(200, || true);
                drop((end, primary, extra, placed));
                let delta = done_for(pub_id) - before;
                let expected = u32::from(other_ok);
                assert_eq!(
                    delta, expected,
                    "{label} round {round}: concurrent guard_keeping_end and end_of must share one credit"
                );
            }
        }
    }

    #[test]
    fn dropping_unreported_lazy_end_handle_keeps_credit_reacquirable() {
        use std::{
            thread,
            time::{Duration, Instant},
        };

        use smg_worker::{
            load::state::LoadSnapshot,
            test_support::WorkerRegistry,
            worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
        };

        use crate::engine::records::worker_id;

        let engine = hosted(&power_of_two_spec());
        let w = ready_worker("http://placed-lazy-reacquire:8000", MODEL);
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&w)).expect("registered");
        engine.set_registry(registry);
        let members = single_pool(vec![Arc::clone(&w)]);
        let rank = (worker_id(w.as_ref()), 0);
        let (credit_map, delay) = engine
            .standing_spec()
            .engine()
            .counting_ended()
            .next()
            .expect("power_of_two counts ended");

        let placed = Placed::try_from(engine.place(&req(MODEL, &members, None)).expect("places"))
            .expect("single");
        let guard = placed.guard(None);
        let first = placed.end_of(|| RequestEnd::of(&guard));
        assert!(!first.is_empty(), "first lazy end_of must be non-empty");
        drop(first);

        let second = placed.end_of(|| RequestEnd::of(&guard));
        assert!(
            !second.is_empty(),
            "dropping an unreported lazy end handle must leave subsequent end_of active"
        );
        // Placed::ended behind a bare guard(None) must remain a no-op and not suppress credit.
        placed.ended(503, || false);

        thread::sleep(Duration::from_millis(2));
        let at = Instant::now();
        let snap = LoadSnapshot::from_loads_with_sources_for_test(
            vec![(
                w.url().to_owned(),
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    sampled_at: Some(at),
                    loads: vec![SchedulerLoadSnapshot {
                        dp_rank: 0,
                        num_running_reqs: 10,
                        sampled_at: Some(at),
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            )],
            |_| Some(Arc::clone(&w)),
        );
        let pub_id = snap
            .scored_coverage_for(w.as_ref())
            .expect("scored coverage")
            .0;
        engine.reported(&snap, at);
        thread::sleep(Duration::from_millis(2));

        second.report(200, || true);
        drop((second, guard, placed));

        let done = credit_map
            .credits()
            .tally
            .load()
            .get(&rank)
            .map_or(0, |row| row.release_counting(0, pub_id, delay));
        assert_eq!(
            done, 1,
            "reacquired lazy end handle must credit completion once on drop"
        );
    }

    #[test]
    fn credit_only_unleased_end_is_non_empty_but_takes_no_tokens() {
        use crate::document::{KeySourceSpec, RoutingKeySpec};

        let mut spec = power_of_two_spec();
        spec.view.routing_key = Some(RoutingKeySpec {
            sources: vec![KeySourceSpec {
                rid: true,
                ..KeySourceSpec::default()
            }],
            strip_lineage: false,
        });
        let engine = hosted(&spec);
        let w = ready_worker("http://placed-takes-tokens:8000", MODEL);
        let members = single_pool(vec![Arc::clone(&w)]);

        let placed = Placed::try_from(engine.place(&req(MODEL, &members, None)).expect("places"))
            .expect("single");
        let guard = placed.guard_keeping_end(None);
        let kept_end = RequestEnd::of(&guard);
        assert!(!kept_end.is_empty());
        assert!(!kept_end.takes_tokens());
        drop((kept_end, guard, placed));

        let placed = Placed::try_from(engine.place(&req(MODEL, &members, None)).expect("places"))
            .expect("single");
        let guard = placed.guard(None);
        assert!(RequestEnd::of(&guard).is_empty());
        let lazy_end = placed.end_of(|| RequestEnd::of(&guard));
        assert!(!lazy_end.is_empty());
        assert!(!lazy_end.takes_tokens());
        drop((lazy_end, guard, placed));

        let mut keyed_req = req(MODEL, &members, None);
        keyed_req.request_id = Some("r-keyed");
        let placed = Placed::try_from(engine.place(&keyed_req).expect("places")).expect("single");
        assert!(matches!(placed.engine.as_deref(), Some(Kept::Engine(_))));
        let guard = placed.guard_keeping_end(None);
        let keyed_end = RequestEnd::of(&guard);
        assert!(!keyed_end.is_empty());
        assert!(!keyed_end.takes_tokens());
        drop((keyed_end, guard, placed));

        // Sibling admission reading `candidate.in_flight` also sends unleased singles through `Told`.
        let mut in_flight_doc = serde_json::to_value(power_of_two_spec()).expect("spec serializes");
        in_flight_doc["admissions"] = json!({
            "gated": {
                "load_limits": {
                    "single": [{
                        "limit": 4,
                        "metrics": [{ "name": "candidate.in_flight" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                }
            }
        });
        in_flight_doc["bindings"] = json!([
            { "match": { "model": MODEL }, "profile": "power_of_two" },
            { "match": { "model": "gated" }, "profile": "power_of_two", "admission": "gated" }
        ]);
        let in_flight_spec: PolicySpec =
            serde_json::from_value(in_flight_doc).expect("candidate.in_flight sibling spec");
        let in_flight_engine = hosted(&in_flight_spec);
        assert!(in_flight_engine.reads_in_flight());
        let placed = Placed::try_from(
            in_flight_engine
                .place(&req(MODEL, &members, None))
                .expect("places"),
        )
        .expect("single");
        assert!(matches!(placed.engine.as_deref(), Some(Kept::Engine(_))));
        let guard = placed.guard_keeping_end(None);
        let in_flight_end = RequestEnd::of(&guard);
        assert!(!in_flight_end.is_empty());
        assert!(!in_flight_end.takes_tokens());
        drop((in_flight_end, guard, placed));
    }
}
