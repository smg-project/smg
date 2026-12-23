use std::{collections::HashMap, num::NonZeroU32, sync::Arc, time::Instant};

use serde_json::{json, Value};
use smg_worker::{load::state::one_rank_load_reqs_only, worker::WorkerType};

use super::{counted, load_limits_of, paired, pool, request, side};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::ShedReason,
        decision_engine::DecisionEngine,
        in_process::{lists::PublishedList, task::tests::publish_reports, InProcess, WorkerLists},
        records::worker_id,
        PartnerClasses, PlaceRequest, Prompt, Unplaced,
    },
    stages::registry::StageRegistry,
    tracking::{lease::Side, Placed},
};

fn cap_spec(admission: Value) -> PolicySpec {
    serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "score": ["least-load"],
                "pick": "best"
            }
        },
        "admissions": { "batch": admission },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "batch" }]
    }))
    .expect("valid policy spec")
}

fn hosted_with(document: &PolicySpec, catalog: &StageRegistry) -> &'static InProcess {
    let applied = AppliedSpec::validate_in(document, catalog, &[]).expect("spec validates");
    Box::leak(Box::new(InProcess::new(applied)))
}

#[test]
fn sent_requests_without_scheduler_tracks_sends_and_steers_has_capacity() {
    let doc = cap_spec(json!({
        "load_limits": {
            "single": [{
                "limit": 4,
                "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }]
            }]
        }
    }));
    let engine = hosted_with(&doc, &StageRegistry::builtin());
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let reports = HashMap::from([
        (
            list[0].url().to_owned(),
            one_rank_load_reqs_only(3, 0.0, 0.0),
        ),
        (
            list[1].url().to_owned(),
            one_rank_load_reqs_only(2, 0.0, 0.0),
        ),
    ]);
    publish_reports(engine, &reports);

    let place_and_send = || {
        let req = request(-100, 0, WorkerLists::Single(members.lent()));
        let mut placement = engine.place(&req)?;
        placement.sent(Side::Single);
        Ok::<_, Unplaced>(placement)
    };

    let p1 = place_and_send().expect("worker 1 has room (2 + 1 < 4)");
    assert!(Arc::ptr_eq(&p1.worker, &list[1]));
    let p2 = place_and_send().expect("tied at 3, fills whichever worker is picked (3 + 1 == 4)");
    let p3 = place_and_send().expect("first filled worker is skipped; other worker fills to 4");
    assert!(!Arc::ptr_eq(&p3.worker, &p2.worker));

    let fourth = place_and_send();
    assert!(
        matches!(
            fourth,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                ..
            })
        ),
        "all overloaded must shed, never hold: {fourth:?}"
    );
    assert_eq!(counted(engine, Some(-100)), (0, 0));
    assert_eq!(load_limits_of(engine), [(8.0, 8.0, 2)]);

    drop(p2);
    let p4 = place_and_send().expect("ending send reopens the freed worker");
    assert!(!Arc::ptr_eq(&p4.worker, &p3.worker));
    drop((p1, p3, p4));
}

#[test]
fn candidate_in_flight_without_scheduler_tracks_worker_load_and_reopens_on_guard_drop() {
    let doc = cap_spec(json!({
        "load_limits": {
            "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }]
        }
    }));
    let catalog = StageRegistry::builtin().counting_worker_load();
    let engine = hosted_with(&doc, &catalog);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));

    let place_guard = || {
        let req = request(-100, 0, WorkerLists::Single(members.lent()));
        let placement = engine.place(&req)?;
        let placed = Placed::try_from(placement).expect("single placement");
        let worker = Arc::clone(placed.worker());
        let guard = placed.guard(None);
        Ok::<_, Unplaced>((worker, guard))
    };

    let (w1, g1) = place_guard().expect("first request placed");
    let (w2, g2) = place_guard().expect("second request steered to other worker");
    assert!(!Arc::ptr_eq(&w1, &w2));

    let third = place_guard().err();
    assert!(
        matches!(
            third,
            Some(Unplaced::Shed {
                reason: ShedReason::Saturated,
                ..
            })
        ),
        "all at cap must shed without scheduler: {third:?}"
    );
    assert_eq!(counted(engine, Some(-100)), (0, 0));
    assert_eq!(load_limits_of(engine), [(2.0, 2.0, 2)]);

    drop(g1);
    let (w3, g3) = place_guard().expect("guard drop reopens first worker");
    assert!(Arc::ptr_eq(&w3, &w1));
    drop((g2, g3));
}

#[test]
fn sent_load_limits_without_scheduler_honor_fixed_and_auto_share() {
    let fixed_doc = cap_spec(json!({
        "share": 0.5,
        "load_limits": {
            "single": [{ "limit": 4, "metrics": [{ "name": "candidate.in_flight" }] }]
        }
    }));
    let catalog = StageRegistry::builtin().counting_worker_load();
    let engine = hosted_with(&fixed_doc, &catalog);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));

    let take = |engine: &'static InProcess, members: &PublishedList| {
        let req = request(0, 0, WorkerLists::Single(members.lent()));
        let placed = Placed::try_from(engine.place(&req)?).expect("single");
        Ok::<_, Unplaced>(placed.guard(None))
    };

    let g1 = take(engine, &members).expect("1 of 2");
    let g2 = take(engine, &members).expect("2 of 2");
    assert!(matches!(
        take(engine, &members),
        Err(Unplaced::Shed {
            reason: ShedReason::Saturated,
            ..
        })
    ));
    drop((g1, g2));

    let auto_doc = cap_spec(json!({
        "load_limits": {
            "single": [{ "limit": 4, "metrics": [{ "name": "candidate.in_flight" }] }]
        }
    }));
    let counted_catalog = StageRegistry::builtin()
        .counting_worker_load()
        .stating_hosts();
    let auto_engine = hosted_with(&auto_doc, &counted_catalog);
    assert!(auto_engine.awaits_hosts());
    auto_engine.set_hosts(NonZeroU32::new(2).expect("non-zero"));
    auto_engine.sweep(Instant::now());
    assert!(!auto_engine.awaits_hosts());

    let auto_list = pool(1);
    let auto_members = PublishedList::new(Arc::clone(&auto_list));
    let a1 = take(auto_engine, &auto_members).expect("1 of 2 under auto share");
    let a2 = take(auto_engine, &auto_members).expect("2 of 2 under auto share");
    assert!(matches!(
        take(auto_engine, &auto_members),
        Err(Unplaced::Shed {
            reason: ShedReason::Saturated,
            ..
        })
    ));
    drop((a1, a2));
}

#[test]
fn unscheduled_auto_share_passes_one_request_before_first_host_count() {
    let in_flight_doc = cap_spec(json!({
        "load_limits": {
            "single": [{ "limit": 4, "metrics": [{ "name": "candidate.in_flight" }] }]
        }
    }));
    let counted_catalog = StageRegistry::builtin()
        .counting_worker_load()
        .stating_hosts();
    let engine = hosted_with(&in_flight_doc, &counted_catalog);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let take = |engine: &'static InProcess, members: &PublishedList| {
        let req = request(0, 0, WorkerLists::Single(members.lent()));
        let placed = Placed::try_from(engine.place(&req)?).expect("single");
        Ok::<_, Unplaced>(placed.guard(None))
    };

    assert!(engine.awaits_hosts());
    let g1 = take(engine, &members).expect("one first pass before host count");
    let second = take(engine, &members).err();
    assert!(
        matches!(
            second,
            Some(Unplaced::Shed {
                reason: ShedReason::Saturated,
                ..
            })
        ),
        "second worker must not accept a request before first host count: {second:?}"
    );
    assert_eq!(counted(engine, Some(0)), (0, 0));

    drop(g1);
    assert!(matches!(
        take(engine, &members).err(),
        Some(Unplaced::Shed {
            reason: ShedReason::Saturated,
            ..
        })
    ));

    let mut next_doc = in_flight_doc;
    next_doc.generation = 2;
    let next = AppliedSpec::validate_in(&next_doc, &counted_catalog, &[]).expect("gen 2 validates");
    engine.apply(next).expect("reload before host count");
    assert!(engine.awaits_hosts());
    assert!(matches!(
        take(engine, &members).err(),
        Some(Unplaced::Shed {
            reason: ShedReason::Saturated,
            ..
        })
    ));

    engine.set_hosts(NonZeroU32::new(2).expect("non-zero"));
    assert!(engine.awaits_hosts());
    assert!(matches!(
        take(engine, &members).err(),
        Some(Unplaced::Shed {
            reason: ShedReason::Saturated,
            ..
        })
    ));

    engine.sweep(Instant::now());
    assert!(!engine.awaits_hosts());
    let guards: Vec<_> = (0..4)
        .map(|i| take(engine, &members).unwrap_or_else(|e| panic!("slot {i} after sweep: {e:?}")))
        .collect();
    assert!(matches!(
        take(engine, &members).err(),
        Some(Unplaced::Shed {
            reason: ShedReason::Saturated,
            ..
        })
    ));
    drop(guards);

    let sent_doc = cap_spec(json!({
        "load_limits": {
            "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }]
        }
    }));
    let sent_engine = hosted_with(&sent_doc, &StageRegistry::builtin().stating_hosts());
    let sent_list = pool(2);
    let sent_members = PublishedList::new(Arc::clone(&sent_list));
    let req1 = request(0, 0, WorkerLists::Single(sent_members.lent()));
    let p1 = sent_engine
        .place(&req1)
        .expect("one first pass before send");
    let req2 = request(0, 0, WorkerLists::Single(sent_members.lent()));
    let p2 = sent_engine.place(&req2);
    assert!(
        matches!(
            p2,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                ..
            })
        ),
        "second pick before first send must still shed before host count: {p2:?}"
    );
    drop(p1);
    sent_engine.set_hosts(NonZeroU32::new(2).expect("non-zero"));
    sent_engine.sweep(Instant::now());
    let placed: Vec<_> = (0..4)
        .map(|i| {
            let req = request(0, 0, WorkerLists::Single(sent_members.lent()));
            let mut p = sent_engine
                .place(&req)
                .unwrap_or_else(|e| panic!("sent slot {i} after sweep: {e:?}"));
            p.sent(Side::Single);
            p
        })
        .collect();
    let fifth = sent_engine.place(&request(0, 0, WorkerLists::Single(sent_members.lent())));
    assert!(matches!(
        fifth,
        Err(Unplaced::Shed {
            reason: ShedReason::Saturated,
            ..
        })
    ));
    drop(placed);
}

#[test]
fn unscheduled_auto_share_retry_places_on_other_worker_before_first_host_count() {
    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": {
                "filter": [
                    "healthy",
                    "not-tried",
                    { "has-capacity": { "refuse_when_all_overloaded": true } }
                ],
                "score": ["least-load"],
                "pick": "best"
            }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "batch" }]
    }))
    .expect("valid policy spec");
    let counted_catalog = StageRegistry::builtin()
        .counting_worker_load()
        .stating_hosts();
    let engine = hosted_with(&doc, &counted_catalog);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));

    assert!(engine.awaits_hosts());
    let first_req = request(0, 0, WorkerLists::Single(members.lent()));
    let first = Placed::try_from(
        engine
            .place(&first_req)
            .expect("first pass before host count"),
    )
    .expect("single");
    let first_worker = Arc::clone(first.worker());
    let tried = [worker_id(&*first_worker)];
    let g1 = first.guard(None);

    let second = engine.place(&request(0, 0, WorkerLists::Single(members.lent())));
    assert!(
        matches!(
            second,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                ..
            })
        ),
        "second attempt-0 request must shed before host count: {second:?}"
    );

    let retry_req = PlaceRequest {
        tried: &tried,
        ..request(0, 1, WorkerLists::Single(members.lent()))
    };
    let retry = Placed::try_from(
        engine
            .place(&retry_req)
            .expect("retry before host count must place on other worker"),
    )
    .expect("single");
    assert!(
        !Arc::ptr_eq(retry.worker(), &first_worker),
        "retry must land on the other worker"
    );
    let g2 = retry.guard(None);

    let untried_retry = request(0, 1, WorkerLists::Single(members.lent()));
    for full_req in [&untried_retry, &retry_req] {
        let saturated = engine.place(full_req);
        assert!(
            matches!(
                saturated,
                Err(Unplaced::Shed {
                    reason: ShedReason::Saturated,
                    ..
                })
            ),
            "retry while both workers are full must shed Saturated: {saturated:?}"
        );
    }
    drop((g1, g2));
}

#[test]
fn unscheduled_auto_share_after_prefill_decode_again_places_before_first_host_count() {
    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "plans": { "pd-pair": { "decode": "after-prefill" } },
        "profiles": {
            "p": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "pick": "round-robin"
            },
            "d": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "pick": "round-robin"
            }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
                    "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                }
            }
        },
        "bindings": [{
            "plan": "pd-pair",
            "profile": { "prefill": "p", "decode": "d" },
            "admission": "batch"
        }]
    }))
    .expect("valid after-prefill pair spec");
    let catalog = StageRegistry::builtin().stating_hosts();
    let engine = hosted_with(&doc, &catalog);
    let published = [
        PublishedList::new(side("prefill", WorkerType::Prefill, 2)),
        PublishedList::new(side("decode", WorkerType::Decode, 1)),
    ];
    let classes = PartnerClasses::number(1, [&[0_u32][..], &[0][..]]);
    let req = PlaceRequest {
        decode_again: true,
        ..request(0, 0, WorkerLists::Pair(paired(&published, &classes)))
    };

    assert!(engine.awaits_hosts());
    let mut first = engine.place(&req).expect("first pass before host count");
    let second = engine.place(&req);
    assert!(
        matches!(
            second,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                ..
            })
        ),
        "second attempt-0 pair must shed before host count: {second:?}"
    );

    first.sent(Side::Prefill);

    let filler_req = request(0, 1, WorkerLists::Pair(paired(&published, &classes)));
    let mut filler = engine
        .place(&filler_req)
        .expect("attempt-1 pair places on idle prefill and shared decode");
    filler.sent(Side::Prefill);
    filler.sent(Side::Decode);

    let saturated = first.decode_again(&req);
    assert!(
        matches!(
            saturated,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                ..
            })
        ),
        "decode_again while shared decoder is saturated must shed: {saturated:?}"
    );

    drop(filler);
    assert_eq!(
        first.decode_again(&req),
        Ok(()),
        "pair decode decided again before host count must place once decoder frees"
    );
    first.sent(Side::Decode);
    drop(first);
}

#[test]
fn pair_load_limits_without_scheduler_enforce_prefill_sends_and_report_only_decode() {
    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "pick": "round-robin"
            },
            "d": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "pick": "round-robin"
            }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
                    "decode": [{ "limit": 2, "metrics": [{ "name": "load.queued" }] }]
                }
            }
        },
        "bindings": [{
            "plan": "pd-pair",
            "profile": { "prefill": "p", "decode": "d" },
            "admission": "batch"
        }]
    }))
    .expect("valid pair spec");
    let engine = hosted_with(&doc, &StageRegistry::builtin());
    let published = [
        PublishedList::new(side("prefill", WorkerType::Prefill, 2)),
        PublishedList::new(side("decode", WorkerType::Decode, 2)),
    ];
    let reports = HashMap::from([
        (
            published[1].workers()[0].url().to_owned(),
            one_rank_load_reqs_only(2, 0.0, 0.0),
        ),
        (
            published[1].workers()[1].url().to_owned(),
            one_rank_load_reqs_only(0, 0.0, 0.0),
        ),
    ]);
    publish_reports(engine, &reports);

    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let place_pair = || {
        let req = request(-100, 0, WorkerLists::Pair(paired(&published, &classes)));
        let mut placed = engine.place(&req)?;
        placed.sent(Side::Prefill);
        placed.sent(Side::Decode);
        Ok::<_, Unplaced>(placed)
    };

    let first = place_pair().expect("first pair placed");
    assert!(Arc::ptr_eq(
        first.decode.as_ref().expect("decode"),
        &published[1].workers()[1]
    ));
    let second = place_pair().expect("second pair takes second prefill and free decode");
    assert!(!Arc::ptr_eq(&first.worker, &second.worker));
    assert!(Arc::ptr_eq(
        second.decode.as_ref().expect("decode"),
        &published[1].workers()[1]
    ));

    let third = place_pair();
    assert!(
        matches!(
            third,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                ..
            })
        ),
        "both prefills saturated must shed without holding: {third:?}"
    );
    drop(first);
    let fourth = place_pair().expect("ending first pair reopens prefill worker");
    drop((second, fourth));
}

#[test]
fn sent_uncached_tokens_without_scheduler_tracks_uncached_sends() {
    let doc = cap_spec(json!({
        "load_limits": {
            "single": [{ "limit": 2048, "metrics": [{ "name": "sent.uncached_tokens" }] }]
        }
    }));
    let engine = hosted_with(&doc, &StageRegistry::builtin());
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens = vec![1_u32; 2048];

    let place_and_send = || {
        let req = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tokens),
                ..Prompt::NONE
            },
            ..request(0, 0, WorkerLists::Single(members.lent()))
        };
        let mut placed = engine.place(&req)?;
        placed.sent(Side::Single);
        Ok::<_, Unplaced>(placed)
    };

    let first = place_and_send().expect("first request reaches ceiling");
    let second = place_and_send();
    assert!(
        matches!(
            second,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                ..
            })
        ),
        "worker at uncached token ceiling must shed: {second:?}"
    );
    drop(first);
    let third = place_and_send().expect("ending send reopens worker");
    drop(third);
}
