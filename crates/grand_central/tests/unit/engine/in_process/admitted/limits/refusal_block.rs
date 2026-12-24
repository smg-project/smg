//! Lend an empty `refusal_block_kept` cell per call; a refusal with no answering block leaves it
//! untouched.

use http::StatusCode;

use super::*;
use crate::engine::{
    in_process::refusal::{restore_overload_block, take_overload_block},
    RefusalBlock, ShedReason,
};

fn answering(document: &PolicySpec) -> &'static InProcess {
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .answering_refusal_blocks();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    hosted_as(applied.expect("the document validates"))
}

fn status(block: &RefusalBlock) -> u16 {
    block.status().as_u16()
}

fn headers(block: &RefusalBlock) -> Vec<(&str, &str)> {
    let named = block.headers().iter();
    named
        .map(|(name, text)| (name.as_str(), text.to_str().expect("a printable text")))
        .collect()
}

#[test]
fn a_refused_request_reads_the_block_of_the_limit_that_refused() {
    let written = json!({ "status": 529, "headers": { "x-busy": "tokens", "x-site": "east" } });
    let limits = json!([
        { "by": "tenant", "tokens_per_minute": 4, "mode": "enforce", "refusal": written },
        { "by": "admission", "requests_per_minute": 2, "mode": "enforce" },
    ]);
    let engine = answering(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let bare = |tenant: &'static str| asked(Some(tenant), 0, WorkerLists::Single(members.lent()));
    let kept: [Cell<Option<RefusalBlock>>; 3] = Default::default();
    let request = |tenant: &'static str, cell: usize| PlaceRequest {
        refusal_block_kept: Some(&kept[cell]),
        ..bare(tenant)
    };
    let placed = request("a", 0);
    assert_eq!(placed.refusal_block(), None, "a request as it is made");
    drop(engine.place(&placed).expect("a placement"));
    assert_eq!(placed.refusal_block(), None, "no limit refused it");
    let over = request("a", 1);
    assert!(engine.place(&over).is_err());
    let block = over.refusal_block().expect("the limit's block");
    assert_eq!(status(&block), 529);
    assert_eq!(headers(&block), [("x-busy", "tokens"), ("x-site", "east")]);
    assert_eq!(block.status(), StatusCode::from_u16(529).expect("a status"));
    assert_eq!(over.refusal_block(), Some(block), "read twice, one block");
    drop(engine.place(&bare("b")).expect("a placement"));
    let third = request("c", 2);
    assert!(engine.place(&third).is_err());
    let own = third.refusal_block().expect("the place's own answer");
    assert_eq!((status(&own), headers(&own)), (429, Vec::new()));
    let unlent = bare("c");
    assert!(engine.place(&unlent).is_err());
    assert_eq!(unlent.refusal_block(), None, "no cell");
}

#[test]
fn a_counted_limits_block_answers_no_refusal() {
    let limits = json!([
        { "by": "admission", "requests_per_minute": 1, "refusal": { "status": 418 } },
        { "by": "admission", "requests_per_minute": 1, "mode": "enforce", "refusal": { "status": 529 } },
    ]);
    let engine = answering(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let kept = Cell::new(None);
    let request = || PlaceRequest {
        refusal_block_kept: Some(&kept),
        ..asked(None, 0, WorkerLists::Single(members.lent()))
    };
    drop(engine.place(&request()).expect("a placement"));
    let second = request();
    assert!(engine.place(&second).is_err());
    let block = second.refusal_block().expect("the enforcing limit's block");
    assert_eq!(status(&block), 529);
}

#[test]
fn a_document_with_no_block_answers_a_limits_refusal_by_its_own_status() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let kept: [Cell<Option<RefusalBlock>>; 2] = Default::default();
    let request = |cell: usize| PlaceRequest {
        refusal_block_kept: Some(&kept[cell]),
        ..asked(None, 0, WorkerLists::Single(members.lent()))
    };
    drop(engine.place(&request(0)).expect("a placement"));
    let (second, third) = (request(0), request(1));
    assert!(engine.place(&second).is_err());
    assert!(engine.place(&third).is_err());
    let block = second.refusal_block().expect("the place's own answer");
    assert_eq!((status(&block), headers(&block)), (429, Vec::new()));
    assert_eq!(third.refusal_block(), Some(block));
}

#[test]
fn a_refusal_that_no_block_answers_leaves_the_cell_as_it_was_lent() {
    let written = json!({ "status": 529 });
    let limits = json!([
        { "by": "tenant", "requests_per_minute": 1, "mode": "enforce", "refusal": written },
    ]);
    let engine = answering(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let nobody = PublishedList::new(pool(0));
    let kept: [Cell<Option<RefusalBlock>>; 2] = Default::default();
    let lending = |tenant: &'static str, cell: usize, lists| PlaceRequest {
        refusal_block_kept: Some(&kept[cell]),
        ..asked(Some(tenant), 0, lists)
    };
    let first = lending("a", 0, WorkerLists::Single(members.lent()));
    drop(engine.place(&first).expect("a placement"));
    let refused = lending("a", 0, WorkerLists::Single(members.lent()));
    assert!(engine.place(&refused).is_err());
    let block = refused.refusal_block().expect("the limit's block");
    assert_eq!(status(&block), 529);
    let unplaced = lending("b", 1, WorkerLists::Single(nobody.lent()));
    assert!(engine.place(&unplaced).is_err());
    assert_eq!(unplaced.refusal_block(), None, "no block answers it");
    let again = lending("b", 0, WorkerLists::Single(nobody.lent()));
    assert!(engine.place(&again).is_err());
    assert_eq!(
        again.refusal_block(),
        Some(block),
        "the cell is not cleared"
    );
}

#[test]
fn a_refused_pair_reads_the_block_of_the_limit_that_refused() {
    let written = json!({ "status": 529, "headers": { "x-busy": "tokens" } });
    let limits = json!([
        { "by": "tenant", "tokens_per_minute": 3, "mode": "enforce", "refusal": written },
    ]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = answering(&limiting(presets, 1, limits));
    let prefills = side("prefill", WorkerType::Prefill, 2);
    let decodes = side("decode", WorkerType::Decode, 2);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let lists = PairLists {
        prefill: published[0].lent(),
        decode: published[1].lent(),
        classes: &classes,
        admission: &Open,
        prefill_places: None,
        decode_places: None,
        prefill_stalled: &[],
        prefill_held: &[],
        decode_stalled: &[],
        decode_held: &[],
    };
    let kept = Cell::new(None);
    let request = PlaceRequest {
        refusal_block_kept: Some(&kept),
        ..asked(Some("a"), 0, WorkerLists::Pair(lists))
    };
    assert!(engine.place(&request).is_err());
    let block = request.refusal_block().expect("the limit's block");
    assert_eq!(
        (status(&block), headers(&block)),
        (529, vec![("x-busy", "tokens")])
    );
}

#[test]
fn an_overloaded_pool_reads_the_has_capacity_refusal_block_by_profile() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "custom": {
                "filter": ["healthy", {
                    "has-capacity": {
                        "refuse_when_all_overloaded": true,
                        "refusal": { "status": 529, "headers": { "x-busy": "workers", "x-site": "east" } }
                    }
                }],
                "pick": "round-robin"
            },
            "headers_only": {
                "filter": ["healthy", {
                    "has-capacity": {
                        "refuse_when_all_overloaded": true,
                        "refusal": { "headers": { "x-busy": "default-status" } }
                    }
                }],
                "pick": "round-robin"
            },
            "plain": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "pick": "round-robin"
            },
            "prefill_p": {
                "filter": ["healthy", {
                    "has-capacity": {
                        "refuse_when_all_overloaded": true,
                        "refusal": { "status": 529, "headers": { "x-side": "prefill" } }
                    }
                }],
                "pick": "round-robin"
            },
            "decode_d": {
                "filter": ["healthy", {
                    "has-capacity": {
                        "refuse_when_all_overloaded": true,
                        "refusal": { "status": 502, "headers": { "x-side": "decode" } }
                    }
                }],
                "pick": "round-robin"
            }
        },
        "bindings": [
            { "match": { "model": "custom" }, "profile": "custom" },
            { "match": { "model": "headers" }, "profile": "headers_only" },
            { "match": { "model": "plain" }, "profile": "plain", "override": "allowed" },
            { "match": { "model": "pair" }, "plan": "pd-pair", "profile": { "prefill": "prefill_p", "decode": "decode_d" } }
        ]
    }))
    .expect("has-capacity.refusal parses");
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .naming_profiles()
        .answering_refusal_blocks();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]);
    let engine = hosted_as(applied.expect("the document validates"));
    let workers = pool(2);
    for worker in workers.iter() {
        worker.set_overloaded(true);
    }
    let members = PublishedList::new(Arc::clone(&workers));
    for (model, want_status, want_headers) in [
        (
            "custom",
            529,
            vec![("x-busy", "workers"), ("x-site", "east")],
        ),
        ("headers", 503, vec![("x-busy", "default-status")]),
        ("plain", 503, Vec::new()),
    ] {
        let kept = Cell::new(None);
        let request = PlaceRequest {
            model,
            refusal_block_kept: Some(&kept),
            ..asked(None, 0, WorkerLists::Single(members.lent()))
        };
        assert!(engine.place(&request).is_err(), "{model}");
        let block = request.refusal_block().expect("overload refusal block");
        assert_eq!(
            (status(&block), headers(&block)),
            (want_status, want_headers),
            "{model}"
        );
    }
    let unlent = PlaceRequest {
        model: "custom",
        ..asked(None, 0, WorkerLists::Single(members.lent()))
    };
    assert!(engine.place(&unlent).is_err());
    assert_eq!(unlent.refusal_block(), None, "no cell lent");

    let kept = Cell::new(None);
    let overriding = PlaceRequest {
        model: "plain",
        refusal_block_kept: Some(&kept),
        ..asked(None, 0, WorkerLists::Single(members.lent()))
    };
    assert!(engine.place_overriding(&overriding, b"custom").is_err());
    let block = overriding.refusal_block().expect("override profile block");
    assert_eq!(
        (status(&block), headers(&block)),
        (529, vec![("x-busy", "workers"), ("x-site", "east")])
    );

    let nobody = PublishedList::new(pool(0));
    let empty_req = PlaceRequest {
        model: "custom",
        refusal_block_kept: Some(&kept),
        ..asked(None, 0, WorkerLists::Single(nobody.lent()))
    };
    assert!(engine.place(&empty_req).is_err());
    assert_eq!(
        empty_req.refusal_block(),
        Some(block),
        "non-overload refusal leaves cell untouched"
    );
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(1, [&[0_u32][..], &[0][..]]);
    let lists = PairLists {
        prefill: published[0].lent(),
        decode: published[1].lent(),
        classes: &classes,
        admission: &Open,
        prefill_places: None,
        decode_places: None,
        prefill_stalled: &[],
        prefill_held: &[],
        decode_stalled: &[],
        decode_held: &[],
    };
    prefills[0].set_overloaded(true);
    let kept = Cell::new(None);
    let prefill_req = PlaceRequest {
        model: "pair",
        refusal_block_kept: Some(&kept),
        ..asked(None, 0, WorkerLists::Pair(lists))
    };
    assert!(engine.place(&prefill_req).is_err(), "prefill overloaded");
    let block = prefill_req.refusal_block().expect("prefill block");
    assert_eq!(
        (status(&block), headers(&block)),
        (529, vec![("x-side", "prefill")])
    );

    prefills[0].set_overloaded(false);
    decodes[0].set_overloaded(true);
    let kept = Cell::new(None);
    let decode_req = PlaceRequest {
        model: "pair",
        refusal_block_kept: Some(&kept),
        ..asked(None, 0, WorkerLists::Pair(lists))
    };
    assert!(engine.place(&decode_req).is_err(), "decode overloaded");
    let block = decode_req.refusal_block().expect("decode block");
    assert_eq!(
        (status(&block), headers(&block)),
        (502, vec![("x-side", "decode")])
    );
}

#[test]
fn nested_placement_preserves_the_outer_overload_refusal_block() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "outer_single": {
                "filter": ["healthy", {
                    "has-capacity": {
                        "refuse_when_all_overloaded": true,
                        "refusal": { "status": 529, "headers": { "x-owner": "outer-single" } }
                    }
                }],
                "pick": "round-robin"
            },
            "inner_single": {
                "filter": ["healthy", {
                    "has-capacity": {
                        "refuse_when_all_overloaded": true,
                        "refusal": { "status": 502, "headers": { "x-owner": "inner-single" } }
                    }
                }],
                "pick": "round-robin"
            },
            "plain": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "pick": "round-robin"
            },
            "prefill_p": {
                "filter": ["healthy", {
                    "has-capacity": {
                        "refuse_when_all_overloaded": true,
                        "refusal": { "status": 529, "headers": { "x-side": "prefill" } }
                    }
                }],
                "pick": "round-robin"
            },
            "decode_d": {
                "filter": ["healthy", {
                    "has-capacity": {
                        "refuse_when_all_overloaded": true,
                        "refusal": { "status": 504, "headers": { "x-side": "decode" } }
                    }
                }],
                "pick": "round-robin"
            }
        },
        "bindings": [
            { "match": { "model": "outer" }, "profile": "outer_single" },
            { "match": { "model": "inner" }, "profile": "inner_single" },
            { "match": { "model": "plain" }, "profile": "plain", "override": "allowed" },
            { "match": { "model": "pair" }, "plan": "pd-pair", "profile": { "prefill": "prefill_p", "decode": "decode_d" } }
        ]
    }))
    .expect("spec parses");
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .naming_profiles()
        .answering_refusal_blocks();
    let engine = hosted_as(AppliedSpec::validate_in(&spec, &catalog, &[]).expect("valid"));
    let singles = pool(2);
    for worker in singles.iter() {
        worker.set_overloaded(true);
    }
    let single_list = PublishedList::new(Arc::clone(&singles));
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    prefills[0].set_overloaded(true);
    let pair_lists = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(1, [&[0_u32][..], &[0][..]]);
    let pair = PairLists {
        prefill: pair_lists[0].lent(),
        decode: pair_lists[1].lent(),
        classes: &classes,
        admission: &Open,
        prefill_places: None,
        decode_places: None,
        prefill_stalled: &[],
        prefill_held: &[],
        decode_stalled: &[],
        decode_held: &[],
    };

    for lend_inner in [true, false] {
        prefills[0].set_overloaded(true);
        decodes[0].set_overloaded(false);
        let pair_kept = Cell::new(None);
        let pair_rule = |_: &dyn Worker| {
            let inner_kept = Cell::new(None);
            let nested = PlaceRequest {
                model: "inner",
                refusal_block_kept: lend_inner.then_some(&inner_kept),
                ..asked(None, 0, WorkerLists::Single(single_list.lent()))
            };
            assert!(engine.place(&nested).is_err());
            if lend_inner {
                let b = nested.refusal_block().expect("inner block");
                assert_eq!(
                    (status(&b), headers(&b)),
                    (502, vec![("x-owner", "inner-single")])
                );
            }
            false
        };
        let outer_pair = PlaceRequest {
            model: "pair",
            admits: Some(&pair_rule),
            refusal_block_kept: Some(&pair_kept),
            ..asked(None, 0, WorkerLists::Pair(pair))
        };
        assert!(engine.place(&outer_pair).is_err());
        let block = outer_pair.refusal_block().expect("outer pair block");
        assert_eq!(
            (status(&block), headers(&block)),
            (529, vec![("x-side", "prefill")]),
            "pair lend_inner={lend_inner}"
        );

        prefills[0].set_overloaded(false);
        decodes[0].set_overloaded(true);
        let decode_kept = Cell::new(None);
        let decode_rule = |worker: &dyn Worker| {
            let inner_kept = Cell::new(None);
            let nested = PlaceRequest {
                model: "inner",
                refusal_block_kept: lend_inner.then_some(&inner_kept),
                ..asked(None, 0, WorkerLists::Single(single_list.lent()))
            };
            assert!(engine.place(&nested).is_err());
            *worker.worker_type() == WorkerType::Prefill
        };
        let outer_decode = PlaceRequest {
            model: "pair",
            admits: Some(&decode_rule),
            refusal_block_kept: Some(&decode_kept),
            ..asked(None, 0, WorkerLists::Pair(pair))
        };
        assert!(engine.place(&outer_decode).is_err());
        let block = outer_decode.refusal_block().expect("outer decode block");
        assert_eq!(
            (status(&block), headers(&block)),
            (504, vec![("x-side", "decode")]),
            "decode pair lend_inner={lend_inner}"
        );

        let single_kept = Cell::new(None);
        let single_rule = |_: &dyn Worker| {
            let inner_kept = Cell::new(None);
            let nested = PlaceRequest {
                model: "inner",
                refusal_block_kept: lend_inner.then_some(&inner_kept),
                ..asked(None, 0, WorkerLists::Single(single_list.lent()))
            };
            assert!(engine.place(&nested).is_err());
            true
        };
        let outer_single = PlaceRequest {
            model: "outer",
            admits: Some(&single_rule),
            refusal_block_kept: Some(&single_kept),
            ..asked(None, 0, WorkerLists::Single(single_list.lent()))
        };
        assert!(engine.place(&outer_single).is_err());
        let block = outer_single.refusal_block().expect("outer single block");
        assert_eq!(
            (status(&block), headers(&block)),
            (529, vec![("x-owner", "outer-single")]),
            "single lend_inner={lend_inner}"
        );

        let override_kept = Cell::new(None);
        let override_rule = |_: &dyn Worker| {
            let inner_kept = Cell::new(None);
            let nested = PlaceRequest {
                model: "plain",
                refusal_block_kept: lend_inner.then_some(&inner_kept),
                ..asked(None, 0, WorkerLists::Single(single_list.lent()))
            };
            assert!(engine.place_overriding(&nested, b"inner_single").is_err());
            true
        };
        let outer_override = PlaceRequest {
            model: "plain",
            admits: Some(&override_rule),
            refusal_block_kept: Some(&override_kept),
            ..asked(None, 0, WorkerLists::Single(single_list.lent()))
        };
        assert!(engine
            .place_overriding(&outer_override, b"outer_single")
            .is_err());
        let block = outer_override
            .refusal_block()
            .expect("outer override block");
        assert_eq!(
            (status(&block), headers(&block)),
            (529, vec![("x-owner", "outer-single")]),
            "override lend_inner={lend_inner}"
        );
    }
}

#[test]
fn place_overriding_leaves_non_saturated_refusals_untouched_by_a_leftover_overload_block() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "plain": {
                "filter": ["healthy", {
                    "has-capacity": {
                        "refuse_when_all_overloaded": true,
                        "refusal": { "status": 529, "headers": { "x-owner": "overload" } }
                    }
                }],
                "pick": "round-robin"
            }
        },
        "admissions": {
            "cap": {
                "rate_limits": [{
                    "by": "tenant",
                    "requests_per_minute": 1,
                    "mode": "enforce",
                    "refusal": { "status": 429, "headers": { "x-owner": "limit" } }
                }]
            }
        },
        "bindings": [{
            "match": { "model": "plain" },
            "profile": "plain",
            "admission": "cap",
            "override": "allowed"
        }]
    }))
    .expect("spec parses");
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .naming_profiles()
        .answering_refusal_blocks();
    let engine = hosted_as(AppliedSpec::validate_in(&spec, &catalog, &[]).expect("valid"));

    let workers = pool(1);
    workers[0].set_overloaded(true);
    let list = PublishedList::new(Arc::clone(&workers));
    let overload_kept = Cell::new(None);
    let overload_req = PlaceRequest {
        model: "plain",
        refusal_block_kept: Some(&overload_kept),
        ..asked(Some("o"), 0, WorkerLists::Single(list.lent()))
    };
    assert!(engine.place(&overload_req).is_err());
    let leftover = overload_req.refusal_block().expect("overload block");

    workers[0].set_overloaded(false);
    let first_req = PlaceRequest {
        model: "plain",
        ..asked(Some("a"), 0, WorkerLists::Single(list.lent()))
    };
    drop(engine.place(&first_req).expect("first placement"));
    restore_overload_block(Some(leftover.clone()));
    let limit_kept = Cell::new(None);
    let limit_req = PlaceRequest {
        model: "plain",
        refusal_block_kept: Some(&limit_kept),
        ..asked(Some("a"), 0, WorkerLists::Single(list.lent()))
    };
    assert!(matches!(
        engine.place_overriding(&limit_req, b"plain"),
        Err(Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            ..
        })
    ));
    let block = limit_req.refusal_block().expect("rate-limit block");
    assert_eq!(
        (status(&block), headers(&block)),
        (429, vec![("x-owner", "limit")])
    );
    let _ = take_overload_block();

    restore_overload_block(Some(leftover));
    let empty = PublishedList::new(Arc::new([]));
    let empty_kept = Cell::new(None);
    let empty_req = PlaceRequest {
        model: "plain",
        refusal_block_kept: Some(&empty_kept),
        ..asked(Some("b"), 0, WorkerLists::Single(empty.lent()))
    };
    assert!(matches!(
        engine.place_overriding(&empty_req, b"plain"),
        Err(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            ..
        })
    ));
    assert_eq!(empty_req.refusal_block(), None);
    let _ = take_overload_block();
}
