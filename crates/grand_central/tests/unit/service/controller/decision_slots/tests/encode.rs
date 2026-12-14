//! The cases of an encode request through the deciding threads, and the
//! fleet and the frames the frame decision's encode cases share with them.

use std::sync::atomic::Ordering;

use super::{
    bed, booked, busy, frame_for, leading, outcome, pair_of, phased, row_taken_out, written_ready,
    GATEWAY, MODEL,
};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        view::{Role, WireModes, WorkerId},
        DemandFacts,
    },
    service::proto::{self, busy::Reason, decision::Outcome},
    stages::registry::StageRegistry,
    store::{EncodeHandoff, EncodeOffer, GatewayId, MemoryStore, Reachability, WorkerFacts},
    worker_host::{Members, Objects},
};

/// The model of the encode request's cases.
pub(crate) const ENCODED: &str = "model-encoded";

/// The encode plan's document as `generation`, with the stages of
/// `catalog`: an encode request's three sides, each among the workers its
/// health filter keeps, by its own picker: the encoders' first of `picks`,
/// then the prefills', then the decodes'.
pub(crate) fn encode_plan_in(
    catalog: &StageRegistry,
    generation: u64,
    picks: [&str; 3],
) -> AppliedSpec {
    let [encoders, prefills, decodes] = picks;
    let document = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": {generation},
          "profiles": {{
            "encoders": {{ "filter": ["healthy"], "pick": "{encoders}" }},
            "prefills": {{ "filter": ["healthy"], "pick": "{prefills}" }},
            "decodes": {{ "filter": ["healthy"], "pick": "{decodes}" }}
          }},
          "bindings": [
            {{ "plan": "epd",
              "profile": {{ "encode": "encoders", "prefill": "prefills", "decode": "decodes" }} }}
          ]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&document).expect("a document of this build");
    let digest = document.digest().expect("the document digests");
    AppliedSpec::validate_digested(&document, digest, catalog, &[])
        .expect("the catalog holds every stage the document names")
}

/// The encode plan's document of this build's own stages as generation 1:
/// each side by a seeded draw.
pub(crate) fn encode_plan() -> AppliedSpec {
    encode_plan_in(&StageRegistry::builtin(), 1, ["random"; 3])
}

/// What a member of the cases states beside its role: the wires it is
/// dialed on, the one gateway that dials it where one alone does, whether
/// it states its end of the encode handoff, and whether it takes images.
#[derive(Clone, Copy)]
pub(crate) struct Stated {
    pub(crate) wires: WireModes,
    pub(crate) only: Option<GatewayId>,
    pub(crate) pushes: bool,
    pub(crate) vision: bool,
}

/// A member every gateway dials on the HTTP wire, with its end stated,
/// that takes no images.
pub(crate) const PUSHING: Stated = Stated {
    wires: WireModes::HTTP,
    only: None,
    pushes: true,
    vision: false,
};

/// A ready member `name` of `model` in `role` that states `stated`,
/// written through `objects`. An encoder and a prefill that state their
/// end state one push between them, under one runtime: one encode class,
/// which every such prefill names.
pub(crate) fn member_of(
    store: &MemoryStore,
    objects: &Objects<Members>,
    model: &str,
    name: &str,
    role: Role,
    stated: Stated,
) -> WorkerId {
    member_stating(
        store,
        objects,
        model,
        (name, role),
        stated,
        DemandFacts::default(),
    )
}

/// [`member_of`] for a worker that states `demands` for a request's hard
/// demands.
pub(crate) fn member_stating(
    store: &MemoryStore,
    objects: &Objects<Members>,
    model: &str,
    member: (&str, Role),
    stated: Stated,
    demands: DemandFacts<()>,
) -> WorkerId {
    written_ready(store, objects, member_facts(model, member, stated, demands))
}

/// The facts [`member_stating`] writes of its member. A case that states
/// more of a member, as an encoder that processes references, changes
/// them and writes them itself ([`written_ready`]).
pub(crate) fn member_facts(
    model: &str,
    (name, role): (&str, Role),
    stated: Stated,
    demands: DemandFacts<()>,
) -> WorkerFacts {
    let key = format!("http://{name}:8000");
    let encode = match role {
        Role::Encode | Role::Prefill if stated.pushes => EncodeOffer {
            handoff: EncodeHandoff::Push,
            producer: role == Role::Encode,
            consumer: role == Role::Prefill,
            connector: Some("a".to_owned()),
            references: false,
            contract: None,
        },
        _ => EncodeOffer::default(),
    };
    WorkerFacts {
        key: key.clone(),
        engine: key,
        engine_kind: "one".to_owned(),
        incarnation: 1,
        role,
        wire_modes: stated.wires,
        models: vec![model.to_owned()],
        dp_size: 1,
        max_running: Some(4),
        reachable_from: stated.only.map_or(Reachability::Any, Reachability::Gateway),
        encode,
        vision: stated.vision,
        demand_facts: demands,
        ..WorkerFacts::default()
    }
}

/// The `n`th encode request's frame for `model`: a frame of the encode
/// phase that carries `keys` keys, each a hash of its own, and what its
/// gateway states of itself.
pub(crate) fn frame_of(
    model: &str,
    n: u8,
    keys: u64,
    wires: WireModes,
    hint: Option<u32>,
) -> proto::DecideRequest {
    let mut frame = phased(frame_for(model, n, u64::from(n)), proto::Phase::Encode);
    frame.constraints = Some(proto::Constraints {
        wire_modes: u32::from(wires.bits()),
        subset_hint: hint,
        ..proto::Constraints::default()
    });
    let key = |key: u64| proto::Identity {
        form: Some(proto::identity::Form::Hash((key << 8) | u64::from(n))),
    };
    frame.encode = Some(proto::EncodeItems {
        keys: (1..=keys).map(key).collect(),
        ..proto::EncodeItems::default()
    });
    frame
}

/// An encode request that carries its items is decided by the deciding
/// threads, as its pair's one request. Its answer carries the pick, a lease
/// a side of the pair under one id, and each item's encoder beside them. No
/// lease stands for an encoder and none books one. A frame that states the
/// later decode is answered the prefill side's lease alone, as a pair's
/// frame is. A frame of the encode phase that does not state
/// `DecideRequest.encode` is still answered `Busy` with no reason and
/// counted with the sides, and its answer names no encoder.
#[tokio::test]
async fn a_served_encode_request_is_answered_its_pairs_leases_and_each_items_encoder() {
    let mut bed = bed(Some(encode_plan()), true, (2, 8), []);
    let member =
        |name: &str, role| member_of(&bed.store, &bed.reads.objects, ENCODED, name, role, PUSHING);
    let p = member("ep0", Role::Prefill);
    let d = member("ed0", Role::Decode);
    let e = member("ee0", Role::Encode);
    let whole = frame_of(ENCODED, 1, 2, WireModes::NONE, None);
    let answer = bed.ask(whole).await;
    assert_eq!(answer.request_id, [1]);
    let (targets, sides) = pair_of(&answer);
    assert_eq!(targets, [(p.0, Some(d.0))]);
    let [(prefill, proto::Side::Prefill, 0), (decode, proto::Side::Decode, 0)] = sides[..] else {
        panic!("a lease a side of the pair: {sides:?}");
    };
    assert_eq!(prefill, decode, "one id for the pair");
    let placed = answer.encode.as_ref().expect("where the items go");
    let encoders: Vec<u64> = placed.encoders.iter().map(|encoder| encoder.id).collect();
    assert_eq!((encoders, placed.one), (vec![e.0, e.0], false));
    assert_eq!(
        booked(&bed, [p, d, e]),
        [1, 1, 0],
        "no lease books an encoder"
    );
    assert_eq!(bed.store.live(GATEWAY), 1);

    let mut later = frame_of(ENCODED, 2, 1, WireModes::NONE, None);
    later.decode_later = true;
    let answer = bed.ask(later).await;
    let (_, sides) = pair_of(&answer);
    assert!(
        matches!(sides[..], [(_, proto::Side::Prefill, 0)]),
        "the prefill side's lease alone: {sides:?}"
    );
    let placed = answer.encode.as_ref().expect("where the item goes");
    assert_eq!(placed.encoders.len(), 1);
    assert_eq!(bed.counts.pair_sides.load(Ordering::Relaxed), 0);

    let mut bare = frame_of(ENCODED, 3, 1, WireModes::NONE, None);
    bare.encode = None;
    let answer = bed.ask(bare).await;
    assert_eq!(busy(&answer), Reason::Unspecified);
    assert_eq!(answer.encode, None);
    assert_eq!(bed.counts.pair_sides.load(Ordering::Relaxed), 1);
    assert_eq!(bed.store.live(GATEWAY), 2);
}

/// An encode request whose pair's decode is no member of the store gets no
/// lease, as a pair's frame gets none: its pair is filed by the pair's
/// issue. The request leaves as `Busy` with no reason, counted, and
/// nothing goes on file.
#[tokio::test]
async fn a_served_encode_request_whose_decode_is_no_member_of_the_store_gets_no_lease() {
    let mut bed = bed(Some(encode_plan()), true, (2, 8), []);
    let member =
        |name: &str, role| member_of(&bed.store, &bed.reads.objects, ENCODED, name, role, PUSHING);
    member("ep0", Role::Prefill);
    let decode = member("ed0", Role::Decode);
    member("ee0", Role::Encode);
    row_taken_out(&bed, decode);
    let answer = bed
        .ask(frame_of(ENCODED, 1, 2, WireModes::NONE, None))
        .await;
    assert_eq!(busy(&answer), Reason::Unspecified);
    assert_eq!(bed.counts.no_member.load(Ordering::Relaxed), 1);
    assert_eq!(bed.store.live(GATEWAY), 0, "a lease went on file");
}

/// A frame with items never stands alone. Under a plan that pairs no side
/// a prefill frame is decided alone, over the prefills, and is filed a
/// single's lease. The same model's frame with items is handed to the
/// engine with them, which declines it by its binding: nothing is filed,
/// and its answer names no encoder.
#[tokio::test]
async fn a_served_frame_with_items_is_not_decided_alone_under_a_plan_that_pairs_no_side() {
    let mut bed = leading([]);
    let alone = phased(frame_for(MODEL, 1, 1), proto::Phase::Prefill);
    let answer = bed.ask(alone).await;
    assert!(matches!(outcome(&answer), Outcome::Pick(_)), "{answer:?}");
    assert_eq!(bed.store.live(GATEWAY), 1);
    for keys in [0, 1] {
        let answer = bed
            .ask(frame_of(MODEL, 2, keys, WireModes::NONE, None))
            .await;
        let Outcome::Shed(shed) = outcome(&answer) else {
            panic!("{keys} keys: a shed: {answer:?}");
        };
        let declined = (proto::ShedReason::PolicyDeclined, "binding");
        assert_eq!((shed.reason(), shed.emptied_by.as_str()), declined);
        assert_eq!(answer.encode, None, "{keys} keys");
    }
    assert_eq!(bed.store.live(GATEWAY), 1, "nothing more is filed");
    assert_eq!(bed.counts.pair_sides.load(Ordering::Relaxed), 0);
}

/// An encode request whose gateway awaits its item's encode ahead of the
/// pair's send says the pair's dispatch behind the time its lease has for
/// one. The deadline's sweep ends both sides and gives their counts back.
/// The late dispatch files the pair's lease again: the controller counts
/// the request on both of its workers while it runs, and each side's end
/// is a lease's end.
#[tokio::test]
async fn an_encode_requests_pair_sent_behind_its_dispatch_deadline_is_counted_while_it_runs() {
    use std::time::Duration;

    use super::{settled, Hand};
    use crate::{
        service::controller::lifecycle::{
            self,
            tests::{a_completed, a_dispatched, completed},
        },
        tracking::lease::DISPATCH_TTL,
    };
    let mut bed = bed(Some(encode_plan()), true, (2, 8), []);
    let member =
        |name: &str, role| member_of(&bed.store, &bed.reads.objects, ENCODED, name, role, PUSHING);
    let p = member("ep0", Role::Prefill);
    let d = member("ed0", Role::Decode);
    member("ee0", Role::Encode);
    let answer = bed
        .ask(frame_of(ENCODED, 1, 1, WireModes::NONE, None))
        .await;
    let (_, sides) = pair_of(&answer);
    let id = sides.first().expect("a lease a side").0;
    assert_eq!(booked(&bed, [p, d]), [1, 1]);

    // No dispatch is said inside the lease's time: the sweep ends the
    // pair, where the pair's decider rests.
    let end = bed.script.taken + DISPATCH_TTL + Duration::from_secs(1);
    settled(|| {
        drop(bed.store.expire(end));
        bed.store.live(GATEWAY) == 0
    })
    .await;
    assert_eq!(
        booked(&bed, [p, d]),
        [0, 0],
        "the end gave both counts back"
    );

    // The pair is sent at last, the prefill's first.
    let (hand, late) = (Hand::new(GATEWAY), end + Duration::from_secs(30));
    for side in [proto::Side::Prefill, proto::Side::Decode] {
        let frame = proto::Dispatched {
            side: side.into(),
            ..a_dispatched(id)
        };
        lifecycle::dispatched(&bed.store, &hand, &frame, late).expect("the frame reads");
    }
    settled(|| booked(&bed, [p, d]) == [1, 1]).await;
    assert_eq!(bed.store.live(GATEWAY), 1, "the pair is on file again");

    for (side, served) in [(proto::Side::Prefill, p), (proto::Side::Decode, d)] {
        let frame = proto::Completed {
            side: side.into(),
            ..a_completed(id, served)
        };
        completed(&bed.store, &hand, &frame).expect("the frame reads");
    }
    settled(|| booked(&bed, [p, d]) == [0, 0]).await;
    assert_eq!(bed.store.live(GATEWAY), 0, "each side's end is a lease's");
}

/// An encode request whose gateway says its encode out, as the crate's
/// client says it where it places the request by the controller's answer,
/// keeps its pair's lease while the encode runs. The deadline's sweep
/// passes the lease a second past its time and ten minutes behind its
/// issue and ends neither side: the controller counts the request on both
/// of its workers all the while. The pair is sent at last, and each
/// side's end is a lease's end.
#[tokio::test]
async fn an_encode_request_whose_encode_is_out_is_counted_through_its_encode() {
    use std::time::Duration;

    use super::{settled, Hand};
    use crate::{
        service::controller::lifecycle::{
            self,
            tests::{a_completed, a_dispatched, completed},
        },
        tracking::lease::{LeaseId, DISPATCH_TTL},
    };
    let mut bed = bed(Some(encode_plan()), true, (2, 8), []);
    let member =
        |name: &str, role| member_of(&bed.store, &bed.reads.objects, ENCODED, name, role, PUSHING);
    let p = member("ep0", Role::Prefill);
    let d = member("ed0", Role::Decode);
    member("ee0", Role::Encode);
    let answer = bed
        .ask(frame_of(ENCODED, 1, 1, WireModes::NONE, None))
        .await;
    let (_, sides) = pair_of(&answer);
    let id = sides.first().expect("a lease a side").0;
    assert_eq!(booked(&bed, [p, d]), [1, 1]);

    // The gateway takes the answer inside the lease's time, and says the
    // encode side's dispatch there.
    let hand = Hand::new(GATEWAY);
    let out = proto::Dispatched {
        side: proto::Side::Encode.into(),
        ..a_dispatched(id)
    };
    let taken = bed.script.taken + Duration::from_secs(1);
    lifecycle::dispatched(&bed.store, &hand, &out, taken).expect("the frame reads");

    // The encode outlasts the lease's time, and runs ten minutes: each
    // sweep passes the lease, writes its deadline a span on and ends
    // nothing, where the pair's decider rests.
    let deadline = || {
        let filed = bed.store.get(GATEWAY, LeaseId(id));
        filed.map(|filed| filed.dispatch_deadline)
    };
    for behind in [
        DISPATCH_TTL + Duration::from_secs(1),
        Duration::from_secs(600),
    ] {
        let at = bed.script.taken + behind;
        settled(|| {
            drop(bed.store.expire(at));
            deadline() == Some(at + DISPATCH_TTL)
        })
        .await;
        assert_eq!(bed.store.live(GATEWAY), 1, "the pair stands on file");
        assert_eq!(booked(&bed, [p, d]), [1, 1], "with both its counts");
    }

    // The pair is sent at last, the prefill's first, and ends.
    let late = bed.script.taken + Duration::from_secs(601);
    for side in [proto::Side::Prefill, proto::Side::Decode] {
        let frame = proto::Dispatched {
            side: side.into(),
            ..a_dispatched(id)
        };
        lifecycle::dispatched(&bed.store, &hand, &frame, late).expect("the frame reads");
    }
    for (side, served) in [(proto::Side::Prefill, p), (proto::Side::Decode, d)] {
        let frame = proto::Completed {
            side: side.into(),
            ..a_completed(id, served)
        };
        completed(&bed.store, &hand, &frame).expect("the frame reads");
    }
    settled(|| booked(&bed, [p, d]) == [0, 0]).await;
    assert_eq!(bed.store.live(GATEWAY), 0, "each side's end is a lease's");
}

/// An encode request's pair is filed as a pair's is, each side under its
/// own word: under `epd` too the service tells no stage the issue or the
/// dispatch of a side its sessions rule keeps from the profile. A key's
/// first encode request is each side's profile's to place, and the stage
/// hears both issues and both dispatches. The key's next request follows
/// its pin on both sides. Under `untold` the stage hears nothing of it
/// ahead of its release. Under `told`, the default, it hears each word.
#[tokio::test]
async fn a_served_encode_requests_side_its_rule_keeps_is_issued_to_no_stage() {
    use std::sync::Arc;

    use parking_lot::Mutex;

    use super::{
        pair::{SideWords, Worded},
        settled, Hand,
    };
    use crate::{
        document::{Assignment, RulePlaced},
        service::controller::lifecycle::{
            self,
            tests::{a_dispatched, a_released},
        },
        tracking::lease::Side,
    };
    let both = [Side::Prefill, Side::Decode];
    for kept in [RulePlaced::Untold, RulePlaced::Told] {
        let told = Arc::new(Mutex::new(SideWords::new()));
        let hears = Arc::clone(&told);
        let mut catalog = StageRegistry::builtin();
        catalog
            .picker("worded", move || Box::new(Worded(Arc::clone(&hears))))
            .expect("a free name");
        let document = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "view": { "headers": ["x-session-id"] },
          "profiles": {
            "encoders": { "filter": ["healthy"], "pick": "random" },
            "sides": { "filter": ["healthy"], "pick": "worded" }
          },
          "sessions": { "sticky": { "sticky_header": "x-session-id", "inflight_cap": 65535 } },
          "bindings": [
            { "plan": "epd",
              "profile": { "encode": "encoders", "prefill": "sides", "decode": "sides" },
              "sessions": "sticky" }
          ]
        }"#;
        let mut document: PolicySpec = serde_json::from_str(document).expect("a document");
        let rule = document.rule_mut(0);
        let rule = rule.expect("the plan's rule");
        (rule.assignment, rule.rule_placed) = (Assignment::Delegate, kept);
        let digest = document.digest().expect("the document digests");
        let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[])
            .expect("the catalog holds the stage");
        let mut bed = bed(Some(spec), true, (2, 8), []);
        for (name, role) in [
            ("ep0", Role::Prefill),
            ("ed0", Role::Decode),
            ("ee0", Role::Encode),
        ] {
            member_of(&bed.store, &bed.reads.objects, ENCODED, name, role, PUSHING);
        }
        let at = bed.script.taken;
        let hand = Hand::new(GATEWAY);
        let keyed = |n: u8| {
            let mut frame = frame_of(ENCODED, n, 1, WireModes::NONE, None);
            let facts = frame.facts.as_mut().expect("the case's frame has facts");
            facts.session_key = Some(proto::Identity {
                form: Some(proto::identity::Form::Hash(7)),
            });
            frame
        };
        let sent = |bed: &super::Bed, id: u64| {
            for side in [proto::Side::Prefill, proto::Side::Decode] {
                let frame = proto::Dispatched {
                    side: side.into(),
                    ..a_dispatched(id)
                };
                lifecycle::dispatched(&bed.store, &hand, &frame, at).expect("the frame reads");
            }
        };
        // A pair's two leases stand under one id.
        let id_of = |answer: &proto::DecideAnswer| {
            let (_, sides) = pair_of(answer);
            sides.first().expect("a lease a side").0
        };
        let first = id_of(&bed.ask(keyed(1)).await);
        sent(&bed, first);
        let whole = ["issued", "dispatched"];
        let whole = whole
            .into_iter()
            .flat_map(|word| both.map(|side| (word, side)));
        let whole: SideWords = whole.collect();
        settled(|| told.lock().len() >= whole.len()).await;
        assert_eq!(*told.lock(), whole, "{kept:?}: a new key");
        told.lock().clear();

        let id = id_of(&bed.ask(keyed(2)).await);
        sent(&bed, id);
        lifecycle::released(&bed.store, &hand, &a_released(id)).expect("the frame reads");
        let mut words = SideWords::new();
        if kept == RulePlaced::Told {
            words.extend(whole);
        }
        words.extend(both.map(|side| ("released", side)));
        settled(|| told.lock().len() >= words.len()).await;
        assert_eq!(*told.lock(), words, "{kept:?}");
    }
}
