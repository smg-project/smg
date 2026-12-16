//! Hard demands on frames without a named worker. See `super::named` for explicit targets.
//! Demands also apply to alternates. A demand that empties a list here sheds under its own stage.

use std::{
    collections::BTreeSet,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::load::state::LoadSnapshot;

use super::{
    alone_at, at_call, at_prefill, demanding, holder, pairs_of, preset, seeing_member,
    served_alone, served_call, served_pair, shed_of, stating_member, stock_pair_plan, together,
    Shed, GATEWAY,
};
use crate::{
    engine::{
        decision::ShedReason,
        view::{Role, WireModes, WorkerId},
        DemandFacts,
    },
    service::proto,
    store::MemoryStore,
    tracking::lease::LeaseId,
};

type Named<T> = Result<BTreeSet<T>, Shed>;

const fn unmet(stage: &'static str) -> (ShedReason, &'static str) {
    (ShedReason::NoEndpoints, stage)
}

fn named<T: Ord>(answers: impl Iterator<Item = Result<Vec<T>, Shed>>) -> Named<T> {
    together(answers).map(|picks| picks.into_iter().flatten().collect())
}

fn every(prefills: &[WorkerId], decodes: &[WorkerId]) -> BTreeSet<(WorkerId, WorkerId)> {
    let pairs = prefills
        .iter()
        .flat_map(|&prefill| decodes.iter().map(move |&decode| (prefill, decode)));
    pairs.collect()
}

/// Runtime applies to both sides. Only decodes need to support the requested constraint.
#[test]
fn a_pairs_frame_that_states_a_demand_is_answered_workers_that_meet_it_on_each_side() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(stock_pair_plan())
        .expect("above the unbound start");
    let stating = |name: &str, role, runtime, decoding| {
        let stated = DemandFacts {
            runtime,
            decoding,
            ..DemandFacts::default()
        };
        stating_member(&store, &objects, name, role, None, stated)
    };
    let (prefill, decode) = (Role::Prefill, Role::Decode);
    let prefills = [
        stating("p0", prefill, 1, 0),
        stating("p1", prefill, 2, 0),
        stating("p2", prefill, 2, 0),
    ];
    let decodes = [
        stating("d0", decode, 1, 0),
        stating("d1", decode, 2, 0),
        stating("d2", decode, 2, 3),
    ];
    let now = Instant::now();
    let answered = |demands: proto::Demands| -> Named<(WorkerId, WorkerId)> {
        named((1..=64).map(|n| {
            let frame = demanding(at_prefill(n, WireModes::NONE, None), demands);
            let answer = served_pair(&store, &objects, frame, GATEWAY, now);
            match answer.pick() {
                Some(_) => Ok(pairs_of(&answer)),
                None => Err(shed_of(&answer)),
            }
        }))
    };
    let none = proto::Demands::default();
    assert_eq!(answered(none), Ok(every(&prefills, &decodes)));
    let wire = proto::Demands { runtime: 2, ..none };
    assert_eq!(answered(wire), Ok(every(&prefills[1..], &decodes[1..])));
    let decided = proto::Demands {
        decoding: 3,
        ..none
    };
    assert_eq!(answered(decided), Ok(every(&prefills, &decodes[2..])));
    let other = proto::Demands {
        decoding: 4,
        ..none
    };
    assert_eq!(answered(other), Err(Some(unmet("decoding"))));
}

/// `vision` requires both sides to take images. `prefill_vision` alone applies only to prefills.
#[test]
fn a_pairs_frame_that_demands_vision_is_answered_workers_that_take_images_on_each_side() {
    let (prefill, decode) = (Role::Prefill, Role::Decode);
    let now = Instant::now();
    let none = proto::Demands::default();
    let vision = proto::Demands {
        vision: true,
        ..none
    };
    for (ahead, behind) in [(true, true), (true, false), (false, true)] {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store
            .apply(stock_pair_plan())
            .expect("above the unbound start");
        let seeing = |name: &str, role, takes| seeing_member(&store, &objects, name, role, takes);
        let prefills = [seeing("p0", prefill, false), seeing("p1", prefill, ahead)];
        let decodes = [seeing("d0", decode, false), seeing("d1", decode, behind)];
        let answered = |demands: proto::Demands| -> Named<(WorkerId, WorkerId)> {
            named((1..=64).map(|n| {
                let frame = demanding(at_prefill(n, WireModes::NONE, None), demands);
                let answer = served_pair(&store, &objects, frame, GATEWAY, now);
                match answer.pick() {
                    Some(_) => Ok(pairs_of(&answer)),
                    None => Err(shed_of(&answer)),
                }
            }))
        };
        assert_eq!(answered(none), Ok(every(&prefills, &decodes)));
        let meeting = if ahead && behind {
            Ok(every(&prefills[1..], &decodes[1..]))
        } else {
            Err(Some(unmet("vision")))
        };
        assert_eq!(
            answered(vision),
            meeting,
            "prefill {ahead}, decode {behind}"
        );
        let prefill_only = proto::Demands {
            vision: false,
            prefill_vision: true,
            ..vision
        };
        let meeting = if ahead {
            Ok(every(&prefills[1..], &decodes))
        } else {
            Err(Some(unmet("vision")))
        };
        assert_eq!(answered(prefill_only), meeting);
    }
}

/// The held prefill already ran. The call checks only the demands that apply to decodes.
#[test]
fn a_decode_call_that_states_a_demand_is_answered_a_decode_that_meets_it() {
    use proto::demands::References;

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(stock_pair_plan())
        .expect("above the unbound start");
    let stating = |name: &str, role, runtime, decoding| {
        let stated = DemandFacts {
            runtime,
            decoding,
            ..DemandFacts::default()
        };
        stating_member(&store, &objects, name, role, None, stated)
    };
    let held = stating("p0", Role::Prefill, 1, 0);
    let decodes = [
        stating("d0", Role::Decode, 1, 0),
        stating("d1", Role::Decode, 2, 0),
        stating("d2", Role::Decode, 2, 3),
    ];
    let now = Instant::now();
    let unread = Arc::new(LoadSnapshot::default());
    let answered = |demands: proto::Demands| -> Named<WorkerId> {
        named((1..=32).map(|n| {
            let frame = at_call(n, LeaseId(1), WireModes::NONE, None);
            let frame = demanding(frame, demands);
            let asking = (GATEWAY, now);
            let behind = (held, None);
            let call = served_call(&store, &objects, frame, asking, behind, (&unread, None));
            if call.pick().is_none() {
                return Err(shed_of(&call));
            }
            let decodes = pairs_of(&call).into_iter().map(|(prefill, decode)| {
                assert_eq!(prefill, held, "the held prefill, whatever it states");
                decode
            });
            Ok(decodes.collect())
        }))
    };
    let none = proto::Demands::default();
    assert_eq!(answered(none), Ok(BTreeSet::from(decodes)));
    let wire = proto::Demands { runtime: 2, ..none };
    assert_eq!(answered(wire), Ok(BTreeSet::from([decodes[1], decodes[2]])));
    let decided = proto::Demands {
        decoding: 3,
        ..none
    };
    assert_eq!(answered(decided), Ok(BTreeSet::from([decodes[2]])));
    let other = proto::Demands {
        decoding: 4,
        ..none
    };
    assert_eq!(answered(other), Err(Some(unmet("decoding"))));
    let references = proto::Demands {
        references: References::Any.into(),
        ..none
    };
    assert_eq!(answered(references), Err(Some(unmet("references"))));
    let partition = proto::Demands {
        cache_salt: true,
        ..none
    };
    assert_eq!(answered(partition), Err(Some(unmet("cache-partition"))));
}

/// Here prefill checks only the input window. Decode also checks the output window and constraint.
#[test]
fn a_frame_that_stands_alone_and_states_a_demand_is_held_as_its_phases_role_is() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let stating = |name: &str, role, window, decoding| {
        let stated = DemandFacts {
            window,
            decoding,
            ..DemandFacts::default()
        };
        stating_member(&store, &objects, name, role, None, stated)
    };
    let prefills = [
        stating("p0", Role::Prefill, 4_096, 0),
        stating("p1", Role::Prefill, 4_096, 0),
        stating("p2", Role::Prefill, 16, 0),
    ];
    let decodes = [
        stating("d0", Role::Decode, 4_096, 3),
        stating("d1", Role::Decode, 4_096, 0),
        stating("d2", Role::Decode, 16, 3),
    ];
    let now = Instant::now();
    let answered = |phase: proto::Phase,
                    demands: proto::Demands|
     -> Result<(BTreeSet<WorkerId>, BTreeSet<WorkerId>), Shed> {
        let picks = together((1..=64).map(|n| {
            let frame = demanding(alone_at(n, phase), demands);
            let answer = served_alone(&store, &objects, frame, (GATEWAY, now), None);
            let Some(pick) = answer.pick() else {
                return Err(shed_of(&answer));
            };
            let targets = pick.targets.iter().map(|target| target.id);
            let targets = targets.collect::<Vec<_>>();
            assert!(!targets.is_empty(), "answer {n}: a pick names no worker");
            Ok(targets)
        }))?;
        let first = picks.iter().filter_map(|targets| targets.first().copied());
        let first = first.collect();
        Ok((first, picks.into_iter().flatten().collect()))
    };
    let both = |workers: BTreeSet<WorkerId>| Ok((workers.clone(), workers));
    let (ahead, behind) = (proto::Phase::Prefill, proto::Phase::Decode);
    let none = proto::Demands::default();
    assert_eq!(answered(ahead, none), both(BTreeSet::from(prefills)));
    assert_eq!(answered(behind, none), both(BTreeSet::from(decodes)));
    let whole = proto::Demands {
        input_window: 1_024,
        output_window: 2_048,
        decoding: 3,
        ..none
    };
    let wide = BTreeSet::from([prefills[0], prefills[1]]);
    assert_eq!(answered(ahead, whole), both(wide), "the input alone");
    let one = BTreeSet::from([decodes[0]]);
    assert_eq!(answered(behind, whole), both(one), "every part");
    let completion = proto::Demands {
        output_window: 8_192,
        ..none
    };
    let any = BTreeSet::from(prefills);
    assert_eq!(
        answered(ahead, completion),
        both(any),
        "no prefill's to hold"
    );
    assert_eq!(
        answered(behind, completion),
        Err(Some(unmet("context-window")))
    );
}

/// `healthy` applies the veto after the demand leaves one decode. See `vetoes` for breaker timing.
#[test]
fn a_veto_sheds_the_frame_its_worker_alone_can_take_until_the_veto_ends() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let stating = |name: &str, decoding| {
        let stated = DemandFacts {
            decoding,
            ..DemandFacts::default()
        };
        stating_member(&store, &objects, name, Role::Decode, None, stated)
    };
    let (alone, beside) = (stating("d0", 3), stating("d1", 0));
    let now = Instant::now();
    let end = now + Duration::from_secs(60);
    let answered = |decoding: u32, at: Instant| -> Named<WorkerId> {
        named((1..=16).map(|n| {
            let demands = proto::Demands {
                decoding,
                ..proto::Demands::default()
            };
            let frame = demanding(alone_at(n, proto::Phase::Decode), demands);
            let answer = served_alone(&store, &objects, frame, (GATEWAY, at), None);
            let Some(pick) = answer.pick() else {
                return Err(shed_of(&answer));
            };
            Ok(pick.targets.iter().map(|target| target.id).collect())
        }))
    };
    let only = |worker: WorkerId| -> Named<WorkerId> { Ok(BTreeSet::from([worker])) };
    let shed: Named<WorkerId> = Err(Some((ShedReason::NoEndpoints, "healthy")));
    assert_eq!(answered(3, now), only(alone), "with no veto");
    store.gateway_veto(GATEWAY, alone, Some(end));
    assert_eq!(answered(3, now), shed, "while the veto stands");
    assert_eq!(answered(0, now), only(beside), "a frame of no demand");
    let last = end - Duration::from_millis(1);
    assert_eq!(answered(3, last), shed, "to the veto's last instant");
    assert_eq!(answered(3, end), only(alone), "at the veto's end");
}
