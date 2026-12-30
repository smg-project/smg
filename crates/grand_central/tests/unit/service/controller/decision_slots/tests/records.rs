use smg_worker::kv_events::port::BatchOutcome;

use super::{super::Shared, *};
use crate::{
    engine::explain::SampleCount,
    service::controller::{
        frame_decision::{self, FrameBuffers},
        lifecycle::{self, tests::open},
        workers::worker_objects::WorkerObjects,
        Controller,
    },
    store::{Signals, WorkerFacts},
    worker_host::tests::stored_chain,
};

#[test]
fn a_kept_served_decision_names_the_binding_its_estimate_found() {
    let text = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "explain": {{ "sample": 1 }},
          "profiles": {{ "cold": {{ "pick": "random" }}, "warm": {{ "pick": "random" }} }},
          "bindings": [
            {{ "match": {{ "model": "{MODEL}", "uncached_tokens": {{ "max": 2048 }} }},
              "profile": "warm" }},
            {{ "profile": "cold" }}
          ]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a policy document");
    let served = Controller::served_catalog(StageRegistry::builtin());
    let applied = AppliedSpec::validate_in(&document, &served, &[]);
    let head: Vec<u64> = (1..=128).collect();
    let (store, objects, ..) = hearing_events(applied.expect("it validates"), MODEL, &head);

    let mut asked = frame(7, 7);
    let facts = asked.facts.as_mut().expect("the frame's facts");
    facts.block_hashes = (1..=128).chain(1_001..=1_128).collect();
    facts.hash_kind = proto::HashKind::Token.into();
    facts.block_size = 16;
    facts.prompt_tokens = 4_096;
    let request = Checked::new(asked).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (shared, mut count) = (Shared::default(), SampleCount::default());
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let answered = store.deciding(|world| {
        let engine = world.spec().engine();
        shared.sampled((0, 1), &mut count, engine, &taken, || {
            let decided =
                frame_decision::decide(&store, world, &objects, &taken, &mut frames, &loads, &own);
            let (decision, _) = decided.expect("the engine decides");
            Ok((1, decision, None))
        })
    });
    let (_, decision, _) = answered.expect("an answer");
    assert_eq!(decision.trace().made_under(), Some(1), "by `warm`");
    let seats = shared.samples.get().expect("the ring of the kept sample");
    let record = seats[0].lock().find(1, GATEWAY, fingerprint(&[7]));
    let record = record.expect("the kept decision");
    assert_eq!(record.binding, Some(0), "the binding its estimate found");
}

#[test]
fn a_kept_served_pair_decision_names_the_binding_its_estimate_found() {
    let text = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "explain": {{ "sample": 1 }},
          "plans": {{ "pd-pair": {{ "decode": "after-prefill" }} }},
          "profiles": {{
            "cold": {{ "pick": "random" }}, "warm": {{ "pick": "random" }},
            "dcold": {{ "pick": "random" }}, "dwarm": {{ "pick": "random" }}
          }},
          "bindings": [
            {{ "match": {{ "model": "{MODEL}", "uncached_tokens": {{ "max": 2048 }} }},
              "plan": "pd-pair", "profile": {{ "prefill": "warm", "decode": "dwarm" }} }},
            {{ "plan": "pd-pair", "profile": {{ "prefill": "cold", "decode": "dcold" }} }}
          ]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a policy document");
    let served = Controller::served_catalog(StageRegistry::builtin());
    let applied = AppliedSpec::validate_in(&document, &served, &[]).expect("validates");
    let store = Arc::new(MemoryStore::new());
    let workers = WorkerObjects::new(Arc::clone(&store));
    store.lend_cache_indexes(workers.cache_indexes());
    let (objects, tables) = (workers.holder(), workers.kv_tables());
    store.apply(applied).expect("above the unbound start");
    let add = |name: &str, role| {
        let key = format!("http://{name}:8000");
        written_ready(
            &store,
            &objects,
            WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                role,
                wire_modes: WireModes::HTTP,
                models: vec![MODEL.to_owned()],
                dp_size: 1,
                signals: Signals {
                    events: true,
                    ..Signals::default()
                },
                ..WorkerFacts::default()
            },
        )
    };
    let prefill = add("p0", Role::Prefill);
    let _decode = add("d0", Role::Decode);
    let head: Vec<u64> = (1..=128).collect();
    assert_eq!(
        stored_chain(&tables, prefill, 1, &head),
        BatchOutcome::Applied
    );
    store.set_term(1);

    let mut asked = frame(7, 7);
    asked.decode_later = true;
    let facts = asked.facts.as_mut().expect("facts");
    facts.phase = proto::Phase::Prefill.into();
    facts.block_hashes = (1..=128).chain(1_001..=1_128).collect();
    facts.hash_kind = proto::HashKind::Token.into();
    facts.block_size = 16;
    facts.prompt_tokens = 4_096;
    let request = Checked::new(asked.clone()).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (shared, mut count) = (Shared::default(), SampleCount::default());
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let lease = store.deciding(|world| {
        let engine = world.spec().engine();
        let mut filed_lease = None;
        let _ = shared
            .sampled((0, 1), &mut count, engine, &taken, || {
                let (decision, booked) = frame_decision::decide_pair(
                    &store,
                    world,
                    &objects,
                    &taken,
                    &mut frames,
                    &loads,
                    &own,
                )
                .expect("the engine decides");
                let filed = frame_decision::filing::issue_pair(
                    &store, world, &objects, &taken, 1, &decision, booked,
                )
                .expect("filed")
                .expect("pick");
                filed_lease = Some(filed.0);
                Ok((1, decision, None))
            })
            .expect("sampled");
        filed_lease.expect("lease")
    });
    let seats = shared.samples.get().expect("samples");
    let record = seats[0]
        .lock()
        .find(1, GATEWAY, fingerprint(&[7]))
        .expect("pair kept");
    assert_eq!(record.binding, Some(0), "pair binding from estimate");

    let hand = open(&store, GATEWAY);
    let sent_prefill = proto::Dispatched {
        lease_id: lease.id.0,
        side: proto::Side::Prefill.into(),
        target_index: 0,
        since_decision_micros: 0,
    };
    lifecycle::dispatched(&store, &hand, &sent_prefill, now).expect("dispatched");
    let mut decode_asked = asked;
    decode_asked.request_id = vec![8];
    decode_asked.decode_later = false;
    decode_asked.decode_of = Some(lease.id.0);
    let facts = decode_asked.facts.as_mut().expect("facts");
    facts.phase = proto::Phase::Decode.into();
    facts.block_hashes = (9_001..=9_256).collect();
    let decode_req = Checked::new(decode_asked).expect("decode frame");
    let held = store.held_pair(GATEWAY, lease.id).expect("held pair");
    let taken = taken_at(&decode_req, GATEWAY, (now, now), None);
    store.deciding(|world| {
        let engine = world.spec().engine();
        shared
            .sampled((0, 1), &mut count, engine, &taken, || {
                let (decision, _) = frame_decision::decide_decode(
                    &store,
                    world,
                    &objects,
                    &taken,
                    held,
                    &mut frames,
                    &loads,
                    &own,
                )
                .expect("decode decides");
                Ok((1, decision, None))
            })
            .expect("decode sampled")
    });
    let decode_record = seats[0]
        .lock()
        .find(1, GATEWAY, fingerprint(&[8]))
        .expect("decode kept");
    assert_eq!(
        decode_record.binding,
        Some(0),
        "decode_again keeps binding 0 from stored estimate"
    );
}

#[test]
fn a_rejected_deferred_override_samples_against_its_warm_binding() {
    use crate::engine::decision::{ShedReason, PROFILE_OVERRIDE};

    let build = |generation: u64, with_turns: bool| {
        let turns = if with_turns {
            r#", "turns": { "pick": "random" }"#
        } else {
            ""
        };
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": {generation},
              "explain": {{ "sample": 1 }},
              "plans": {{ "pd-pair": {{ "decode": "after-prefill" }} }},
              "profiles": {{
                "cold": {{ "pick": "random" }}, "warm": {{ "pick": "random" }},
                "dcold": {{ "pick": "random" }}, "dwarm": {{ "pick": "random" }}{turns}
              }},
              "bindings": [
                {{ "match": {{ "model": "{MODEL}", "uncached_tokens": {{ "min": 2048 }} }},
                  "plan": "pd-pair", "profile": {{ "prefill": "cold", "decode": "dcold" }} }},
                {{ "plan": "pd-pair", "profile": {{ "prefill": "warm", "decode": "dwarm" }},
                  "override": "allowed" }}
              ]
            }}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a policy document");
        let served = Controller::served_catalog(StageRegistry::builtin());
        AppliedSpec::validate_in(&document, &served, &[]).expect("validates")
    };
    let store = Arc::new(MemoryStore::new());
    let workers = WorkerObjects::new(Arc::clone(&store));
    store.lend_cache_indexes(workers.cache_indexes());
    let (objects, tables) = (workers.holder(), workers.kv_tables());
    store
        .apply(build(1, true))
        .expect("above the unbound start");
    let add = |name: &str, role| {
        let key = format!("http://{name}:8000");
        written_ready(
            &store,
            &objects,
            WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                role,
                wire_modes: WireModes::HTTP,
                models: vec![MODEL.to_owned()],
                dp_size: 1,
                signals: Signals {
                    events: true,
                    ..Signals::default()
                },
                ..WorkerFacts::default()
            },
        )
    };
    let prefill = add("p0", Role::Prefill);
    let _decode = add("d0", Role::Decode);
    let head: Vec<u64> = (1..=256).collect();
    assert_eq!(
        stored_chain(&tables, prefill, 1, &head),
        BatchOutcome::Applied
    );
    store.set_term(1);

    let mut asked = frame(11, 11);
    asked.decode_later = true;
    asked.named_profile = b"turns".to_vec();
    let facts = asked.facts.as_mut().expect("facts");
    facts.phase = proto::Phase::Prefill.into();
    facts.block_hashes = (1..=256).collect();
    facts.hash_kind = proto::HashKind::Token.into();
    facts.block_size = 16;
    facts.prompt_tokens = 4_096;
    let request = Checked::new(asked.clone()).expect("checked");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (shared, mut count) = (Shared::default(), SampleCount::default());
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let lease = store.deciding(|world| {
        let engine = world.spec().engine();
        let mut filed_lease = None;
        let _ = shared
            .sampled((0, 1), &mut count, engine, &taken, || {
                let (decision, booked) = frame_decision::decide_pair(
                    &store,
                    world,
                    &objects,
                    &taken,
                    &mut frames,
                    &loads,
                    &own,
                )
                .expect("the engine decides");
                let filed = frame_decision::filing::issue_pair(
                    &store, world, &objects, &taken, 1, &decision, booked,
                )
                .expect("filed")
                .expect("pick");
                filed_lease = Some(filed.0);
                Ok((1, decision, None))
            })
            .expect("sampled");
        filed_lease.expect("lease")
    });
    let seats = shared.samples.get().expect("samples");
    let prefill_record = seats[0]
        .lock()
        .find(1, GATEWAY, fingerprint(&[11]))
        .expect("prefill kept");
    assert_eq!(
        prefill_record.binding,
        Some(1),
        "warm prefill hits fallback binding 1"
    );

    let hand = open(&store, GATEWAY);
    let sent_prefill = proto::Dispatched {
        lease_id: lease.id.0,
        side: proto::Side::Prefill.into(),
        target_index: 0,
        since_decision_micros: 0,
    };
    lifecycle::dispatched(&store, &hand, &sent_prefill, now).expect("dispatched");
    store
        .apply(build(2, false))
        .expect("reloaded without turns");

    let mut decode_asked = asked;
    decode_asked.request_id = vec![12];
    decode_asked.decode_later = false;
    decode_asked.decode_of = Some(lease.id.0);
    decode_asked.named_profile = b"turns".to_vec();
    let facts = decode_asked.facts.as_mut().expect("facts");
    facts.phase = proto::Phase::Decode.into();
    let decode_req = Checked::new(decode_asked).expect("decode frame");
    let held = store.held_pair(GATEWAY, lease.id).expect("held pair");
    assert!(held.held_tokens > 0, "warm pair keeps non-zero held_tokens");
    let taken = taken_at(&decode_req, GATEWAY, (now, now), None);
    let (_, decision, _) = store.deciding(|world| {
        let engine = world.spec().engine();
        shared
            .sampled((0, 1), &mut count, engine, &taken, || {
                let (decision, _) = frame_decision::decide_decode(
                    &store,
                    world,
                    &objects,
                    &taken,
                    held,
                    &mut frames,
                    &loads,
                    &own,
                )
                .expect("decode decides");
                Ok((2, decision, None))
            })
            .expect("decode sampled")
    });
    let shed = match decision {
        Decision::Shed(shed) => Some((shed.reason, shed.emptied_by)),
        _ => None,
    };
    assert_eq!(
        shed,
        Some((ShedReason::PolicyDeclined, PROFILE_OVERRIDE)),
        "removed override declines deferred decode"
    );
    let decode_record = seats[0]
        .lock()
        .find(2, GATEWAY, fingerprint(&[12]))
        .expect("declined decode sampled");
    assert_eq!(
        decode_record.binding,
        Some(1),
        "rejected deferred override must sample against warm binding 1, not cold binding 0"
    );
}

#[tokio::test]
async fn an_unsampled_served_decision_lays_out_no_rings() {
    let mut bed = leading([]);
    let answer = bed.ask(frame(1, 1)).await;
    assert!(matches!(outcome(&answer), Outcome::Pick(_)));
    assert!(bed.deciders.explain(1, GATEWAY, &[1]).is_none());
    assert!(bed.deciders.shared.samples.get().is_none());
    assert_eq!(bed.script.readers.lock().len(), 2);
}

#[tokio::test]
async fn a_kept_served_decision_is_filed_under_its_deciders_instant() {
    const LATER: Duration = Duration::from_millis(250);
    let mut document = PolicySpec::preset("random").expect("a preset");
    document.generation = 1;
    document.explain.sample = 1;
    let mut bed = bed(Some(applied(&document)), true, (1, 8), [Step::At(LATER)]);
    let answer = bed.ask(frame(1, 1)).await;
    assert!(matches!(outcome(&answer), Outcome::Pick(_)));
    let record = bed.deciders.explain(answer.term, GATEWAY, &[1]);
    let record = record.expect("the kept decision");
    assert_eq!(record.at, bed.script.taken + LATER);
}

#[test]
fn a_served_decision_that_keeps_no_record_answers_during_a_read() {
    let mut document = PolicySpec::preset("random").expect("a preset");
    document.generation = 1;
    document.explain.sample = 2;
    let mut bed = bed(Some(applied(&document)), true, (1, 8), []);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("the case's runtime");
    for id in 1..=2 {
        runtime.block_on(bed.ask(frame(id, 1)));
    }

    let shared = Arc::clone(&bed.deciders.shared);
    let rings = shared.samples.get().expect("the ring of the first sample");
    let _read = rings[0].lock();
    let answer = runtime.block_on(bed.ask(frame(3, 1)));
    assert!(matches!(outcome(&answer), Outcome::Pick(_)));
}

#[tokio::test]
async fn a_new_term_restarts_the_served_sample_count() {
    let mut document = PolicySpec::preset("random").expect("a preset");
    document.generation = 1;
    document.explain.sample = 2;
    let mut bed = bed(Some(applied(&document)), true, (1, 8), []);
    let first = bed.ask(frame(1, 1)).await;
    assert!(matches!(outcome(&first), Outcome::Pick(_)));

    assert!(bed.elector.release().expect("the release"));
    assert_eq!(
        bed.elector.tick(bed.script.taken).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
    bed.store.set_term(2);
    let answer = bed.ask(frame(2, 1)).await;
    assert_eq!(answer.term, 2);
    assert!(matches!(outcome(&answer), Outcome::Pick(_)));
    assert!(bed.deciders.explain(2, GATEWAY, &[2]).is_none());
}
