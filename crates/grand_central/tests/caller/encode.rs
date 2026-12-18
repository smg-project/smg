//! One placement uses a generation's three lists to name the pair and each item's encoder.
//! Only the first attempt can carry items. The example sends them once in item order before
//! the pair. Without items, placement skips encoder selection and needs no encoder.
//!
//! As in the gateway's `assign_encode_workers`, the item key is its content hash alone.
//! The gateway's sticky map pins a session by model and pair role, subject to its in-flight
//! cap, whether or not the request carries items. The map never sees an item.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use http::{HeaderMap, HeaderValue};
use smg_grand_central::{
    document::{
        AppliedSpec, Assignment, DecodePick, LoadMetricSetting, ModeSettings, PolicySettings,
        PolicySpec, RoutingSettings, ScoreSpec,
    },
    engine::{Identity, ShedReason, Unplaced},
    stages::StageRegistry,
};
use smg_worker::{
    identity::basic::Worker,
    worker::{WorkerStatus, WorkerType},
};
use tokio::time::sleep;

use crate::{
    pair::{self, decode, prefill, sends, typed, PLAIN},
    program::{encode_settings, pair_settings, settings, Answer, Asked, Plan},
    served,
    single::{taken, Heard, Hears},
    started_as, under, under_encode, under_pairs, url, workers, MODEL,
};

fn encoder(at: usize) -> String {
    format!("http://encode-{at}:8000")
}

/// Counts and indices below assume prefill, decode, then encoder order.
fn fleet(prefills: usize, decodes: usize, encoders: usize) -> Vec<Arc<dyn Worker>> {
    let encoders = (0..encoders).map(|at| typed(&encoder(at), WorkerType::Encode));
    let pairs = pair::fleet(prefills, decodes);
    pairs.into_iter().chain(encoders).collect()
}

fn carrying<'a>(keys: &'a [Identity<'a>]) -> Asked<'a> {
    Asked {
        items: keys,
        ..PLAIN
    }
}

#[test]
fn an_item_goes_to_its_encoder_ahead_of_its_pair() {
    let fleet = fleet(2, 2, 3);
    let (program, _loads, _task) = under_encode(PolicySettings::RoundRobin, &fleet, served);
    let keys = [Identity::plain("item-a")];
    let answers: Vec<Answer> = (0..4).map(|_| program.serve(&carrying(&keys))).collect();
    let kept = answers[0].sent[0].clone();
    for answer in &answers {
        assert_eq!((answer.status, answer.sent.len()), (200, 3), "{answer:?}");
        assert_eq!(answer.sent[0], kept, "one content keeps one encoder");
        assert!(kept.contains("encode"), "{answer:?}");
        assert!(answer.sent[1].contains("prefill"), "{answer:?}");
        assert!(answer.sent[2].contains("decode"), "{answer:?}");
    }
    let times = sends(&answers);
    let sides = [prefill(0), prefill(1), decode(0), decode(1)];
    let mut expected = BTreeMap::from([(kept.as_str(), 4)]);
    expected.extend(sides.iter().map(|side| (side.as_str(), 2)));
    assert_eq!(times, expected, "each side of the pair takes its turn");

    let keys = [Identity::plain("item-a"), Identity::plain("item-b")];
    let answer = program.serve(&carrying(&keys));
    assert_eq!((answer.status, answer.sent.len()), (200, 4), "{answer:?}");
    assert_eq!(answer.sent[0], kept, "the first item's encoder");
    assert!(answer.sent[1].contains("encode"), "{answer:?}");

    let spread: BTreeSet<String> = (0..16)
        .map(|content| {
            let key = format!("content-{content}");
            let keys = [Identity::plain(&key)];
            program.serve(&carrying(&keys)).sent.swap_remove(0)
        })
        .collect();
    assert!(spread.len() > 1, "sixteen contents on one encoder");
}

#[test]
fn a_request_with_no_item_is_placed_as_its_pair() {
    for encoders in [2, 0] {
        let fleet = fleet(1, 1, encoders);
        let (program, _loads, _task) = under_encode(PolicySettings::RoundRobin, &fleet, served);
        let answer = program.serve(&PLAIN);
        assert_eq!(
            answer,
            Answer {
                sent: vec![prefill(0), decode(0)],
                status: 200,
                unplaced: None,
            },
            "over {encoders} encoders"
        );
    }
}

const KEY_HEADER: &str = "x-smg-routing-key";

fn keyed(key: &str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    let value = HeaderValue::from_str(key).expect("a header's value");
    headers.insert(KEY_HEADER, value);
    headers
}

/// The manual session rule pins the header key separately for each side of the pair.
/// At `cap` in-flight requests for that key on a worker, its side can pick again.
/// With `fewest`, each side picks by lowest in-flight count instead of rotating.
fn pinned(cap: u16, fewest: bool) -> AppliedSpec {
    let sides = if fewest {
        "power_of_two"
    } else {
        "round_robin"
    };
    let document = PolicySpec::epd_presets("consistent_hashing", sides, sides);
    let mut document = document.expect("the presets");
    if fewest {
        for side in ["prefill", "decode"] {
            let profile = document.profiles.get_mut(side).expect("the side's profile");
            profile.pick = "count-first".into();
        }
    }
    let mut stock = PolicySpec::preset("manual").expect("a built-in preset");
    let ruled = stock.sessions.get_mut("manual").expect("the stock rule");
    (ruled.inflight_cap, ruled.assignment) = (cap, Assignment::MinLoad);
    document.sessions = stock.sessions;
    document.bindings[0].sessions = stock.bindings[0].sessions.take();
    document.view.headers.push(KEY_HEADER.to_owned());
    AppliedSpec::validate(&document).expect("the document validates")
}

/// Without a key the pair still rotates under this spec.
#[test]
fn a_key_keeps_its_pair_with_an_item_and_with_none() {
    let fleet = fleet(3, 3, 2);
    let spec = pinned(u16::MAX, false);
    let (program, _loads, _task) = started_as(Plan::Encode, spec, &fleet, served);
    let headers = keyed("session-7");
    let keys = [Identity::plain("item-a")];
    let with_item = Asked {
        headers: Some(&headers),
        ..carrying(&keys)
    };
    let bare = Asked {
        headers: Some(&headers),
        ..PLAIN
    };
    let first = program.serve(&with_item);
    assert_eq!((first.status, first.sent.len()), (200, 3), "{first:?}");
    let pair = &first.sent[1..];
    for _ in 0..4 {
        assert_eq!(&program.serve(&with_item).sent[1..], pair, "with an item");
        assert_eq!(program.serve(&bare).sent, pair, "with no item");
    }
    let turns: BTreeSet<Vec<String>> = (0..6).map(|_| program.serve(&PLAIN).sent).collect();
    assert!(turns.len() > 1, "a request with no key takes its turn");
}

/// Match the gateway's `STICKY_INFLIGHT_CAP` per key and worker. Picking by fewest requests
/// keeps the busy prefill from winning the handoff again. The decode stays below its cap.
#[test]
fn the_third_request_of_a_key_leaves_its_pinned_prefill_under_a_cap_of_two() {
    const KEY: &str = "session-7";
    let fleet = fleet(3, 3, 2);
    let (program, _loads, _task) = started_as(Plan::Encode, pinned(2, true), &fleet, served);
    let headers = keyed(KEY);
    let keys = [Identity::plain("item-a")];
    let asked = Asked {
        headers: Some(&headers),
        ..carrying(&keys)
    };
    let first = program.serve(&asked);
    assert_eq!((first.status, first.sent.len()), (200, 3), "{first:?}");
    assert_eq!(program.serve(&asked).sent, first.sent, "under the cap");
    let held = fleet.iter().find(|worker| worker.url() == first.sent[1]);
    let held = held.expect("the key's prefill");
    for _ in 0..2 {
        held.increment_load();
        held.increment_routing_key_load(KEY);
    }
    let third = program.serve(&asked);
    assert_eq!((third.status, third.sent.len()), (200, 3), "{third:?}");
    assert_ne!(third.sent[1], first.sent[1], "another prefill");
    assert_eq!(third.sent[2], first.sent[2], "the key's decode");
}

#[test]
fn an_item_goes_by_its_content_whatever_the_requests_key() {
    let fleet = fleet(2, 2, 3);
    let (program, _loads, _task) = started_as(Plan::Encode, pinned(2, false), &fleet, served);
    let encoder_of = |headers: Option<&HeaderMap>, content: &str| {
        let keys = [Identity::plain(content)];
        let answer = program.serve(&Asked {
            headers,
            ..carrying(&keys)
        });
        assert_eq!((answer.status, answer.sent.len()), (200, 3), "{answer:?}");
        answer.sent[0].clone()
    };
    let kept = encoder_of(None, "item-a");
    for key in ["session-7", "session-8", "session-9"] {
        assert_eq!(encoder_of(Some(&keyed(key)), "item-a"), kept, "{key}");
    }
    let session = keyed("session-7");
    let spread: BTreeSet<String> = (0..16)
        .map(|content| encoder_of(Some(&session), &format!("content-{content}")))
        .collect();
    assert!(spread.len() > 1, "sixteen contents on one encoder");
}

fn manual() -> PolicySettings {
    PolicySettings::Manual {
        eviction_interval_secs: 60,
        max_idle_secs: 14_400,
        assignment_mode: Assignment::MinLoad,
    }
}

/// The gateway permits manual assignment on both pair roles but excludes it for encoders.
/// New and absent keys use the configured assignment even when an existing key stays pinned.
#[test]
fn the_manual_policy_places_an_encode_requests_pair_by_its_key() {
    let fleet = fleet(3, 3, 3);
    let (program, _loads, _task) = under_encode(manual(), &fleet, served);
    let (session, other) = (keyed("session-7"), keyed("session-8"));
    let keys = [Identity::plain("item-a")];
    let with_item = Asked {
        headers: Some(&session),
        ..carrying(&keys)
    };
    let bare = Asked {
        headers: Some(&session),
        ..PLAIN
    };
    let first = program.serve(&with_item);
    assert_eq!((first.status, first.sent.len()), (200, 3), "{first:?}");
    let pair = &first.sent[1..];
    for worker in &fleet {
        if pair.iter().any(|sent| worker.url() == *sent) {
            worker.increment_load();
        }
    }
    for _ in 0..4 {
        assert_eq!(program.serve(&with_item).sent, first.sent, "with an item");
        assert_eq!(program.serve(&bare).sent, pair, "with no item");
    }
    let stranger = Asked {
        headers: Some(&other),
        ..carrying(&keys)
    };
    for (asked, who) in [(stranger, "another key"), (carrying(&keys), "no key")] {
        let answer = program.serve(&asked);
        assert_eq!((answer.status, answer.sent.len()), (200, 3), "{who}");
        assert_eq!(answer.sent[0], first.sent[0], "{who}: one content");
        assert_ne!(answer.sent[1], pair[0], "{who}: a lighter prefill");
        assert_ne!(answer.sent[2], pair[1], "{who}: a lighter decode");
    }
}

/// With multiple routers, the gateway mounts the three-sided router in every mode.
/// Its encode policy defaults to `consistent_hashing` when unspecified.
#[test]
fn many_routers_place_an_item_in_every_mode_that_plans_three_sides() {
    let keys = [Identity::plain("item-a")];
    let many_routers = |one_router: RoutingSettings| RoutingSettings {
        enable_igw: true,
        ..one_router
    };
    let started = |said: &RoutingSettings, fleet: &[Arc<dyn Worker>]| {
        let document = said.policy_document();
        let document = document.expect("the settings have a document");
        let spec = AppliedSpec::validate(&document).expect("the document validates");
        started_as(Plan::Encode, spec, fleet, served)
    };
    let manual_sides = RoutingSettings {
        mode: ModeSettings::PrefillDecode {
            prefill_policy: Some(manual()),
            decode_policy: Some(manual()),
        },
        ..settings(PolicySettings::RoundRobin)
    };
    for one_router in [
        settings(PolicySettings::RoundRobin),
        pair_settings(PolicySettings::RoundRobin),
        manual_sides,
    ] {
        let mode = format!("{:?}", one_router.mode);
        let fleet = fleet(1, 1, 1);
        let (program, _loads, _task) = started(&many_routers(one_router), &fleet);
        assert_eq!(
            program.serve(&carrying(&keys)),
            Answer {
                sent: vec![encoder(0), prefill(0), decode(0)],
                status: 200,
                unplaced: None,
            },
            "{mode}"
        );
        assert_eq!(
            program.serve(&PLAIN),
            Answer {
                sent: vec![prefill(0), decode(0)],
                status: 200,
                unplaced: None,
            },
            "{mode}"
        );
    }

    // A view allows one block size, so the conflicting sizes here force a pair-only plan.
    let over = |blocks: usize| {
        let mut policy = PolicySettings::of_label("cache_aware").expect("a label's policy");
        if let PolicySettings::CacheAware { block_size, .. } = &mut policy {
            *block_size = blocks;
        }
        policy
    };
    let fallen = many_routers(RoutingSettings {
        mode: ModeSettings::PrefillDecode {
            prefill_policy: Some(over(16)),
            decode_policy: Some(over(16)),
        },
        ..settings(over(32))
    });
    let fleet = fleet(1, 1, 1);
    let (program, _loads, _task) = started(&fallen, &fleet);
    let answer = program.serve(&carrying(&keys));
    assert!(answer.sent.is_empty(), "{answer:?}");
    assert!(
        matches!(
            answer.unplaced,
            Some(Unplaced::Shed {
                reason: ShedReason::PolicyDeclined,
                emptied_by: "binding",
                ..
            })
        ),
        "{answer:?}"
    );
}

/// For items, the classic router reports unavailable if no encoder exists or a capable one
/// exists but none is available. Missing vision, producer role or media can give distinct errors.
#[test]
fn an_encoder_that_cannot_be_sent_to_takes_no_item() {
    let fleet = fleet(1, 1, 3);
    let (program, _loads, _task) = under_encode(PolicySettings::RoundRobin, &fleet, served);
    let keys = [Identity::plain("item-a")];
    let first = program.serve(&carrying(&keys));
    assert_eq!((first.status, first.sent.len()), (200, 3), "{first:?}");
    let down = fleet.iter().find(|worker| worker.url() == first.sent[0]);
    down.expect("the item's encoder")
        .set_status(WorkerStatus::NotReady);
    let moved = program.serve(&carrying(&keys));
    assert_eq!((moved.status, moved.sent.len()), (200, 3), "{moved:?}");
    assert!(moved.sent[0].contains("encode"), "{moved:?}");
    assert_ne!(moved.sent[0], first.sent[0], "another encoder");

    for encoder in &fleet[2..] {
        encoder.set_status(WorkerStatus::NotReady);
    }
    let refused = || Answer {
        sent: Vec::new(),
        status: 503,
        unplaced: Some(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "encoders",
            retry_after_secs: 1,
            side: None,
        }),
    };
    assert_eq!(program.serve(&carrying(&keys)), refused());
    assert_eq!(program.serve(&PLAIN).status, 200, "no item, no encoder");

    let none = self::fleet(1, 1, 0);
    let (program, _loads, _task) = under_encode(PolicySettings::RoundRobin, &none, served);
    assert_eq!(program.serve(&carrying(&keys)), refused(), "no encoder");
}

/// The gateway marks a failed encode dispatch before the pair as non-retryable. When items
/// launch alongside the pair, failure is also final, with 502 unless a typed verdict applies.
#[test]
fn an_encoder_that_fails_is_the_requests_answer_and_no_side_is_sent() {
    let fleet = fleet(2, 2, 3);
    let sends = |worker: &dyn Worker| match worker.worker_type() {
        WorkerType::Encode => 502,
        _ => 200,
    };
    let (program, _loads, _task) = under_encode(PolicySettings::RoundRobin, &fleet, sends);
    let keys = [Identity::plain("item-a")];
    let answer = program.serve(&carrying(&keys));
    let kept = answer.sent[0].clone();
    assert!(kept.contains("encode"), "{answer:?}");
    assert_eq!(
        answer,
        Answer {
            sent: vec![kept],
            status: 502,
            unplaced: None,
        },
        "one send: the item's encoder, and no attempt behind its failure"
    );
    assert_eq!(program.serve(&PLAIN).status, 200, "no item, no encoder");

    // All items still go out. The first failure wins regardless of later replies.
    let fleet = self::fleet(1, 1, 3);
    let failing = Arc::new(Mutex::new(String::new()));
    let fails = Arc::clone(&failing);
    let sends = move |worker: &dyn Worker| {
        let failing = fails.lock().expect("no case panicked");
        if worker.url() == *failing {
            502
        } else {
            200
        }
    };
    let (program, _loads, _task) = under_encode(PolicySettings::RoundRobin, &fleet, sends);
    let first = program.serve(&carrying(&keys)).sent.swap_remove(0);
    let elsewhere = (0..16).map(|content| format!("content-{content}"));
    let elsewhere = elsewhere.into_iter().find(|key| {
        let keys = [Identity::plain(key)];
        program.serve(&carrying(&keys)).sent[0] != first
    });
    let other = elsewhere.expect("a content of another encoder");
    let second = program.serve(&carrying(&[Identity::plain(&other)]));
    let second = second.sent[0].clone();
    failing.lock().expect("no case panicked").clone_from(&first);
    let two = [Identity::plain("item-a"), Identity::plain(&other)];
    let answer = program.serve(&carrying(&two));
    assert_eq!(
        answer,
        Answer {
            sent: vec![first, second],
            status: 502,
            unplaced: None,
        },
        "both items go out once, and the first one's failure is the answer"
    );
}

/// As in the gateway, a pair retry marks just the prefill and decode tried. The first
/// dispatch already launched the encode jobs.
#[test]
fn a_retry_behind_a_failed_side_states_no_item_and_sends_none() {
    let fleet = fleet(1, 2, 2);
    let failing = decode(0);
    let sends = move |worker: &dyn Worker| if worker.url() == failing { 502 } else { 200 };
    let (program, _loads, _task) = under_encode(PolicySettings::RoundRobin, &fleet, sends);
    let keys = [Identity::plain("item-a")];
    let answers: Vec<Answer> = (0..2).map(|_| program.serve(&carrying(&keys))).collect();
    assert!(answers.iter().all(|answer| answer.status == 200));
    let kept = answers[0].sent[0].clone();
    assert!(kept.contains("encode"), "{answers:?}");
    let asked_again: Vec<&Answer> = answers
        .iter()
        .filter(|answer| answer.sent.len() > 3)
        .collect();
    let [answer] = asked_again[..] else {
        panic!("one of the two requests meets the failing decode: {answers:?}");
    };
    assert_eq!(
        answer.sent,
        [kept, prefill(0), decode(0), prefill(0), decode(1)],
        "the item goes out once, and the retry is its pair alone"
    );
}

/// Both sides count the request under its key from placement through the last send here.
/// As in the gateway, the encoder counts it only during the item send, without the key.
#[test]
fn an_items_encoder_is_counted_while_its_send_runs_and_under_no_key() {
    const KEY: &str = "session-7";
    let fleet = fleet(1, 1, 1);
    let counted = Arc::new(Mutex::new(Vec::new()));
    let (counts, read) = (Arc::clone(&counted), fleet.clone());
    let sends = move |_: &dyn Worker| {
        let running: Vec<(usize, usize)> = read
            .iter()
            .map(|worker| (worker.load(), worker.routing_key_inflight(KEY)))
            .collect();
        counts.lock().expect("no case panicked").push(running);
        200
    };
    // Expose the key header in the view so the pair's policy can read it and placement names it.
    let settings = encode_settings(PolicySettings::ConsistentHashing);
    let document = settings.policy_document();
    let mut document = document.expect("the settings have a document");
    document.view.headers.push("x-smg-routing-key".to_owned());
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let (program, _loads, _task) = started_as(Plan::Encode, spec, &fleet, sends);
    let mut headers = HeaderMap::new();
    let value = HeaderValue::from_str(KEY).expect("a header's value");
    headers.insert("x-smg-routing-key", value);
    let keys = [Identity::plain("item-a")];
    let asked = Asked {
        headers: Some(&headers),
        ..carrying(&keys)
    };
    let answer = program.serve(&asked);
    assert_eq!(
        answer,
        Answer {
            sent: vec![encoder(0), prefill(0), decode(0)],
            status: 200,
            unplaced: None,
        }
    );
    let counted = counted.lock().expect("no case panicked");
    let (encoding, behind) = ((1, 0), (0, 0));
    let pair = [(1, 1), (1, 1)];
    assert_eq!(
        counted.as_slice(),
        [
            vec![pair[0], pair[1], encoding],
            vec![pair[0], pair[1], behind],
            vec![pair[0], pair[1], behind],
        ],
        "at the item's send, the prefill's and the decode's"
    );
    let after: Vec<usize> = fleet.iter().map(|worker| worker.load()).collect();
    assert_eq!(after, [0, 0, 0], "every guard ended with the request");
}

#[test]
fn an_item_stated_to_a_program_that_routes_to_no_encoder_is_read_by_no_one() {
    let keys = [Identity::plain("item-a")];
    let pairs = pair::fleet(1, 1);
    let (program, _loads, _task) = under_pairs(PolicySettings::RoundRobin, &pairs, served);
    let answer = program.serve(&carrying(&keys));
    assert_eq!(
        (answer.status, &answer.sent),
        (200, &vec![prefill(0), decode(0)])
    );

    let single = workers(1);
    let (program, _loads, _task) = under(PolicySettings::RoundRobin, &single, served);
    let answer = program.serve(&carrying(&keys));
    assert_eq!((answer.status, &answer.sent), (200, &vec![url(0)]));
}

/// Callers may state items only with all three encode lists. Without a generation, omit
/// items to get the ordinary no-endpoint refusal instead of a caller error.
#[test]
fn an_item_for_a_model_with_no_worker_is_refused_as_a_request_with_none_is() {
    let keys = [Identity::plain("item-a")];
    let no_worker = || Answer {
        sent: Vec::new(),
        status: 503,
        unplaced: Some(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "none",
            retry_after_secs: 1,
            side: None,
        }),
    };
    let (program, _loads, _task) = under_encode(PolicySettings::RoundRobin, &[], served);
    assert_eq!(program.serve(&PLAIN), no_worker());
    assert_eq!(program.serve(&carrying(&keys)), no_worker());

    let fleet = fleet(1, 1, 1);
    let (program, _loads, _task) = under_encode(PolicySettings::RoundRobin, &fleet, served);
    assert_eq!(program.serve(&carrying(&keys)).status, 200);
    for worker in &fleet {
        assert!(program.leave(worker.url()), "a worker that joined leaves");
    }
    assert!(program.published(MODEL).is_none(), "no generation is left");
    assert_eq!(program.serve(&carrying(&keys)), no_worker());
}

/// Encoders have no lease. If an item fails, both issued sides are released without dispatch.
#[tokio::test(start_paused = true)]
async fn the_engine_hears_the_pair_of_an_encode_request_and_no_encoder() {
    let heard = Heard::default();
    let kept = Arc::clone(&heard);
    let mut stages = StageRegistry::builtin();
    let added = stages.scorer("hears", move || Box::new(Hears(Arc::clone(&kept))));
    added.expect("a free name");
    let settings = encode_settings(PolicySettings::RoundRobin);
    let document = settings.policy_document();
    let mut document = document.expect("the settings have a document");
    let profile = document.profiles.get_mut("decode");
    let profile = profile.expect("the decode side's profile");
    profile.score.push(ScoreSpec::from("hears"));
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let spec = spec.expect("the stages hold the scorer");
    let fails = Arc::new(AtomicBool::new(false));
    let (next, went) = (Arc::clone(&fails), Arc::clone(&heard));
    let sends = move |worker: &dyn Worker| {
        let mut words = went.lock().expect("no case panicked");
        words.push("went out".to_owned());
        let encoder = *worker.worker_type() == WorkerType::Encode;
        if encoder && next.swap(false, Ordering::Relaxed) {
            502
        } else {
            200
        }
    };
    let (program, _loads, task) = started_as(Plan::Encode, spec, &fleet(1, 1, 1), sends);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(task);
    sleep(Duration::from_millis(1)).await;
    let told = taken(&heard);
    assert_eq!(told.len(), 3, "each worker's join: {told:?}");

    let keys = [Identity::plain("item-a")];
    assert_eq!(program.serve(&carrying(&keys)).status, 200);
    let served = [
        "issued Prefill",
        "issued Decode",
        "went out",
        "dispatched Prefill",
        "dispatched Decode",
        "went out",
        "completed Prefill 200 Ok",
        "went out",
        "completed Decode 200 Ok",
    ];
    assert_eq!(taken(&heard), served);

    fails.store(true, Ordering::Relaxed);
    let answer = program.serve(&carrying(&keys));
    assert_eq!((answer.status, answer.sent.len()), (502, 1));
    let given_up = [
        "issued Prefill",
        "issued Decode",
        "went out",
        "released Prefill Abandoned",
        "released Decode Abandoned",
    ];
    assert_eq!(taken(&heard), given_up);
    task.abort();
}

/// The new generation must supply the encoder list and its matching encode facts.
#[test]
fn an_encode_request_is_placed_over_the_generation_that_stands() {
    let fleet = fleet(1, 1, 2);
    let (program, _loads, _task) = under_encode(PolicySettings::RoundRobin, &fleet, served);
    let before = program.published(MODEL).expect("the model's generation");
    let keys = [Identity::plain("item-a")];
    let first = program.serve(&carrying(&keys));
    assert_eq!((first.status, first.sent.len()), (200, 3), "{first:?}");

    assert!(
        program.leave(&first.sent[0]),
        "an encoder that joined leaves"
    );
    let after = program.published(MODEL).expect("the model's generation");
    assert!(!Arc::ptr_eq(&before, &after), "the next generation");
    let left: BTreeSet<String> = (0..8)
        .map(|content| {
            let key = format!("content-{content}");
            let keys = [Identity::plain(&key)];
            program.serve(&carrying(&keys)).sent.swap_remove(0)
        })
        .collect();
    assert_eq!(left.len(), 1, "the one encoder that is left: {left:?}");
    assert!(!left.contains(&first.sent[0]), "{left:?}");

    let joined = encoder(2);
    assert!(program.join(typed(&joined, WorkerType::Encode)));
    let both: BTreeSet<String> = (0..16)
        .map(|content| {
            let key = format!("content-{content}");
            let keys = [Identity::plain(&key)];
            program.serve(&carrying(&keys)).sent.swap_remove(0)
        })
        .collect();
    assert!(both.contains(&joined), "the encoder that joined: {both:?}");
}

/// On this first attempt, the second ask includes the item and all three lists. The engine
/// reads only the pair's lists. The classic router keeps the decode picked with the prefill.
#[test]
fn an_encode_requests_decode_is_asked_again_behind_its_prefills_answer() {
    let fewest = PolicySettings::PowerOfTwo {
        load_metric: LoadMetricSetting::LeastRequests,
    };
    let settings = RoutingSettings {
        mode: ModeSettings::EncodePrefillDecode {
            encode_policy: None,
            prefill_policy: None,
            decode_policy: Some(fewest),
        },
        ..settings(PolicySettings::RoundRobin)
    };
    let document = settings.policy_document();
    let mut document = document.expect("the settings have a document");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let fleet = fleet(1, 2, 1);
    let (idle, busy) = (Arc::clone(&fleet[1]), &fleet[2]);
    busy.increment_load();
    let sends = move |worker: &dyn Worker| {
        if *worker.worker_type() == WorkerType::Prefill {
            (0..3).for_each(|_| idle.increment_load());
        }
        200
    };
    let (program, _loads, _task) = started_as(Plan::Encode, spec, &fleet, sends);
    let program = program.in_turn();
    let keys = [Identity::plain("item-a")];
    let answer = program.serve(&carrying(&keys));
    assert_eq!(
        answer,
        Answer {
            sent: vec![encoder(0), prefill(0), decode(1)],
            status: 200,
            unplaced: None,
        },
        "the item once, the prefill, and the decode the second ask names"
    );
}
