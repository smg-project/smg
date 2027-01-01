use super::*;

#[test]
fn a_patch_merges_the_labels_and_replaces_the_overload_block() {
    let mut standing = full().facts;
    standing.labels.insert("zone".to_owned(), "west".to_owned());
    let request = proto::PatchWorkerRequest {
        labels: [
            ("tier".to_owned(), "silver".to_owned()),
            ("lane".to_owned(), "b".to_owned()),
        ]
        .into(),
        remove_labels: vec!["policy".to_owned(), "absent".to_owned()],
        overload: Some(proto::OverloadThresholds {
            queue_limit: Some(12),
            kv_usage_permille: None,
        }),
        ..Default::default()
    };
    let made = patch(&request, &standing)
        .expect("a patch in order")
        .expect("a patch that changes the row");
    assert_eq!(
        made.labels,
        Some(BTreeMap::from([
            ("lane".to_owned(), "b".to_owned()),
            ("tier".to_owned(), "silver".to_owned()),
            ("zone".to_owned(), "west".to_owned()),
        ]))
    );
    assert_eq!(made.priority, None);
    assert_eq!(
        made.overload,
        Some(Overload {
            kv_usage_permille: Overload::default().kv_usage_permille,
            waiting_requests: Some(12),
        })
    );
}

#[test]
fn a_patch_that_changes_nothing_is_none_and_a_label_both_set_and_removed_is_refused() {
    let mut standing = full().facts;
    standing.overload.waiting_requests = Some(12);
    let stating = |queue_limit| proto::PatchWorkerRequest {
        labels: [("tier".to_owned(), "gold".to_owned())].into(),
        remove_labels: vec!["absent".to_owned()],
        overload: Some(proto::OverloadThresholds {
            queue_limit: Some(queue_limit),
            kv_usage_permille: Some(875),
        }),
        ..Default::default()
    };
    assert_eq!(patch(&stating(12), &standing), Ok(None));
    let empty = proto::PatchWorkerRequest::default();
    assert_eq!(patch(&empty, &standing), Ok(None));
    let made = patch(&stating(13), &standing).expect("a patch in order");
    assert_eq!(
        made.map(|patch| (patch.labels, patch.overload)),
        Some((
            None,
            Some(Overload {
                kv_usage_permille: Some(875),
                waiting_requests: Some(13),
            })
        ))
    );

    let both = proto::PatchWorkerRequest {
        labels: [("tier".to_owned(), "silver".to_owned())].into(),
        remove_labels: vec!["tier".to_owned()],
        ..Default::default()
    };
    assert_eq!(
        patch(&both, &standing).map_err(|refused| refused.path),
        Err("remove_labels")
    );
    let over = proto::PatchWorkerRequest {
        overload: Some(proto::OverloadThresholds {
            queue_limit: None,
            kv_usage_permille: Some(4_000),
        }),
        ..Default::default()
    };
    assert_eq!(
        patch(&over, &standing).map_err(|refused| refused.path),
        Err("overload.kv_usage_permille")
    );
}

#[test]
fn a_patch_is_held_to_the_bounds_of_the_row_it_would_make() {
    type Asking = fn(usize) -> proto::PatchWorkerRequest;
    let keyed = |labels: Vec<(String, String)>| proto::PatchWorkerRequest {
        labels: labels.into_iter().collect(),
        ..Default::default()
    };
    let cases: [(&str, usize, &str, Asking); 5] = [
        (
            "labels",
            KEY_BYTES,
            "a label's key is at most 128 bytes",
            |bytes| proto::PatchWorkerRequest {
                labels: [(text(bytes), String::new())].into(),
                ..Default::default()
            },
        ),
        (
            "labels",
            VALUE_BYTES,
            "a label's value is at most 4096 bytes",
            |bytes| proto::PatchWorkerRequest {
                labels: [("k".to_owned(), text(bytes))].into(),
                ..Default::default()
            },
        ),
        (
            "labels",
            LABELS,
            "a row holds at most 128 labels",
            |count| {
                let labels = (0..count).map(|n| (n.to_string(), String::new()));
                proto::PatchWorkerRequest {
                    labels: labels.collect(),
                    ..Default::default()
                }
            },
        ),
        (
            "remove_labels",
            LABELS,
            "a patch removes at most 128 labels",
            |count| {
                let remove_labels = (0..count).map(|n| n.to_string()).collect();
                proto::PatchWorkerRequest {
                    remove_labels,
                    ..Default::default()
                }
            },
        ),
        (
            "remove_labels",
            KEY_BYTES,
            "a label's key is at most 128 bytes",
            |bytes| proto::PatchWorkerRequest {
                remove_labels: vec![text(bytes)],
                ..Default::default()
            },
        ),
    ];
    let bare = facts(&spec(), None).expect("a bare row");
    for (path, bound, why, asking) in cases {
        assert!(patch(&asking(bound), &bare).is_ok(), "{path} at {bound}");
        assert_eq!(
            patch(&asking(bound + 1), &bare).map(|_| ()),
            Err(refused(path, why)),
            "{path} past {bound}"
        );
        assert!(why.contains(&bound.to_string()), "{why}");
    }
    let both = proto::PatchWorkerRequest {
        labels: [("0".to_owned(), String::new())].into(),
        remove_labels: (0..=LABELS).map(|n| n.to_string()).collect(),
        ..Default::default()
    };
    assert_eq!(
        patch(&both, &bare).map(|_| ()),
        Err(refused(
            "remove_labels",
            "a patch removes at most 128 labels"
        ))
    );
    let mut crowded = bare.clone();
    crowded.labels = (0..LABELS)
        .map(|n| (n.to_string(), String::new()))
        .collect();
    let more = keyed(vec![("more".to_owned(), String::new())]);
    assert_eq!(
        patch(&more, &crowded).map(|_| ()),
        Err(refused("labels", "a row holds at most 128 labels"))
    );
    let swap = proto::PatchWorkerRequest {
        remove_labels: vec!["0".to_owned()],
        ..more
    };
    assert!(patch(&swap, &crowded).is_ok_and(|made| made.is_some()));
    // The row whole: a label of 500 bytes under a one-byte key adds 509.
    let near = facts(&weighing(ROW_BYTES - 509), None).expect("a row under its bound");
    let filling = |bytes| keyed(vec![("p".to_owned(), text(bytes))]);
    let made = patch(&filling(500), &near).expect("a row at its bound");
    let mut after = near.clone();
    after.labels = made
        .and_then(|patch| patch.labels)
        .expect("the labels moved");
    assert_eq!(weight(&after), ROW_BYTES);
    assert_eq!(
        patch(&filling(501), &near).map(|_| ()),
        Err(refused(
            "labels",
            "a row is at most 16384 bytes on the wire"
        ))
    );
    // The policy label is told twice, as a label and under its own
    // field: one of 246 bytes on a row with none adds 510.
    let under = facts(&weighing(ROW_BYTES - 510), None).expect("a row under its bound");
    let policy = |bytes| keyed(vec![("policy".to_owned(), text(bytes))]);
    let made = patch(&policy(246), &under).expect("a row at its bound");
    let mut after = under.clone();
    after.labels = made
        .and_then(|patch| patch.labels)
        .expect("the labels moved");
    assert_eq!(weight(&after), ROW_BYTES);
    assert_eq!(
        patch(&policy(247), &under).map(|_| ()),
        Err(refused(
            "labels",
            "a row is at most 16384 bytes on the wire"
        ))
    );
    let brim = facts(&weighing(ROW_BYTES), None).expect("a row at its bound");
    let block = proto::PatchWorkerRequest {
        overload: Some(proto::OverloadThresholds {
            queue_limit: Some(u32::MAX),
            kv_usage_permille: Some(1_000),
        }),
        ..Default::default()
    };
    let made = patch(&block, &brim).expect("a patch in order");
    let stated = WorkerFacts {
        overload: made.and_then(|patch| patch.overload).expect("the block"),
        ..brim
    };
    let mut widest = row(&WorkerRow {
        id: WorkerId(u64::MAX),
        facts: stated.clone(),
        status: WorkerStatus::Ready,
        revision: u64::MAX,
        ..full()
    });
    widest.incarnation = u64::MAX;
    assert_eq!(widest.encoded_len(), ROW_BYTES);
    let again = proto::WorkerSpec {
        overload: block.overload,
        ..weighing(ROW_BYTES)
    };
    assert!(facts(&again, Some(&stated)).is_ok_and(|made| made == stated));
    let other = keyed(vec![("a".to_owned(), "b".repeat(VALUE_BYTES))]);
    assert!(patch(&other, &stated).is_ok_and(|made| made.is_some()));
}

#[test]
fn patch_rejects_reserved_internal_label_and_preserves_provenance_at_limits() {
    let bare = facts(&spec(), None).expect("bare row");
    let set_forged = proto::PatchWorkerRequest {
        labels: [(
            "smg.internal/discovered_window".to_owned(),
            "max_num_seqs=64".to_owned(),
        )]
        .into(),
        ..Default::default()
    };
    assert!(
        patch(&set_forged, &bare).is_err(),
        "patch must reject setting smg.internal/ labels"
    );
    let remove_forged = proto::PatchWorkerRequest {
        remove_labels: vec!["smg.internal/discovered_window".to_owned()],
        ..Default::default()
    };
    assert!(
        patch(&remove_forged, &bare).is_err(),
        "patch must reject removing smg.internal/ labels"
    );

    let mut discovered = bare.clone();
    discovered
        .labels
        .insert("dp_size".to_owned(), "2".to_owned());
    discovered
        .labels
        .insert("max_num_seqs".to_owned(), "64".to_owned());
    for i in 0..126 {
        discovered.labels.insert(format!("u{i}"), "v".to_owned());
    }
    discovered.labels.insert(
        "smg.internal/discovered_window".to_owned(),
        "max_num_seqs=64".to_owned(),
    );

    use super::super::{carried, maker_weight, room};

    let maker = Registrant::provider("discovery", &discovered.key).expect("maker");
    assert!(carried(&discovered).is_ok());
    assert!(room(&discovered, &discovered.labels, &maker, "row").is_ok());

    let unrelated = proto::PatchWorkerRequest {
        labels: [("u0".to_owned(), "updated".to_owned())].into(),
        ..Default::default()
    };
    let patched = patch(&unrelated, &discovered)
        .expect("unrelated patch at 128 user labels must fit")
        .expect("label changed");
    assert_eq!(
        patched
            .labels
            .as_ref()
            .and_then(|l| l.get("smg.internal/discovered_window"))
            .map(String::as_str),
        Some("max_num_seqs=64")
    );

    let same_window = proto::PatchWorkerRequest {
        labels: [("max_num_seqs".to_owned(), "64".to_owned())].into(),
        ..Default::default()
    };
    let overridden = patch(&same_window, &discovered)
        .expect("patching window label succeeds")
        .expect("clearing discovery provenance is a change");
    assert!(
        !overridden
            .labels
            .expect("labels")
            .contains_key("smg.internal/discovered_window"),
        "explicit window patch must clear discovery provenance"
    );

    // Exact 16 KiB wire row + discovered_window (3 wire bytes) fits room()/patch() and stays <= ROW_BYTES.
    let brim_spec = weighing(ROW_BYTES - 3);
    let mut brim = facts(&brim_spec, None).expect("brim row");
    brim.labels
        .insert("max_num_seqs".to_owned(), "64".to_owned());
    let over = super::super::weight(&brim, &brim.labels) + 3 - ROW_BYTES;
    if let Some(val) = brim.labels.get_mut("a") {
        val.truncate(val.len() - over);
    }
    brim.labels.insert(
        "smg.internal/discovered_window".to_owned(),
        "max_num_seqs=64".to_owned(),
    );
    assert_eq!(super::super::weight(&brim, &brim.labels), ROW_BYTES);
    assert!(carried(&brim).is_ok());
    let same_size = proto::PatchWorkerRequest {
        labels: [("a".to_owned(), "b".repeat(brim.labels["a"].len()))].into(),
        ..Default::default()
    };
    let made = patch(&same_size, &brim)
        .expect("exact 16 KiB grouped patch fits")
        .expect("label changed");
    let mut patched_brim = brim.clone();
    patched_brim.labels = made.labels.expect("labels");
    let mut widest_brim = row(&WorkerRow {
        id: WorkerId(u64::MAX),
        facts: patched_brim,
        status: WorkerStatus::Ready,
        revision: u64::MAX,
        ..full()
    });
    widest_brim.incarnation = u64::MAX;
    widest_brim.overload = Some(proto::OverloadThresholds {
        queue_limit: Some(u32::MAX),
        kv_usage_permille: Some(1_000),
    });
    assert_eq!(widest_brim.encoded_len(), ROW_BYTES);

    let provider_brim = weighing(ROW_BYTES - maker_weight(&maker) - 3);
    let mut pfacts = facts(&provider_brim, None).expect("provider brim");
    pfacts
        .labels
        .insert("max_num_seqs".to_owned(), "64".to_owned());
    let pover =
        super::super::weight(&pfacts, &pfacts.labels) + maker_weight(&maker) + 3 - ROW_BYTES;
    if let Some(val) = pfacts.labels.get_mut("a") {
        val.truncate(val.len() - pover);
    }
    pfacts.labels.insert(
        "smg.internal/discovered_window".to_owned(),
        "max_num_seqs=64".to_owned(),
    );
    assert!(room(&pfacts, &pfacts.labels, &maker, "row").is_ok());
    let pwidest = row(&WorkerRow {
        id: WorkerId(u64::MAX),
        facts: pfacts,
        status: WorkerStatus::Ready,
        revision: u64::MAX,
        maker,
        ..full()
    });
    assert!(pwidest.encoded_len() <= ROW_BYTES);
}

#[test]
fn discovered_window_provenance_keeps_emitted_row_within_wire_limits() {
    use std::{collections::HashMap, sync::Arc};

    use openai_protocol::model_card::ModelCard;
    use smg_worker::{
        identity::{basic::Worker, builder::BasicWorkerBuilder},
        load::capacity::serving_window_sum,
        registry::WorkerRegistry,
        worker::{ConnectionMode, WorkerSpec, WorkerStatus as ObjectStatus, WorkerType},
    };

    let sum_of = |w: Arc<dyn Worker>| {
        let reg = WorkerRegistry::<crate::worker_host::Members>::new();
        reg.register(w);
        serving_window_sum(&reg, 0)
    };
    let build_grouped = |url: &str, extra: Vec<(String, String)>| {
        let mut s = WorkerSpec::new(url.to_owned());
        s.worker_type = WorkerType::Regular;
        s.connection_mode = ConnectionMode::Http;
        s.dp_size = Some(2);
        s.models = vec![ModelCard::new("model-a")].into();
        s.labels.insert("dp_size".to_owned(), "2".to_owned());
        s.labels.insert("max_num_seqs".to_owned(), "64".to_owned());
        for (k, v) in extra {
            s.labels.insert(k, v);
        }
        <BasicWorkerBuilder>::from_spec(s)
            .discovered_labels(HashMap::from([
                ("dp_size".to_owned(), "2".to_owned()),
                ("max_num_seqs".to_owned(), "64".to_owned()),
            ]))
            .status(ObjectStatus::Ready)
            .build()
    };

    // 128 user labels + provenance must emit <= 128 wire labels and <= 16 KiB on the wire.
    let extra_126: Vec<_> = (0..126)
        .map(|i| (format!("u{i}"), "v".to_owned()))
        .collect();
    let f128 =
        crate::worker_host::facts(&build_grouped("http://dp-wire-128:8000", extra_126), None);
    let stored_128 = WorkerRow {
        id: WorkerId(u64::MAX),
        facts: f128,
        status: WorkerStatus::Ready,
        revision: u64::MAX,
        ..full()
    };
    let emitted_128 = row(&stored_128);
    assert_eq!(emitted_128.labels.len(), LABELS);
    assert!(!emitted_128
        .labels
        .contains_key("smg.internal/discovered_window"));
    assert_eq!(emitted_128.discovered_window, 1);
    assert!(emitted_128.encoded_len() <= ROW_BYTES);
    let decoded = proto::WorkerRow::decode(emitted_128.encode_to_vec().as_slice()).expect("decode");
    let replicated = told_row(&decoded, Instant::now()).expect("told_row");
    assert_eq!(sum_of(crate::worker_host::object(&replicated)), Some(128));

    // Exact 16 KiB wire row with provenance fits, 1 byte past is refused, emitted size == ROW_BYTES.
    let brim_spec = weighing(ROW_BYTES - 3);
    let mut brim = facts(&brim_spec, None).expect("brim row");
    brim.dp_size = 2;
    brim.labels.insert("dp_size".to_owned(), "2".to_owned());
    brim.labels
        .insert("max_num_seqs".to_owned(), "64".to_owned());
    let trim = super::super::weight(&brim, &brim.labels) + 3 - ROW_BYTES;
    if let Some(val) = brim.labels.get_mut("a") {
        val.truncate(val.len() - trim);
    }
    brim.labels.insert(
        "smg.internal/discovered_window".to_owned(),
        "max_num_seqs=64".to_owned(),
    );
    let same_size = proto::PatchWorkerRequest {
        labels: [("a".to_owned(), "b".repeat(brim.labels["a"].len()))].into(),
        ..Default::default()
    };
    let made = patch(&same_size, &brim)
        .expect("exact bound fits")
        .expect("changed");
    let mut patched = brim.clone();
    patched.labels = made.labels.expect("labels");
    let mut widest = row(&WorkerRow {
        id: WorkerId(u64::MAX),
        facts: patched,
        status: WorkerStatus::Ready,
        revision: u64::MAX,
        ..full()
    });
    widest.incarnation = u64::MAX;
    widest.overload = Some(proto::OverloadThresholds {
        queue_limit: Some(u32::MAX),
        kv_usage_permille: Some(1_000),
    });
    assert_eq!(widest.encoded_len(), ROW_BYTES);
    assert!(widest.labels.len() <= LABELS);
    let decoded_brim = proto::WorkerRow::decode(widest.encode_to_vec().as_slice()).expect("decode");
    let rep_brim = told_row(&decoded_brim, Instant::now()).expect("told_row");
    assert_eq!(sum_of(crate::worker_host::object(&rep_brim)), Some(128));

    let one_over = proto::PatchWorkerRequest {
        labels: [("a".to_owned(), "b".repeat(brim.labels["a"].len() + 1))].into(),
        ..Default::default()
    };
    assert_eq!(
        patch(&one_over, &brim).map(|_| ()),
        Err(refused(
            "labels",
            "a row is at most 16384 bytes on the wire"
        ))
    );
}

#[test]
fn removing_absent_window_alias_preserves_discovered_window_provenance() {
    use std::collections::HashMap;

    use openai_protocol::model_card::ModelCard;
    use smg_worker::{
        identity::builder::BasicWorkerBuilder,
        load::capacity::serving_window_sum,
        registry::WorkerRegistry,
        worker::{ConnectionMode, WorkerSpec, WorkerStatus as ObjectStatus, WorkerType},
    };

    let sum_of = |f: WorkerFacts| {
        let reg = WorkerRegistry::<crate::worker_host::Members>::new();
        let ready = WorkerRow {
            facts: f,
            status: WorkerStatus::Ready,
            ..full()
        };
        reg.register(crate::worker_host::object(&ready));
        serving_window_sum(&reg, 0)
    };
    let build_with = |key: &str, val: &str| {
        let mut s = WorkerSpec::new("http://dp-alias:8000".to_owned());
        s.worker_type = WorkerType::Regular;
        s.connection_mode = ConnectionMode::Http;
        s.dp_size = Some(2);
        s.models = vec![ModelCard::new("model-a")].into();
        s.labels.insert("dp_size".to_owned(), "2".to_owned());
        s.labels.insert(key.to_owned(), val.to_owned());
        let built = <BasicWorkerBuilder>::from_spec(s)
            .discovered_labels(HashMap::from([
                ("dp_size".to_owned(), "2".to_owned()),
                (key.to_owned(), val.to_owned()),
            ]))
            .status(ObjectStatus::Ready)
            .build();
        crate::worker_host::facts(&built, None)
    };

    let standing = build_with("max_num_seqs", "64");
    let remove_absent = proto::PatchWorkerRequest {
        remove_labels: vec!["max_running_requests".to_owned()],
        ..Default::default()
    };
    assert!(
        patch(&remove_absent, &standing)
            .expect("valid patch")
            .is_none(),
        "removing absent window alias must be a no-op and preserve provenance"
    );
    assert_eq!(sum_of(standing.clone()), Some(128));

    // Adding a lower-precedence alias keeps discovered max_num_seqs; removing max_num_seqs clears it.
    let add_lower = proto::PatchWorkerRequest {
        labels: [("max_running_requests".to_owned(), "32".to_owned())].into(),
        ..Default::default()
    };
    let mut with_lower = standing;
    with_lower.labels = patch(&add_lower, &with_lower)
        .expect("ok")
        .expect("changed")
        .labels
        .expect("labels");
    assert_eq!(sum_of(with_lower.clone()), Some(128));
    let drop_recorded = proto::PatchWorkerRequest {
        remove_labels: vec!["max_num_seqs".to_owned()],
        ..Default::default()
    };
    let mut after_drop = with_lower;
    after_drop.labels = patch(&drop_recorded, &after_drop)
        .expect("ok")
        .expect("changed")
        .labels
        .expect("labels");
    assert_eq!(sum_of(after_drop), Some(32));

    // Adding a higher-precedence alias changes the selected window and clears provenance.
    let lower_disc = build_with("max_running_requests", "64");
    let add_higher = proto::PatchWorkerRequest {
        labels: [("max_num_seqs".to_owned(), "64".to_owned())].into(),
        ..Default::default()
    };
    let mut overridden = lower_disc;
    overridden.labels = patch(&add_higher, &overridden)
        .expect("ok")
        .expect("changed")
        .labels
        .expect("labels");
    assert_eq!(sum_of(overridden), Some(64));
}
