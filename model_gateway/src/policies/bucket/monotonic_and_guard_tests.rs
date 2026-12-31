use std::{
    sync::{mpsc, Arc},
    thread,
    time::{Duration, SystemTime},
};

use openai_protocol::model_card::ModelCard;
use smg_worker::identity::basic::WorkerType;

use super::*;
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

fn prefill_worker_for_model(url: &str, model: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Prefill)
            .model(ModelCard::new(model))
            .build(),
    )
}

#[test]
fn removed_worker_post_process_does_not_drift_load_total() {
    let mut bucket = Bucket::new(1_000);
    let w1 = "http://w1:8000".to_string();
    let w2 = "http://w2:8000".to_string();
    let unknown = "http://never-listed:8000".to_string();
    bucket.init_prefill_worker_urls(vec![w1.clone(), w2.clone()]);
    assert!(bucket.remove_prefill_worker_url(&w2));

    bucket.post_process_request(500, w2.clone());
    bucket.post_process_request(300, unknown);
    assert_eq!(
        bucket.get_total_load(),
        0,
        "unknown or removed prefill URLs must not inflate load_total"
    );
    assert!(bucket.request_list.is_empty());
    assert!(!bucket.chars_per_url.lock().contains_key(&w2));

    bucket.post_process_request(250, w1.clone());
    assert_eq!(bucket.get_total_load(), 250);
    assert_eq!(bucket.chars_per_url.lock().get(&w1), Some(&250));
    assert_eq!(bucket.request_list.len(), 1);

    let t0 = bucket.request_list[0].recorded_at;
    let wall = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    // A removed-URL call after the window expires still drains stale requests without adding load.
    bucket.post_process_request_at(100, w2, t0 + Duration::from_millis(1_001), wall);
    assert_eq!(bucket.get_total_load(), 0);
    assert_eq!(bucket.chars_per_url.lock().get(&w1), Some(&0));
    assert!(bucket.request_list.is_empty());
}

#[test]
fn monotonic_window_expiry_ignores_future_wall_clock_timestamp() {
    let mut bucket = Bucket::new(1_000);
    let w1 = "http://w1:8000".to_string();
    let w2 = "http://w2:8000".to_string();
    bucket.init_prefill_worker_urls(vec![w1.clone(), w2.clone()]);

    bucket.post_process_request(120, w1.clone());
    let t0 = bucket.request_list[0].recorded_at;
    let future_wall = SystemTime::UNIX_EPOCH + Duration::from_secs(4_000_000_000);
    bucket.request_list[0].request.timestamp = future_wall;
    bucket.post_process_request_at(80, w2.clone(), t0 + Duration::from_millis(100), future_wall);

    // Wall clock jumps backward relative to recorded SequencerRequest::timestamp,
    // while monotonic elapsed time is still within the 1,000 ms window (exact boundary inclusive).
    let backward_wall = future_wall - Duration::from_secs(3_600);
    bucket.post_process_request_at(
        50,
        w1.clone(),
        t0 + Duration::from_millis(1_000),
        backward_wall,
    );
    assert_eq!(
        bucket.get_total_load(),
        250,
        "backward wall-clock step must not wipe live entries in the monotonic window"
    );
    assert_eq!(bucket.request_list.len(), 3);
    assert_eq!(bucket.chars_per_url.lock().get(&w1), Some(&170));
    assert_eq!(bucket.chars_per_url.lock().get(&w2), Some(&80));
    let first_req: &SequencerRequest = &bucket.request_list[0].request;
    assert_eq!(first_req.char_cnt, 120);
    assert_eq!(first_req.timestamp, future_wall);
    assert_eq!(first_req.prefill_worker_url, w1);

    // Advancing strictly past the 1,000 ms window expires the first entry (t0) while keeping later ones.
    bucket.post_process_request_at(
        30,
        w2.clone(),
        t0 + Duration::from_millis(1_001),
        backward_wall,
    );
    assert_eq!(bucket.request_list.len(), 3);
    assert_eq!(bucket.get_total_load(), 160);
    assert_eq!(bucket.chars_per_url.lock().get(&w1), Some(&50));
    assert_eq!(bucket.chars_per_url.lock().get(&w2), Some(&110));

    // Advancing past all prior entries drains them together in a single lock acquisition.
    bucket.post_process_request_at(
        40,
        w1.clone(),
        t0 + Duration::from_millis(3_000),
        backward_wall,
    );
    assert_eq!(bucket.request_list.len(), 1);
    assert_eq!(bucket.get_total_load(), 40);
    assert_eq!(bucket.chars_per_url.lock().get(&w1), Some(&40));
    assert_eq!(bucket.chars_per_url.lock().get(&w2), Some(&0));
}

#[test]
fn concurrent_boundary_adjustment_and_init_on_same_shard_complete_without_deadlock() {
    let policy = Arc::new(BucketPolicy::with_config(BucketConfig {
        bucket_adjust_interval_secs: 3600,
        ..Default::default()
    }));

    let model_a = "model-shard-a".to_string();
    let workers_a = vec![
        prefill_worker_for_model("http://a1:8000", &model_a),
        prefill_worker_for_model("http://a2:8000", &model_a),
    ];
    // Inserting more distinct model keys than DashMap shards guarantees writes to `model_a`'s shard.
    let other_count = thread::available_parallelism()
        .map_or(32, |n| n.get())
        .next_power_of_two()
        * 8;
    let other_workers: Vec<Arc<dyn Worker>> = (0..other_count)
        .map(|i| prefill_worker_for_model(&format!("http://b{i}:8000"), &format!("model-b-{i}")))
        .collect();
    policy.init_prefill_worker_urls(&workers_a);

    // Direct lock-drop proof: while `bucket_a.write()` is held and `adjust_all_boundaries` blocks
    // waiting on `bucket_a.write()`, inserting keys across every DashMap shard must not block.
    let bucket_a = {
        let entry = policy.buckets.get(&model_a).expect("model_a bucket");
        Arc::clone(entry.value())
    };
    let held_write = bucket_a.write();

    let (adjust_started_tx, adjust_started_rx) = mpsc::channel();
    let (adjust_done_tx, adjust_done_rx) = mpsc::channel();
    let buckets_for_adjust = Arc::clone(&policy.buckets);
    let adjust_thread = thread::spawn(move || {
        let _ = adjust_started_tx.send(());
        adjust_all_boundaries(&buckets_for_adjust);
        let _ = adjust_done_tx.send(());
    });
    adjust_started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("adjust thread started");
    for _ in 0..64 {
        thread::yield_now();
    }

    let (init_done_tx, init_done_rx) = mpsc::channel();
    let policy_for_init = Arc::clone(&policy);
    let other_clone = other_workers.clone();
    let init_thread = thread::spawn(move || {
        policy_for_init.init_prefill_worker_urls(&other_clone);
        let _ = init_done_tx.send(());
    });

    let init_result = init_done_rx.recv_timeout(Duration::from_secs(5));
    drop(held_write);
    adjust_done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("adjust_all_boundaries finished once write guard dropped");
    adjust_thread.join().expect("adjust thread joined");
    init_result
        .expect("init_prefill_worker_urls on same DashMap shard must not block on bucket.write()");
    init_thread.join().expect("init thread joined");
    assert_eq!(policy.buckets.len(), other_count + 1);

    // Multi-thread concurrent stress across same-shard models behind a 10 s deadline.
    let (stress_tx, stress_rx) = mpsc::channel();
    let policy_stress = Arc::clone(&policy);
    let workers_b = vec![
        Arc::clone(&other_workers[0]),
        prefill_worker_for_model("http://b0-alt:8000", "model-b-0"),
    ];
    let stress_driver = thread::spawn(move || {
        let workers_a_alt = vec![
            prefill_worker_for_model("http://a1:8000", &model_a),
            prefill_worker_for_model("http://a3:8000", &model_a),
        ];
        let text = "a".repeat(64);
        thread::scope(|scope| {
            for _ in 0..2 {
                let buckets = Arc::clone(&policy_stress.buckets);
                scope.spawn(move || {
                    for _ in 0..100 {
                        adjust_all_boundaries(&buckets);
                    }
                });
            }
            let p1 = Arc::clone(&policy_stress);
            let wa = &workers_a;
            let wa_alt = &workers_a_alt;
            let wb = &workers_b;
            let txt = &text;
            scope.spawn(move || {
                for i in 0..100 {
                    p1.init_prefill_worker_urls(if i % 2 == 0 { wa } else { wa_alt });
                    p1.init_prefill_worker_urls(wb);
                    let _ = p1.select_worker(
                        wb,
                        &SelectWorkerInfo {
                            request_text: Some(txt),
                            ..Default::default()
                        },
                    );
                }
            });
        });
        let _ = stress_tx.send(());
    });

    stress_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("concurrent same-shard adjustment + init stress finished within 10s");
    stress_driver.join().expect("stress driver joined");
}

#[test]
fn request_list_enforces_cap_without_drifting_load_totals() {
    let mut bucket = Bucket::new(60_000);
    let w1 = "http://w1:8000".to_string();
    let w2 = "http://w2:8000".to_string();
    bucket.init_prefill_worker_urls(vec![w1.clone(), w2.clone()]);

    bucket.post_process_request(10, w1.clone());
    let now_mono = bucket.request_list[0].recorded_at;
    let now_wall = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    for i in 1..(MAX_REQUEST_LIST_LEN + 2) {
        let url = if i % 2 == 0 { w1.clone() } else { w2.clone() };
        bucket.post_process_request_at(10, url, now_mono, now_wall);
    }
    assert_eq!(bucket.request_list.len(), MAX_REQUEST_LIST_LEN);
    let expected_total = MAX_REQUEST_LIST_LEN * 10;
    assert_eq!(bucket.get_total_load(), expected_total);
    let per_url_sum: usize = bucket.chars_per_url.lock().values().sum();
    assert_eq!(per_url_sum, expected_total);

    // Unknown URL at cap must neither evict live entries nor change load_total.
    bucket.post_process_request_at(999, "http://gone:8000".to_string(), now_mono, now_wall);
    assert_eq!(bucket.request_list.len(), MAX_REQUEST_LIST_LEN);
    assert_eq!(bucket.get_total_load(), expected_total);
}

#[test]
fn adjust_boundary_splits_by_accumulated_class_load() {
    let mut bucket = Bucket::new(60_000);
    let w1 = "http://w1:8000".to_string();
    let w2 = "http://w2:8000".to_string();
    bucket.init_prefill_worker_urls(vec![w1.clone(), w2.clone()]);

    // Total load = 10*10 + 20 + 30 + 40 = 190 -> share = 95, so w1 must cut right at size 10.
    for _ in 0..10 {
        bucket.post_process_request(10, w1.clone());
    }
    for size in [20, 30, 40] {
        bucket.post_process_request(size, w2.clone());
    }
    bucket.adjust_boundary();
    let ranges: Vec<(String, [usize; 2])> = bucket
        .boundary
        .iter()
        .map(|b| (b.url.clone(), b.range))
        .collect();
    assert_eq!(ranges, [(w1, [0, 10]), (w2, [11, usize::MAX])]);
}
