use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread,
    time::Duration,
};

use dashmap::try_result::TryResult;
use openai_protocol::model_card::ModelCard;
use smg_worker::{identity::basic::WorkerType, test_support::no_health_check};

use super::*;
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

fn prefill_worker_for_model(url: &str, model: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Prefill)
            .model(ModelCard::new(model))
            .health_config(no_health_check())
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
    bucket.post_process_request_at(100, w2, t0 + Duration::from_millis(1_001));
    assert_eq!(bucket.get_total_load(), 0);
    assert_eq!(bucket.chars_per_url.lock().get(&w1), Some(&0));
    assert!(bucket.request_list.is_empty());
}

#[test]
fn monotonic_window_expiry_uses_exact_boundary_and_drains_in_order() {
    let mut bucket = Bucket::new(1_000);
    let w1 = "http://w1:8000".to_string();
    let w2 = "http://w2:8000".to_string();
    bucket.init_prefill_worker_urls(vec![w1.clone(), w2.clone()]);

    bucket.post_process_request(120, w1.clone());
    let t0 = bucket.request_list[0].recorded_at;
    bucket.post_process_request_at(80, w2.clone(), t0 + Duration::from_millis(100));

    // Exact 1,000 ms boundary stays inside the window (strictly `>` expires).
    bucket.post_process_request_at(50, w1.clone(), t0 + Duration::from_millis(1_000));
    assert_eq!(bucket.get_total_load(), 250);
    assert_eq!(bucket.request_list.len(), 3);
    assert_eq!(bucket.chars_per_url.lock().get(&w1), Some(&170));
    assert_eq!(bucket.chars_per_url.lock().get(&w2), Some(&80));
    assert_eq!(bucket.request_list[0].char_cnt, 120);
    assert_eq!(bucket.request_list[0].recorded_at, t0);
    assert_eq!(bucket.request_list[0].prefill_worker_url, w1);

    // Strictly past 1,000 ms expires the first entry while keeping later entries.
    bucket.post_process_request_at(30, w2.clone(), t0 + Duration::from_millis(1_001));
    assert_eq!(bucket.request_list.len(), 3);
    assert_eq!(bucket.get_total_load(), 160);
    assert_eq!(bucket.chars_per_url.lock().get(&w1), Some(&50));
    assert_eq!(bucket.chars_per_url.lock().get(&w2), Some(&110));

    // Advancing past all prior entries drains them together under one lock.
    bucket.post_process_request_at(40, w1.clone(), t0 + Duration::from_millis(3_000));
    assert_eq!(bucket.request_list.len(), 1);
    assert_eq!(bucket.get_total_load(), 40);
    assert_eq!(bucket.chars_per_url.lock().get(&w1), Some(&40));
    assert_eq!(bucket.chars_per_url.lock().get(&w2), Some(&0));
}

#[test]
fn re_registered_worker_live_load_survives_stale_capacity_eviction_and_expiry() {
    let mut bucket = Bucket::new(60_000);
    let a = "http://worker-a:8000".to_string();
    let b = "http://worker-b:8000".to_string();
    bucket.init_prefill_worker_urls(vec![a.clone(), b.clone()]);

    bucket.post_process_request(100, a.clone());
    let t0 = bucket.request_list[0].recorded_at;
    assert!(bucket.remove_prefill_worker_url(&a));
    assert!(!bucket.member_gens.contains_key(&a));

    bucket.init_prefill_worker_urls(vec![a.clone(), b.clone()]);
    bucket.post_process_request_at(40, a.clone(), t0 + Duration::from_millis(10));
    for _ in 0..(MAX_REQUEST_LIST_LEN - 1) {
        bucket.post_process_request_at(10, b.clone(), t0 + Duration::from_millis(20));
    }

    assert_eq!(bucket.request_list.len(), MAX_REQUEST_LIST_LEN);
    assert_eq!(bucket.request_list.front().unwrap().char_cnt, 40);
    assert_eq!(
        bucket.chars_per_url.lock().get(&a),
        Some(&40),
        "evicting stale pre-removal booking must not subtract from re-registered worker's live load"
    );
    let expected_b = (MAX_REQUEST_LIST_LEN - 1) * 10;
    assert_eq!(bucket.chars_per_url.lock().get(&b), Some(&expected_b));
    assert_eq!(bucket.get_total_load(), 40 + expected_b);

    let mut expiry_bucket = Bucket::new(1_000);
    let c = "http://worker-c:8000".to_string();
    expiry_bucket.init_prefill_worker_urls(vec![a.clone(), b.clone()]);
    expiry_bucket.post_process_request_at(100, a.clone(), t0);
    expiry_bucket.init_prefill_worker_urls(vec![b.clone()]);
    assert!(!expiry_bucket.member_gens.contains_key(&a));
    expiry_bucket.init_prefill_worker_urls(vec![a.clone(), b.clone()]);
    expiry_bucket.post_process_request_at(40, a.clone(), t0 + Duration::from_millis(500));

    expiry_bucket.post_process_request_at(25, b.clone(), t0 + Duration::from_millis(1_001));
    assert_eq!(expiry_bucket.request_list.len(), 2);
    assert_eq!(expiry_bucket.chars_per_url.lock().get(&a), Some(&40));
    assert_eq!(expiry_bucket.chars_per_url.lock().get(&b), Some(&25));
    assert_eq!(expiry_bucket.get_total_load(), 65);

    expiry_bucket.init_prefill_worker_urls(vec![a.clone(), b.clone(), c.clone()]);
    expiry_bucket.post_process_request_at(15, c.clone(), t0 + Duration::from_millis(2_500));
    assert_eq!(expiry_bucket.chars_per_url.lock().get(&a), Some(&0));
    assert_eq!(expiry_bucket.chars_per_url.lock().get(&b), Some(&0));
    assert_eq!(expiry_bucket.chars_per_url.lock().get(&c), Some(&15));
    assert_eq!(expiry_bucket.get_total_load(), 15);

    let mut uwc_bucket = Bucket::new(1_000);
    uwc_bucket.init_prefill_worker_urls(vec![a.clone(), b.clone()]);
    uwc_bucket.post_process_request_at(100, a.clone(), t0);
    assert!(uwc_bucket.remove_prefill_worker_url(&a));
    uwc_bucket.prefill_worker_urls.lock().push(a.clone());
    uwc_bucket.update_workers_cnt();
    uwc_bucket.post_process_request_at(40, a.clone(), t0 + Duration::from_millis(500));
    uwc_bucket.post_process_request_at(10, b.clone(), t0 + Duration::from_millis(1_001));
    assert_eq!(uwc_bucket.chars_per_url.lock().get(&a), Some(&40));
    assert_eq!(uwc_bucket.get_total_load(), 50);
}

#[test]
fn adjust_all_boundaries_drops_dashmap_shard_guard_before_bucket_write() {
    let policy = Arc::new(BucketPolicy::with_config(BucketConfig {
        bucket_adjust_interval_secs: 3600,
        ..Default::default()
    }));

    let model_a = "model-shard-a".to_string();
    let workers_a = vec![
        prefill_worker_for_model("http://a1:8000", &model_a),
        prefill_worker_for_model("http://a2:8000", &model_a),
    ];
    policy.init_prefill_worker_urls(&workers_a);

    // Wait until parking_lot's writer-preferring RwLock makes `try_read()` fail, proving
    // `adjust_all_boundaries` is parked on `bucket_a.write()`; `try_get_mut(&model_a)` then proves
    // `model_a`'s DashMap shard guard was already released.
    let bucket_a = {
        let entry = policy.buckets.get(&model_a).expect("model_a bucket");
        Arc::clone(entry.value())
    };
    let held_read = bucket_a.read();

    let (adjust_done_tx, adjust_done_rx) = mpsc::channel();
    let buckets_for_adjust = Arc::clone(&policy.buckets);
    let adjust_thread = thread::spawn(move || {
        adjust_all_boundaries(&buckets_for_adjust);
        let _ = adjust_done_tx.send(());
    });

    let stop_probe = Arc::new(AtomicBool::new(false));
    let (parked_tx, parked_rx) = mpsc::channel();
    let bucket_for_probe = Arc::clone(&bucket_a);
    let stop_for_probe = Arc::clone(&stop_probe);
    let probe_thread = thread::spawn(move || {
        while !stop_for_probe.load(Ordering::Relaxed) && bucket_for_probe.try_read().is_some() {
            thread::yield_now();
        }
        let _ = parked_tx.send(());
    });
    let parked = parked_rx.recv_timeout(Duration::from_secs(5));
    stop_probe.store(true, Ordering::Relaxed);
    let shard_ok = matches!(policy.buckets.try_get_mut(&model_a), TryResult::Present(_));
    drop(held_read);
    probe_thread.join().expect("probe thread joined");
    adjust_done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("adjust_all_boundaries finished once read guard dropped");
    adjust_thread.join().expect("adjust thread joined");
    parked.expect("adjust_all_boundaries did not reach bucket_a.write() within 5s");
    assert!(
        shard_ok,
        "model_a's DashMap shard must not be locked while adjust_all_boundaries waits on bucket.write()"
    );

    let model_b = "model-b-0".to_string();
    let workers_b = vec![
        prefill_worker_for_model("http://b0:8000", &model_b),
        prefill_worker_for_model("http://b0-alt:8000", &model_b),
    ];
    let workers_a_alt = vec![
        prefill_worker_for_model("http://a1:8000", &model_a),
        prefill_worker_for_model("http://a3:8000", &model_a),
    ];
    let (stress_tx, stress_rx) = mpsc::channel();
    let policy_stress = Arc::clone(&policy);
    let stress_driver = thread::spawn(move || {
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
                    let picked = p1.select_worker(
                        wb,
                        &SelectWorkerInfo {
                            request_text: Some(txt),
                            ..Default::default()
                        },
                    );
                    assert!(
                        picked.is_some(),
                        "ready prefill workers must be selected during stress"
                    );
                }
            });
        });
        let _ = stress_tx.send(());
    });

    stress_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("concurrent adjust/init/select stress finished within 10s");
    stress_driver.join().expect("stress driver joined");

    let bucket_b = policy.buckets.get(&model_b).expect("model_b bucket");
    let guard_b = bucket_b.value().read();
    assert_eq!(guard_b.get_total_load(), 100 * 64);
    assert_eq!(guard_b.request_list.len(), 100);
}

#[test]
fn request_list_enforces_fifo_cap_without_drifting_load_totals() {
    let mut bucket = Bucket::new(60_000);
    let w1 = "http://w1:8000".to_string();
    let w2 = "http://w2:8000".to_string();
    bucket.init_prefill_worker_urls(vec![w1.clone(), w2.clone()]);

    // Distinct sizes at head (100, 200) and tail (300, 400) pin oldest-first FIFO eviction.
    bucket.post_process_request(100, w1.clone());
    let now_mono = bucket.request_list[0].recorded_at;
    bucket.post_process_request_at(200, w2.clone(), now_mono);
    let mid_count = MAX_REQUEST_LIST_LEN - 2;
    for i in 0..mid_count {
        let url = if i % 2 == 0 { w1.clone() } else { w2.clone() };
        bucket.post_process_request_at(10, url, now_mono);
    }
    bucket.post_process_request_at(300, w1.clone(), now_mono);
    bucket.post_process_request_at(400, w2.clone(), now_mono);

    assert_eq!(bucket.request_list.len(), MAX_REQUEST_LIST_LEN);
    assert_eq!(bucket.request_list.front().unwrap().char_cnt, 10);
    assert_eq!(bucket.request_list.back().unwrap().char_cnt, 400);

    let half_mid = mid_count / 2;
    let expected_w1 = half_mid * 10 + 300;
    let expected_w2 = half_mid * 10 + 400;
    let expected_total = expected_w1 + expected_w2;
    assert_eq!(bucket.chars_per_url.lock().get(&w1), Some(&expected_w1));
    assert_eq!(bucket.chars_per_url.lock().get(&w2), Some(&expected_w2));
    assert_eq!(bucket.get_total_load(), expected_total);

    bucket.post_process_request_at(999, "http://gone:8000".to_string(), now_mono);
    assert_eq!(bucket.request_list.len(), MAX_REQUEST_LIST_LEN);
    assert_eq!(bucket.get_total_load(), expected_total);
}

#[test]
fn adjust_boundary_splits_by_accumulated_class_load() {
    let mut bucket = Bucket::new(60_000);
    let w1 = "http://w1:8000".to_string();
    let w2 = "http://w2:8000".to_string();
    bucket.init_prefill_worker_urls(vec![w1.clone(), w2.clone()]);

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
