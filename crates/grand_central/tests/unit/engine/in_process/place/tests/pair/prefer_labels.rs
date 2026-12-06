//! Heterogeneous disaggregated prefill (`pp_size=8` + `pp_size=4`) paired with
//! unlabeled (`pp_size=1`) decode workers using per-side `prefer-labels` filters
//! and `match.uncached_tokens`.

use kv_index::ChainIndex;

use super::{super::request_match::Hands, *};

fn heterogeneous_lists(prefill_pp8: &[bool], decode_count: usize) -> Lists {
    let prefills: Arc<[Arc<dyn Worker>]> = prefill_pp8
        .iter()
        .enumerate()
        .map(|(at, &is_pp8)| -> Arc<dyn Worker> {
            let made = <BasicWorkerBuilder>::from_spec(WorkerSpec {
                worker_type: WorkerType::Prefill,
                ..WorkerSpec::new(format!("grpc://prefill-{at}:9000"))
            })
            .label("pp_size", if is_pp8 { "8" } else { "4" });
            let worker = made.health_config(no_health_check()).build();
            worker.set_status(WorkerStatus::Ready);
            Arc::new(worker)
        })
        .collect();
    let decodes: Arc<[Arc<dyn Worker>]> = (0..decode_count)
        .map(|at| -> Arc<dyn Worker> {
            let worker = <BasicWorkerBuilder>::from_spec(WorkerSpec {
                worker_type: WorkerType::Decode,
                ..WorkerSpec::new(format!("grpc://decode-{at}:9000"))
            })
            .label("pp_size", "1")
            .health_config(no_health_check())
            .build();
            worker.set_status(WorkerStatus::Ready);
            Arc::new(worker)
        })
        .collect();
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    Lists {
        prefills,
        decodes,
        published,
    }
}

fn dual_pool_spec(decode_mode: &str) -> AppliedSpec {
    let yaml = format!(
        r"
apiVersion: smg.policy/v1
generation: 1
view:
  labels: [pp_size=8]
explain:
  sample: 1
profiles:
  prefill-heavy:
    filter:
      - healthy
      - not-overloaded
      - not-tried
      - prefer-labels:
          labels: [pp_size=8]
          cap:
            used: {{ candidate.in_flight: 1 }}
            under: 2
    score: [least-requests]
    pick: best
  prefill-normal:
    filter:
      - healthy
      - not-overloaded
      - not-tried
      - prefer-labels:
          without: [pp_size=8]
    score: [least-requests]
    pick: best
  decode-default:
    filter: [healthy, not-overloaded, has-room, not-tried]
    score: [least-requests]
    pick: best
plans:
  pd-pair:
    decode: {decode_mode}
bindings:
  - match:
      model: {MODEL}
      uncached_tokens: {{ min: 512 }}
    plan: pd-pair
    profiles:
      prefill: prefill-heavy
      decode: decode-default
  - match:
      model: {MODEL}
    plan: pd-pair
    profiles:
      prefill: prefill-normal
      decode: decode-default
"
    );
    let document: PolicySpec = serde_yaml::from_str(&yaml).expect("valid policy yaml");
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    AppliedSpec::validate_in(&document, &catalog, &[]).expect("policy validates")
}

fn over_an_index(spec: AppliedSpec) -> (&'static InProcess, Arc<ChainIndex>) {
    let engine = InProcess::new(spec);
    let index = Arc::new(ChainIndex::new());
    engine
        .affinity
        .set_indexes(Arc::new(Hands(Arc::clone(&index))));
    (hosted(engine), index)
}

fn pair_request<'a>(
    lists: &'a Lists,
    classes: &'a PartnerClasses,
    tokens: &'a [u32],
    decode_again: bool,
) -> PlaceRequest<'a> {
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(classes, &Open)));
    request.prompt.tokens = Some(tokens);
    request.decode_again = decode_again;
    request
}

/// Per-side `prefer-labels` on `pd-pair` never drops decode workers that lack
/// `pp_size=8`, routes cold heavy prompts to `pp_size=8` up to `cap.under`,
/// spills overflow and unhealthy `pp_size=8` traffic onto `pp_size=4`, and
/// routes warm/short prompts to `pp_size=4` via `without: [pp_size=8]` with
/// soft fallback to `pp_size=8` when all `pp_size=4` workers are unhealthy.
#[test]
fn heterogeneous_prefill_spillover_and_fallback_with_unlabeled_decodes() {
    for (decode_mode, decode_again) in [("after-prefill", true), ("with-prefill", false)] {
        let (engine, index) = over_an_index(dual_pool_spec(decode_mode));
        // Prefill 0 = pp_size=8, Prefill 1 = pp_size=4; Decodes 0, 1 = pp_size=1.
        let lists = heterogeneous_lists(&[true, false], 2);
        let classes = lists.every();
        let cold: Vec<u32> = (0..1_024).collect();
        let short: Vec<u32> = (0..256).collect();

        // 1. Two concurrent cold heavy requests stay on pp_size=8 (cap.under = 2),
        //    while pairing cleanly with pp_size=1 decodes (zero binding-labels sheds).
        let req_cold_1 = pair_request(&lists, &classes, &cold, decode_again);
        let mut p1 = engine.place(&req_cold_1).expect("1st heavy places");
        assert_eq!(
            lists.places(&p1).0,
            0,
            "{decode_mode}: 1st heavy -> pp_size=8"
        );
        lists.prefills[0].increment_load();

        let req_cold_2 = pair_request(&lists, &classes, &cold, decode_again);
        let p2 = engine.place(&req_cold_2).expect("2nd heavy places");
        assert_eq!(
            lists.places(&p2).0,
            0,
            "{decode_mode}: 2nd heavy -> pp_size=8"
        );
        lists.prefills[0].increment_load();

        // 2. 3rd concurrent cold heavy request sees pp_size=8 at in_flight=2 == cap.under
        //    and gracefully spills over to pp_size=4 (index 1).
        let req_cold_3 = pair_request(&lists, &classes, &cold, decode_again);
        let p3 = engine.place(&req_cold_3).expect("3rd heavy spills over");
        assert_eq!(
            lists.places(&p3).0,
            1,
            "{decode_mode}: 3rd heavy spills -> pp_size=4"
        );

        // Under decode: after-prefill, calling decode_again succeeds on unlabeled decodes.
        if decode_again {
            p1.sent(Side::Prefill);
            assert_eq!(p1.decode_again(&req_cold_1), Ok(()));
        }
        drop((p1, p2, p3));
        lists.prefills[0].decrement_load();
        lists.prefills[0].decrement_load();

        // 3. When pp_size=8 becomes unhealthy, cold heavy requests spill cleanly to pp_size=4.
        lists.prefills[0].set_status(WorkerStatus::NotReady);
        let req_down = pair_request(&lists, &classes, &cold, false);
        let p_down = engine
            .place(&req_down)
            .expect("unhealthy pp8 spills to pp4");
        assert_eq!(
            lists.places(&p_down).0,
            1,
            "{decode_mode}: unhealthy pp8 -> pp4"
        );
        drop(p_down);
        lists.prefills[0].set_status(WorkerStatus::Ready);

        // 4. Short prompt (< 512 uncached tokens) matches prefill-normal (without: [pp_size=8])
        //    and routes to pp_size=4 even when pp_size=8 is idle.
        let req_short = pair_request(&lists, &classes, &short, false);
        let p_short = engine.place(&req_short).expect("short places");
        assert_eq!(
            lists.places(&p_short).0,
            1,
            "{decode_mode}: short -> pp_size=4"
        );
        drop(p_short);

        // 5. Warm heavy prompt (prefix cached in ChainIndex on prefill 1 -> 0 uncached tokens)
        //    matches prefill-normal and routes to pp_size=4.
        prompt_entry::stores(engine, &index, lists.prefills[1].as_ref(), &cold);
        let req_warm = pair_request(&lists, &classes, &cold, false);
        let p_warm = engine.place(&req_warm).expect("warm places");
        assert_eq!(
            lists.places(&p_warm).0,
            1,
            "{decode_mode}: warm -> pp_size=4"
        );
        drop(p_warm);

        // 6. When all pp_size=4 workers go unhealthy, prefill-normal softly falls back to pp_size=8
        //    instead of shedding.
        lists.prefills[1].set_status(WorkerStatus::NotReady);
        let req_fallback = pair_request(&lists, &classes, &short, false);
        let p_fallback = engine
            .place(&req_fallback)
            .expect("normal falls back to pp8 when pp4 down");
        assert_eq!(
            lists.places(&p_fallback).0,
            0,
            "{decode_mode}: pp4 down -> soft fallback to pp8"
        );
        drop(p_fallback);
        lists.prefills[1].set_status(WorkerStatus::Ready);
    }
}

/// Dual-pool heterogeneous `pd-pair` routing combining `match.uncached_tokens`,
/// `prefer-labels` with `cap` on the heavy cold profile, `prefer-labels` with
/// `borrow` on the normal/warm profile, `least-load`, and `decode: after-prefill`
/// over unlabeled `pp_size=1` decode workers.
#[test]
fn heterogeneous_dual_pool_spillover_warm_isolation_and_bounded_idle_borrowing() {
    let yaml = format!(
        r"
apiVersion: smg.policy/v1
generation: 1
view:
  labels: [pp_size=8]
explain:
  sample: 1
profiles:
  prefill-heavy:
    filter:
      - healthy
      - not-overloaded
      - not-tried
      - prefer-labels:
          labels: [pp_size=8]
          cap:
            used: {{ candidate.in_flight: 1 }}
            under: 2
    score: [least-load]
    pick: best
  prefill-normal:
    filter:
      - healthy
      - not-overloaded
      - not-tried
      - prefer-labels:
          without: [pp_size=8]
          borrow:
            used: {{ candidate.in_flight: 1 }}
            at_least: 2
            under: 1
    score: [least-load]
    pick: best
  decode-default:
    filter: [healthy, not-overloaded, has-room, not-tried]
    score: [least-load]
    pick: best
plans:
  pd-pair:
    decode: after-prefill
bindings:
  - match:
      model: {MODEL}
      uncached_tokens: {{ min: 512 }}
    plan: pd-pair
    profiles:
      prefill: prefill-heavy
      decode: decode-default
  - match:
      model: {MODEL}
    plan: pd-pair
    profiles:
      prefill: prefill-normal
      decode: decode-default
"
    );
    let document: PolicySpec = serde_yaml::from_str(&yaml).expect("valid dual-pool policy yaml");
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("policy validates");
    let (engine, index) = over_an_index(spec);

    // Prefills: 0, 1 = pp_size=8 (heavy specialist); 2, 3 = pp_size=4 (normal/main).
    // Decodes:  0, 1 = pp_size=1 (shared unlabeled decode pool).
    let lists = heterogeneous_lists(&[true, true, false, false], 2);
    let classes = lists.every();
    let cold: Vec<u32> = (0..1_024).collect();
    let warm: Vec<u32> = (10_000..11_024).collect();
    let short: Vec<u32> = (20_000..20_256).collect();

    // 1. Heavy cold requests stay on pp_size=8 (0, 1) while under cap=2, then spill to pp_size=4.
    let mut heavy_placements = Vec::new();
    for step in 0..4 {
        let req = pair_request(&lists, &classes, &cold, true);
        let p = engine.place(&req).expect("heavy places");
        let prefill_idx = lists.places(&p).0;
        assert!(
            prefill_idx < 2,
            "step {step}: heavy cold under cap must route to pp_size=8, got {prefill_idx}"
        );
        lists.prefills[prefill_idx].increment_load();
        heavy_placements.push((p, prefill_idx));
    }
    let req_spill = pair_request(&lists, &classes, &cold, true);
    let mut p_spill = engine.place(&req_spill).expect("5th heavy spills");
    let spill_idx = lists.places(&p_spill).0;
    assert!(
        spill_idx >= 2,
        "5th heavy must spill over to pp_size=4 once both pp_size=8 hit cap=2, got {spill_idx}"
    );
    p_spill.sent(Side::Prefill);
    assert_eq!(p_spill.decode_again(&req_spill), Ok(()));
    drop(p_spill);
    for (p, idx) in heavy_placements {
        drop(p);
        lists.prefills[idx].decrement_load();
    }

    // 2. Warm prompt cached on pp_size=4[0] (index 2) has 0 uncached tokens -> prefill-normal.
    //    Even with pp_size=4[0] loaded at 1 while pp_size=8 is at 0, prefill-normal stays on
    //    pp_size=4 (index 3, load 0) without borrowing pp_size=8.
    prompt_entry::stores(engine, &index, lists.prefills[2].as_ref(), &warm);
    lists.prefills[2].increment_load();
    let req_warm = pair_request(&lists, &classes, &warm, true);
    let mut p_warm = engine.place(&req_warm).expect("warm places");
    assert_eq!(
        lists.places(&p_warm).0,
        3,
        "warm prompt must route to pp_size=4 without borrowing pp_size=8"
    );
    p_warm.sent(Side::Prefill);
    assert_eq!(p_warm.decode_again(&req_warm), Ok(()));
    drop(p_warm);
    lists.prefills[2].decrement_load();

    // 3. With main pool at [3, 1] (min < at_least=2) and specialist pool idle [0, 0],
    //    normal requests must NOT borrow pp_size=8.
    for _ in 0..3 {
        lists.prefills[2].increment_load();
    }
    lists.prefills[3].increment_load();
    for _ in 0..8 {
        let req = pair_request(&lists, &classes, &short, false);
        let p = engine.place(&req).expect("uncontested normal places");
        assert!(
            lists.places(&p).0 >= 2,
            "normal must not borrow pp_size=8 when a pp_size=4 worker has load < at_least"
        );
    }

    // 4. Saturate both pp_size=4 workers (loads [3, 2] >= at_least=2), with pp_size=8 at [0, 1].
    //    Only idle pp_size=8[0] (load 0 < under=1) may be borrowed; busy pp_size=8[1] (load 1)
    //    must stay untouched.
    lists.prefills[3].increment_load();
    lists.prefills[1].increment_load();
    let req_borrow = pair_request(&lists, &classes, &short, true);
    let mut p_borrow = engine.place(&req_borrow).expect("normal borrows idle pp8");
    assert_eq!(
        lists.places(&p_borrow).0,
        0,
        "saturated pp_size=4 must borrow idle pp_size=8[0] (least load = 0)"
    );
    p_borrow.sent(Side::Prefill);
    assert_eq!(p_borrow.decode_again(&req_borrow), Ok(()));
    lists.prefills[0].increment_load();

    // Now pp_size=8 is at [1, 1] (no worker < under=1): next normal request stops borrowing
    // and stays on pp_size=4 (index 3, load 2 < index 2 load 3).
    let req_capped = pair_request(&lists, &classes, &short, false);
    let p_capped = engine
        .place(&req_capped)
        .expect("capped borrow stays on pp4");
    assert_eq!(
        lists.places(&p_capped).0,
        3,
        "once pp_size=8 reaches under=1, normal requests must stop borrowing"
    );
    drop((p_borrow, p_capped));

    // 5. Degraded: both pp_size=4 workers NotReady. When pp_size=8[0] is idle (0) and
    //    pp_size=8[1] is busy (1), normal prefers idle pp_size=8[0]; when both pp_size=8
    //    are busy (>= 1), normal still succeeds softly without shedding.
    lists.prefills[0].decrement_load();
    lists.prefills[2].set_status(WorkerStatus::NotReady);
    lists.prefills[3].set_status(WorkerStatus::NotReady);
    let req_deg_idle = pair_request(&lists, &classes, &short, false);
    let p_deg_idle = engine
        .place(&req_deg_idle)
        .expect("degraded prefers idle pp8");
    assert_eq!(lists.places(&p_deg_idle).0, 0);
    drop(p_deg_idle);

    lists.prefills[0].increment_load();
    let req_deg_busy = pair_request(&lists, &classes, &short, false);
    let p_deg_busy = engine
        .place(&req_deg_busy)
        .expect("degraded falls back softly to busy pp8 without shedding");
    assert!(lists.places(&p_deg_busy).0 < 2);
    drop(p_deg_busy);

    // Clean up worker state.
    lists.prefills[2].set_status(WorkerStatus::Ready);
    lists.prefills[3].set_status(WorkerStatus::Ready);
    lists.prefills[0].decrement_load();
    lists.prefills[1].decrement_load();
    for _ in 0..3 {
        lists.prefills[2].decrement_load();
    }
    for _ in 0..2 {
        lists.prefills[3].decrement_load();
    }
}

/// `prefer-labels` with `borrow` runs ahead of `prefix-affinity` and `least-load`
/// on `pd-pair`, so prefix holder scoring stays scoped to `pp_size=4` while
/// uncontested and admits idle `pp_size=8` workers once `pp_size=4` saturates.
#[test]
fn prefer_labels_borrow_scopes_prefix_affinity_to_active_pool() {
    let yaml = format!(
        r"
apiVersion: smg.policy/v1
generation: 1
view:
  labels: [pp_size=8]
profiles:
  prefill-normal:
    filter:
      - healthy
      - not-overloaded
      - not-tried
      - prefer-labels:
          without: [pp_size=8]
          borrow:
            used: {{ candidate.in_flight: 1 }}
            at_least: 2
            under: 1
    score:
      - prefix-affinity:
          weight: 3.0
      - least-load
    pick: best
  decode-default:
    filter: [healthy, not-overloaded, has-room, not-tried]
    score: [least-load]
    pick: best
plans:
  pd-pair:
    decode: after-prefill
bindings:
  - match:
      model: {MODEL}
    plan: pd-pair
    profiles:
      prefill: prefill-normal
      decode: decode-default
"
    );
    let document: PolicySpec = serde_yaml::from_str(&yaml).expect("valid policy yaml");
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("policy validates");
    let (engine, index) = over_an_index(spec);

    // Prefills: 0 = pp_size=8, 1 & 2 = pp_size=4; Decodes: 0, 1 = pp_size=1.
    let lists = heterogeneous_lists(&[true, false, false], 2);
    let classes = lists.every();
    let warm: Vec<u32> = (30_000..31_024).collect();
    let cold: Vec<u32> = (40_000..40_256).collect();

    // Store warm prefix on pp_size=4[0] (index 1) and also on pp_size=8 (index 0).
    prompt_entry::stores(engine, &index, lists.prefills[0].as_ref(), &warm);
    prompt_entry::stores(engine, &index, lists.prefills[1].as_ref(), &warm);

    // While pp_size=4 is uncontested (loads [1, 0]), warm request routes to pp_size=4
    // prefix holder (index 1) rather than idle pp_size=8 (index 0).
    lists.prefills[1].increment_load();
    let req_warm = pair_request(&lists, &classes, &warm, true);
    let p_warm = engine.place(&req_warm).expect("warm places");
    assert_eq!(
        lists.places(&p_warm).0,
        1,
        "prefix-affinity must stay scoped to pp_size=4 while uncontested"
    );
    drop(p_warm);

    // Once both pp_size=4 workers reach at_least=2 (loads [2, 2]), a cold request
    // borrows idle pp_size=8 (index 0, load 0 < under=1).
    lists.prefills[1].increment_load();
    lists.prefills[2].increment_load();
    lists.prefills[2].increment_load();
    let req_borrow = pair_request(&lists, &classes, &cold, true);
    let p_borrow = engine.place(&req_borrow).expect("borrows idle pp8");
    assert_eq!(
        lists.places(&p_borrow).0,
        0,
        "saturated pp_size=4 must borrow idle pp_size=8"
    );
    drop(p_borrow);

    lists.prefills[1].decrement_load();
    lists.prefills[1].decrement_load();
    lists.prefills[2].decrement_load();
    lists.prefills[2].decrement_load();
}
