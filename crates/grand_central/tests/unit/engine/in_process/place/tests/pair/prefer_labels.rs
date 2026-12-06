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
