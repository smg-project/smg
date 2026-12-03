use smg_worker::{
    identity::{
        basic::{ConnectionMode, WorkerType},
        builder::BasicWorkerBuilder,
    },
    model_card::ModelCard,
    test_support::no_health_check,
};

use super::*;

/// A worker of `worker_type` on `runtime`.
fn on(url: &str, worker_type: WorkerType, runtime: RuntimeType) -> Arc<dyn Worker> {
    let built = <BasicWorkerBuilder>::new(url)
        .model(ModelCard::new("m"))
        .worker_type(worker_type)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(runtime)
        .health_config(no_health_check())
        .build();
    Arc::new(built)
}

fn prefill(url: &str, runtime: RuntimeType) -> Arc<dyn Worker> {
    on(url, WorkerType::Prefill, runtime)
}

fn decode(url: &str, runtime: RuntimeType) -> Arc<dyn Worker> {
    on(url, WorkerType::Decode, runtime)
}

/// Three decodes of one runtime, as a pool.
fn three_decodes() -> Workers {
    Arc::from([
        decode("grpc://d:0", RuntimeType::Vllm),
        decode("grpc://d:1", RuntimeType::Vllm),
        decode("grpc://d:2", RuntimeType::Vllm),
    ])
}

/// The pairs the classes say, as (prefill place, decode place), under a
/// table the engine honours whole.
fn pairs(classes: &PartnerClasses) -> Vec<(usize, usize)> {
    assert_eq!(classes.table().validate(), Ok(()));
    let (prefills, decodes) = (classes.prefills().len(), classes.decodes().len());
    (0..prefills)
        .flat_map(|prefill| (0..decodes).map(move |decode| (prefill, decode)))
        .filter(|&(prefill, decode)| classes.pairs(prefill, decode))
        .collect()
}

/// The pairs the classes make first, as (prefill place, decode place).
fn first(classes: &PartnerClasses) -> Vec<(usize, usize)> {
    assert_eq!(classes.first().within(&classes.table()), Ok(()));
    let (prefills, decodes) = (classes.prefills().len(), classes.decodes().len());
    (0..prefills)
        .flat_map(|prefill| (0..decodes).map(move |decode| (prefill, decode)))
        .filter(|&(prefill, decode)| classes.pairs_first(prefill, decode))
        .collect()
}

/// A partner list reads as its workers' places in the pool: a part of the
/// pool, the pool itself by its handle, and an empty list.
#[test]
fn a_partner_list_reads_as_places_in_the_decode_pool() {
    let pool = three_decodes();
    let list: Workers = Arc::from([Arc::clone(&pool[0]), Arc::clone(&pool[2])]);
    assert_eq!(places(&pool, &list), [0, 2]);
    assert_eq!(places(&pool, &pool), [0, 1, 2]);
    assert_eq!(places(&pool, &Arc::from([])), [0u32; 0]);
}

/// A list that is not in its pool's order is read up to its first worker
/// out of that order: the last decode is taken, and the first one behind
/// it is left out. A build with debug assertions stops at the list.
#[test]
#[cfg_attr(
    debug_assertions,
    should_panic(expected = "a partner list in its pool's order")
)]
fn a_list_out_of_its_pools_order_is_read_up_to_the_first_worker_out_of_order() {
    let pool = three_decodes();
    let list: Workers = Arc::from([Arc::clone(&pool[2]), Arc::clone(&pool[0])]);
    assert_eq!(places(&pool, &list), [2]);
}

/// Two prefills that pair with the same two decodes, one of a known
/// runtime and one of none. Where the caller says so, the known one is
/// paired first with its partner on its runtime, and the two are two
/// classes. Where it does not, they are one class and no pair goes first.
#[test]
fn a_known_runtimes_partners_go_first_where_the_caller_says_so() {
    let prefills: Workers = Arc::from([
        prefill("grpc://p:known", RuntimeType::Vllm),
        prefill("grpc://p:unknown", RuntimeType::Unspecified),
    ]);
    let decodes: Workers = Arc::from([
        decode("grpc://d:unknown", RuntimeType::Unspecified),
        decode("grpc://d:known", RuntimeType::Vllm),
    ]);
    let paired = || prefills.iter().map(|prefill| (prefill, &decodes));
    let every = [(0, 0), (0, 1), (1, 0), (1, 1)];

    let apart = PartnerClasses::of_worker_lists(&prefills, &decodes, paired(), true);
    assert_eq!(pairs(&apart), every);
    assert_eq!(apart.prefills(), [1, 2]);
    assert_eq!(apart.decodes(), [1, 2]);
    assert_eq!(first(&apart), [(0, 1)]);

    let plain = PartnerClasses::of_worker_lists(&prefills, &decodes, paired(), false);
    assert_eq!(pairs(&plain), every);
    assert_eq!(plain.prefills(), [1, 1]);
    assert!(first(&plain).is_empty());
}

/// A prefill of the pool that the paired prefills leave out is class zero
/// at its place, and the others pair by their own lists.
#[test]
fn a_prefill_the_lists_leave_out_pairs_with_nobody() {
    let prefills: Workers = Arc::from([
        prefill("grpc://p:0", RuntimeType::Vllm),
        prefill("grpc://p:1", RuntimeType::Vllm),
        prefill("grpc://p:2", RuntimeType::Vllm),
    ]);
    let decodes = three_decodes();
    let lists: [Workers; 2] = [
        Arc::from([Arc::clone(&decodes[0])]),
        Arc::from([Arc::clone(&decodes[1])]),
    ];
    let paired = [(&prefills[0], &lists[0]), (&prefills[2], &lists[1])];

    let classes = PartnerClasses::of_worker_lists(&prefills, &decodes, paired, false);
    assert_eq!(classes.prefills(), [1, 0, 2]);
    assert_eq!(pairs(&classes), [(0, 0), (2, 1)]);
}

/// A paired prefill that is not of the prefill pool ends the pairs, in
/// every build: it and the pool's prefill behind it pair with nobody, and
/// the prefill ahead of it keeps its list.
#[test]
fn a_paired_prefill_that_is_not_of_the_pool_ends_the_pairs() {
    let prefills: Workers = Arc::from([
        prefill("grpc://p:0", RuntimeType::Vllm),
        prefill("grpc://p:1", RuntimeType::Vllm),
    ]);
    let stranger = prefill("grpc://p:stranger", RuntimeType::Vllm);
    let decodes = three_decodes();
    let lists: [Workers; 3] = [
        Arc::from([Arc::clone(&decodes[0])]),
        Arc::from([Arc::clone(&decodes[1])]),
        Arc::from([Arc::clone(&decodes[2])]),
    ];
    let paired = [
        (&prefills[0], &lists[0]),
        (&stranger, &lists[1]),
        (&prefills[1], &lists[2]),
    ];

    let classes = PartnerClasses::of_worker_lists(&prefills, &decodes, paired, false);
    assert_eq!(classes.prefills(), [1, 0]);
    assert_eq!(pairs(&classes), [(0, 0)]);
}
