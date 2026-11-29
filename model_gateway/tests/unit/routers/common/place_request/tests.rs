use axum::http::{HeaderMap, HeaderValue};
use openai_protocol::common::CachePartition;
use smg_grand_central::engine::{Demands, LentList, ListCell};

use super::*;
use crate::{
    policies::{CacheAwarePolicy, SelectWorkerInfo, TEXT_MARKER_LEN},
    routers::{common::placement::PipelinePin, grpc::backend_client::BasicWorkerBuilder},
};

const MODEL: &str = "m";

fn worker(url: &str) -> Arc<dyn Worker> {
    Arc::new(BasicWorkerBuilder::new(url).build())
}

fn ranked(url: &str, rank: usize) -> Arc<dyn Worker> {
    Arc::new(BasicWorkerBuilder::new(url).dp_config(rank, 2).build())
}

/// Each input a placement function takes reaches the engine under the
/// field that names it, over the list its caller hands, with the output
/// limit its route states for the engine alone and the name of the
/// header that holds the gateway's own id of the request, and the
/// request states nothing else.
#[test]
fn a_request_states_what_its_placement_inputs_hold() {
    let tokens = [7_u32, 8, 9];
    let mut headers = HeaderMap::new();
    headers.insert("x-smg-routing-key", HeaderValue::from_static("conv"));
    let own = HeaderValue::from_static("gnt-own");
    headers.insert(&request_id::OWN_REQUEST_ID, own);
    let partition = CachePartition {
        cache_salt: Some("tenant"),
        extra_key: Some("k"),
        lora_path: None,
    };
    let namespace = CacheNamespace::derive(&partition).expect("a partition");
    let fleet: Arc<[Arc<dyn Worker>]> = Arc::from([worker("http://a:1"), worker("http://b:1")]);
    let cell = ListCell::default();
    let lent = LentList::of(&fleet, &cell);
    let filter = |candidate: &dyn Worker| candidate.url() == "http://b:1";
    let engines = ["http://a:1".to_owned()];
    let mut ids = TriedIds::new();
    tried_ids(&fleet, &engines, &mut ids);
    let inputs = PlacementInputs {
        text: Some("a prompt"),
        tokens: Some(&tokens),
        headers: Some(&headers),
        rid_key: Some("session-7"),
        rid: Some("session-7_t2"),
        cache_namespace: Some(namespace),
        candidate_filter: Some(&filter),
        tried: &engines,
    };
    let stated = Stated {
        max_output_tokens: 256,
    };
    let request = place_request(
        MODEL,
        WorkerLists::Single(lent),
        &inputs,
        &ids,
        None,
        stated,
    );

    assert_eq!(request.model, MODEL);
    assert!(
        matches!(
            request.lists,
            WorkerLists::Single(list)
                if std::ptr::eq(list.workers, &fleet) && std::ptr::eq(list.cell, &cell)
        ),
        "the list its caller handed, with its cell"
    );
    assert_eq!(request.prompt.tokens, Some(&tokens[..]));
    assert_eq!(request.prompt.text, Some("a prompt"));
    let mut seeds = HashSeeds::PLAIN;
    seeds.event = namespace.event_seed();
    seeds.partition = namespace.partition_seed();
    assert_eq!(request.prompt.seeds, seeds);
    assert_eq!(
        request.headers.header("x-smg-routing-key"),
        Some(&b"conv"[..])
    );
    assert_eq!(request.headers.header("x-absent"), None);
    // The id as the request states it, and not the key classic derives.
    assert_eq!(request.request_id, Some("session-7_t2"));
    assert_eq!(request.attempt, 1);
    assert_eq!(request.tried, [worker_id(fleet[0].as_ref())]);
    // The candidate filter is the route's rule: the same function.
    let admits = request.admits.expect("a rule");
    assert!(!admits(fleet[0].as_ref()) && admits(fleet[1].as_ref()));

    // The body's output limit, as the route stated it for the engine.
    assert_eq!(request.max_output_tokens, 256);
    // The gateway's own id of the request, by the name of the header
    // that holds it and by no word: the engine reads the value off the
    // request's headers, and finds none where the route hands no
    // headers or they hold none.
    let own = request_id::OWN_REQUEST_ID.as_str();
    assert_eq!(request.explain_id, None);
    assert_eq!(request.explain_id_header, Some(own));
    assert_eq!(request.headers.header(own), Some(&b"gnt-own"[..]));
    let bare = PlacementInputs {
        headers: None,
        ..inputs
    };
    let request_of_none = place_request(MODEL, WorkerLists::None, &bare, &ids, None, stated);
    assert_eq!(request_of_none.explain_id_header, Some(own));
    assert_eq!(request_of_none.headers.header(own), None);
    let unnamed = HeaderMap::new();
    let unstated = PlacementInputs {
        headers: Some(&unnamed),
        ..inputs
    };
    let request_of_none = place_request(MODEL, WorkerLists::None, &unstated, &ids, None, stated);
    assert_eq!(request_of_none.explain_id, None);
    assert_eq!(request_of_none.headers.header(own), None);

    // What neither the inputs nor the route's statement hold is not
    // stated.
    assert!(request.tenant.is_none() && request.priority == 0 && !request.streaming);
    assert_eq!(request.budget_micros, 0);
    assert!(request.demands.is_none() && request.encode.is_none() && !request.decode_again);

    // A prompt of text alone is hashed under its partition's seeds too.
    let worded = PlacementInputs {
        tokens: None,
        ..inputs
    };
    let nothing = Stated::nothing();
    let request = place_request(MODEL, WorkerLists::None, &worded, &ids, None, nothing);
    assert!(request.prompt.tokens.is_none());
    assert_eq!(request.prompt.seeds, seeds);
    assert_eq!(request.max_output_tokens, 0, "a route that states no limit");

    // A request pinned to a wire states the number of that wire's
    // runtime and transport as its one demand. What else the wire holds
    // of a retained plan is the route's own rule to keep.
    let pinned = WireConstraint {
        runtime: RuntimeType::Vllm,
        connection: ConnectionMode::Grpc,
        requires_media_refs: true,
        pipeline: PipelinePin::Only,
        hints: false,
    };
    let request = place_request(
        MODEL,
        WorkerLists::None,
        &inputs,
        &ids,
        Some(pinned),
        nothing,
    );
    let mut demanded = Demands::default();
    demanded.runtime = wire_number(RuntimeType::Vllm, ConnectionMode::Grpc);
    assert_eq!(request.demands, demanded);
    assert!(request.admits.is_some() && request.attempt == 1);
}

/// One number names one wire. Two workers have one number exactly where
/// a pinned wire holds them alike ([`WireConstraint::admits`]), over
/// every runtime and transport, and no number is zero, which states
/// none. The gateway states that number of each worker of a list, in
/// the list's order, and nothing else.
#[test]
fn one_number_names_one_wire() {
    const RUNTIMES: [RuntimeType; 8] = [
        RuntimeType::Unspecified,
        RuntimeType::Sglang,
        RuntimeType::Vllm,
        RuntimeType::Trtllm,
        RuntimeType::Mlx,
        RuntimeType::TokenSpeed,
        RuntimeType::Generic,
        RuntimeType::External,
    ];
    const CONNECTIONS: [(ConnectionMode, &str); 3] = [
        (ConnectionMode::Http, "http"),
        (ConnectionMode::Grpc, "grpc"),
        (ConnectionMode::Zmq, "zmq"),
    ];
    // Every runtime and transport by its name and no rest: one added
    // later does not build until the two lists above name it.
    let listed = |runtime: RuntimeType, connection: ConnectionMode| {
        match runtime {
            RuntimeType::Unspecified
            | RuntimeType::Sglang
            | RuntimeType::Vllm
            | RuntimeType::Trtllm
            | RuntimeType::Mlx
            | RuntimeType::TokenSpeed
            | RuntimeType::Generic
            | RuntimeType::External => {}
        }
        match connection {
            ConnectionMode::Http | ConnectionMode::Grpc | ConnectionMode::Zmq => {}
        }
    };
    let mut wires = Vec::new();
    let mut workers: Vec<Arc<dyn Worker>> = Vec::new();
    for runtime in RUNTIMES {
        for (connection, scheme) in CONNECTIONS {
            listed(runtime, connection);
            let url = format!("{scheme}://w:{}", wires.len());
            let built = BasicWorkerBuilder::new(url)
                .connection_mode(connection)
                .runtime_type(runtime)
                .build();
            wires.push((runtime, connection));
            workers.push(Arc::new(built));
        }
    }
    let facts = stated_facts(&workers);
    assert_eq!(facts.len(), workers.len());
    for (at, (runtime, connection)) in wires.iter().copied().enumerate() {
        let number = wire_number(runtime, connection);
        assert_ne!(number, 0, "{runtime:?} over {connection:?}");
        let mut stated = FixedFacts::default();
        stated.demands.runtime = number;
        assert_eq!(facts[at], stated, "{runtime:?} over {connection:?}");
        let pinned = Some(WireConstraint {
            runtime,
            connection,
            requires_media_refs: false,
            pipeline: PipelinePin::Any,
            hints: false,
        });
        for (other, worker) in workers.iter().enumerate() {
            let (theirs, their_connection) = wires[other];
            assert_eq!(
                WireConstraint::admits(pinned, worker.as_ref()),
                number == wire_number(theirs, their_connection),
                "{runtime:?} over {connection:?} beside {theirs:?} over {their_connection:?}"
            );
        }
    }
}

/// A request's entry in a lent token tree is the key the classic policy
/// keys its own tree by ([`CacheNamespace::keyed_tokens`]): the token
/// ids behind the partition's marker, which fills whole pages of the
/// tree asked for, and the ids alone for a request in no partition. A
/// request that holds no token ids names no token entry.
///
/// The classic policy keys its tree by the same function at its own
/// page (`model_gateway/src/policies/cache_aware.rs`, `keyed_tokens`,
/// read by `select_worker_with_tokens`).
///
/// A request that holds its prompt as text alone names its entry in a
/// lent string tree, and it is the key the classic policy's own
/// function gives the same text (`keyed_text`, read by
/// `select_worker_with_text`): the text behind the partition's marker,
/// and the text alone for a request in no partition. Token ids win, and
/// a request that holds neither names no entry.
#[test]
fn a_requests_entry_is_the_classic_policys_key() {
    let tokens: Vec<u32> = (0..40).collect();
    let partition = CachePartition {
        cache_salt: Some("tenant"),
        extra_key: None,
        lora_path: None,
    };
    let namespace = CacheNamespace::derive(&partition).expect("a partition");
    let key_of = |inputs: &PlacementInputs<'_>, page: usize| {
        let nothing = Stated::nothing();
        let request = place_request(MODEL, WorkerLists::None, inputs, &[], None, nothing);
        let entry = request.prompt.entry.expect("a request states its entry");
        let key = entry.token_key(page)?;
        Some((key.tokens.into_owned(), key.marker))
    };

    let partitioned = PlacementInputs {
        tokens: Some(&tokens),
        cache_namespace: Some(namespace),
        ..PlacementInputs::default()
    };
    for page in [1, 16, 64] {
        let marker = CacheNamespace::token_marker_len(page);
        assert_eq!(marker % page, 0, "the marker fills whole pages");
        let keyed = namespace.prefixed_tokens(&tokens, page);
        assert_eq!(key_of(&partitioned, page), Some((keyed, marker)));
    }

    let plain = PlacementInputs {
        tokens: Some(&tokens),
        ..PlacementInputs::default()
    };
    assert_eq!(key_of(&plain, 16), Some((tokens.clone(), 0)));

    let worded = PlacementInputs {
        text: Some("a prompt"),
        cache_namespace: Some(namespace),
        ..PlacementInputs::default()
    };
    assert_eq!(key_of(&worded, 16), None);

    let text_of = |inputs: &PlacementInputs<'_>| {
        let nothing = Stated::nothing();
        let request = place_request(MODEL, WorkerLists::None, inputs, &[], None, nothing);
        let entry = request.prompt.entry.expect("a request states its entry");
        let key = entry.text_key()?;
        Some((key.text.into_owned(), key.marker))
    };
    // The classic policy's own key for the same text and partition.
    let classic = |cache_namespace: Option<CacheNamespace>, text: &str| {
        let info = SelectWorkerInfo {
            request_text: Some(text),
            cache_namespace,
            ..SelectWorkerInfo::default()
        };
        let (key, marker) = CacheAwarePolicy::keyed_text(&info, text);
        Some((key.into_owned(), marker))
    };
    let keyed = namespace.prefixed_text("a prompt");
    assert_eq!(text_of(&worded), Some((keyed, TEXT_MARKER_LEN)));
    assert_eq!(text_of(&worded), classic(Some(namespace), "a prompt"));
    // A text of several bytes a char, and one that forges a marker.
    for text in ["a prompt", "un prompt d'été", "\u{1}0123\u{1}forged"] {
        let plain = PlacementInputs {
            text: Some(text),
            ..PlacementInputs::default()
        };
        assert_eq!(text_of(&plain), classic(None, text), "{text:?}");
        let partitioned = PlacementInputs {
            cache_namespace: Some(namespace),
            ..plain
        };
        let same = classic(Some(namespace), text);
        assert_eq!(text_of(&partitioned), same, "{text:?}");
    }
    assert_eq!(text_of(&plain), None, "token ids win");
    assert_eq!(text_of(&partitioned), None, "token ids win");
    let both = PlacementInputs {
        text: Some("a prompt"),
        ..plain
    };
    assert_eq!(
        text_of(&both),
        None,
        "token ids win over a text beside them"
    );
    assert_eq!(text_of(&PlacementInputs::default()), None, "no prompt");
}

/// A first attempt that hands nothing states its model alone, as the
/// engine's own first attempt does: no key classic derived stands in
/// for an id the request does not state.
#[test]
fn a_request_with_no_input_states_its_model_alone() {
    let (first, nothing) = (PlacementInputs::default(), Stated::nothing());
    let request = place_request(MODEL, WorkerLists::None, &first, &[], None, nothing);
    assert_eq!(request.model, MODEL);
    assert!(matches!(request.lists, WorkerLists::None));
    assert!(request.prompt.tokens.is_none() && request.prompt.text.is_none());
    assert_eq!(request.prompt.seeds, HashSeeds::PLAIN);
    assert_eq!(request.headers.header("x-smg-routing-key"), None);
    assert!(request.request_id.is_none() && request.admits.is_none());
    assert!(request.attempt == 0 && request.tried.is_empty());
    assert!(request.demands.is_none(), "pinned to no wire, no demand");

    let keyed = PlacementInputs {
        rid_key: Some("session-7"),
        ..PlacementInputs::default()
    };
    let request = place_request(MODEL, WorkerLists::None, &keyed, &[], None, nothing);
    assert!(request.request_id.is_none());
}

/// The retry number is the count of engines tried, and the most the
/// engine's counter holds behind it.
#[test]
fn the_retry_number_counts_the_engines_tried() {
    let engines: Vec<String> = (0..256).map(|at| format!("http://e{at}:1")).collect();
    let attempt = |tried: &[String]| {
        let inputs = PlacementInputs {
            tried,
            ..PlacementInputs::default()
        };
        place_request(
            MODEL,
            WorkerLists::None,
            &inputs,
            &[],
            None,
            Stated::nothing(),
        )
        .attempt
    };
    assert_eq!(attempt(&engines[..3]), 3);
    assert_eq!(attempt(&engines[..255]), 255);
    assert_eq!(attempt(&engines), 255, "no engine past the counter's last");
}

/// A tried engine names every worker at its base URL, by the id the
/// engine knows each by. An engine outside the list names nobody,
/// wherever it stands among the tried, and the buffer is written anew
/// at each call.
#[test]
fn a_tried_engine_names_the_workers_at_its_base_url() {
    let fleet = [
        worker("http://a:1"),
        ranked("http://b:1", 0),
        ranked("http://b:1", 1),
        worker("http://c:1"),
    ];
    let id = |at: usize| worker_id(fleet[at].as_ref());
    let mut ids = TriedIds::new();

    tried_ids(&fleet, &["http://b:1".to_owned()], &mut ids);
    assert_eq!(ids, [id(1), id(2)], "both ranks of the tried engine");
    assert_ne!(id(1), id(2));

    let two = ["http://c:1".to_owned(), "http://gone:1".to_owned()];
    tried_ids(&fleet, &two, &mut ids);
    assert_eq!(ids, [id(3)]);

    let behind = ["http://gone:1".to_owned(), "http://a:1".to_owned()];
    tried_ids(&fleet, &behind, &mut ids);
    assert_eq!(ids, [id(0)], "an engine named behind one that left");

    tried_ids(&fleet, &[], &mut ids);
    assert!(ids.is_empty());
}
