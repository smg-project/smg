use super::*;

/// The prefill side's request says its embeddings come from an encode
/// worker while it carries encode rendezvous rooms; its pixel-free decode
/// clone, whose rooms are cleared, waits on the prefill's handoff instead,
/// and a request with no rooms never did.
#[test]
fn a_request_awaits_encode_only_while_it_carries_encode_rooms() {
    let mut request = ProtoGenerateRequest::TokenSpeed(Box::default());
    assert!(!request.awaits_encode(), "no rooms, no encode wait");
    request.set_encode_bootstrap_info(Vec::new());
    assert!(
        !request.awaits_encode(),
        "an empty room list is no encode wait"
    );
    request.set_encode_bootstrap_info(vec![EncodeItemBootstrapInfo {
        item_index: 0,
        bootstrap_host: "encode-worker".to_string(),
        bootstrap_port: 9000,
        bootstrap_room: 41,
    }]);
    assert!(
        request.awaits_encode(),
        "the prefill side waits on the encoder"
    );
    let mut decode = request.clone_without_mm_pixels();
    decode.clear_encode_bootstrap_info();
    assert!(
        !decode.awaits_encode(),
        "the decode side waits on the prefill's handoff, not on the encoder"
    );
    assert!(request.awaits_encode(), "the prefill side still does");
}

/// The bytes prost writes for the request, whichever its wire.
fn encoded(request: &ProtoGenerateRequest) -> Vec<u8> {
    use prost::Message;
    match request {
        ProtoGenerateRequest::Sglang(req) => req.encode_to_vec(),
        ProtoGenerateRequest::Vllm(req) => req.encode_to_vec(),
        ProtoGenerateRequest::Trtllm(req) => req.encode_to_vec(),
        ProtoGenerateRequest::Mlx(req) => req.encode_to_vec(),
        ProtoGenerateRequest::TokenSpeed(req) => req.encode_to_vec(),
    }
}

/// One generate request a wire, its prompt the ids `ids` beside the text
/// `text`.
fn tokenized_wires(text: &str, ids: &[u32]) -> [ProtoGenerateRequest; 5] {
    let request_id = "wire".to_string();
    [
        ProtoGenerateRequest::Sglang(Box::new(sglang::GenerateRequest {
            request_id: request_id.clone(),
            tokenized: Some(sglang::TokenizedInput {
                original_text: text.to_string(),
                input_ids: ids.to_vec(),
            }),
            ..Default::default()
        })),
        ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            request_id: request_id.clone(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: text.to_string(),
                    input_ids: ids.to_vec(),
                },
            )),
            ..Default::default()
        })),
        ProtoGenerateRequest::Trtllm(Box::new(trtllm::GenerateRequest {
            request_id: request_id.clone(),
            tokenized: Some(trtllm::TokenizedInput {
                original_text: text.to_string(),
                input_token_ids: ids.to_vec(),
                query_token_ids: Vec::new(),
            }),
            ..Default::default()
        })),
        ProtoGenerateRequest::Mlx(Box::new(mlx::GenerateRequest {
            request_id: request_id.clone(),
            input: Some(mlx::generate_request::Input::Tokenized(
                mlx::TokenizedInput {
                    original_text: text.to_string(),
                    input_ids: ids.to_vec(),
                },
            )),
            ..Default::default()
        })),
        ProtoGenerateRequest::TokenSpeed(Box::new(tokenspeed::GenerateRequest {
            request_id,
            tokenized: Some(tokenspeed::TokenizedInput {
                input_ids: ids.to_vec(),
                original_text: text.to_string(),
            }),
            ..Default::default()
        })),
    ]
}

/// Holds the count against prost's read of `request`: the length `wire_len`
/// returns, the length of the bytes written, and a request that reads
/// behind the count as it read before it.
fn assert_counted(mut request: ProtoGenerateRequest, case: &str) {
    let before = encoded(&request);
    let counted = request.counted_wire_len();
    assert_eq!(counted, request.wire_len(), "{case}: against wire_len");
    assert_eq!(counted, before.len(), "{case}: against the bytes written");
    assert!(
        encoded(&request) == before,
        "{case}: the request reads as before the count"
    );
    let mut wrapped = ProtoRequest::Generate(request);
    assert_eq!(
        wrapped.counted_wire_len(),
        counted,
        "{case}: under the request wrapper"
    );
}

/// The release metric's count of a generate request's wire size is prost's
/// read of it to the byte on every wire: for ids of one, two and three
/// bytes, at every prompt length around the lengths where the length of the
/// packed ids or of the prompt message grows by a byte, whatever text stands
/// beside the ids.
#[test]
fn the_counted_wire_size_is_prosts_at_every_prompt_length() {
    // An id of each width with its two stretches of lengths: around 2^7 and
    // around 2^14 bytes of packed ids.
    const SWEEPS: [(u32, [usize; 4]); 3] = [
        (7, [0, 140, 16_350, 16_390]),
        (300, [50, 70, 8_170, 8_200]),
        (70_000, [30, 46, 5_450, 5_465]),
    ];
    let long_text = "t".repeat(16_300);
    for text in ["", "a short text", long_text.as_str()] {
        for (id, [low, low_end, high, high_end]) in SWEEPS {
            for len in (low..=low_end).chain(high..=high_end) {
                let ids = vec![id; len];
                for (wire, request) in tokenized_wires(text, &ids).into_iter().enumerate() {
                    let case = format!(
                        "wire {wire}, {len} ids of {id}, a text of {} bytes",
                        text.len()
                    );
                    assert_counted(request, &case);
                }
            }
        }
    }
}

/// The count reads an id of every width as prost does: the last id of each
/// width and the first of the next, alone and in turn, and lists longer
/// than one run of the count with a wider id in neither run, in the first,
/// in the second and in both.
#[test]
fn the_counted_wire_size_is_prosts_for_ids_of_every_width() {
    const EDGES: [u32; 10] = [
        0,
        127,
        128,
        16_383,
        16_384,
        2_097_151,
        2_097_152,
        268_435_455,
        268_435_456,
        u32::MAX,
    ];
    let mut lists: Vec<(String, Vec<u32>)> = EDGES
        .iter()
        .map(|&id| (format!("200 ids of {id}"), vec![id; 200]))
        .collect();
    lists.push((
        "the edges in turn".to_string(),
        EDGES.iter().copied().cycle().take(1_000).collect(),
    ));
    // 70,000 ids are two runs of the count; these are of one to three bytes.
    let narrow: Vec<u32> = (0..70_000_u32).map(|i| (i * 7_919) % 20_000).collect();
    let mut wide_first = narrow.clone();
    if let Some(first) = wide_first.first_mut() {
        *first = 2_097_152;
    }
    let mut wide_last = narrow.clone();
    if let Some(last) = wide_last.last_mut() {
        *last = u32::MAX;
    }
    let mut wide_both = wide_first.clone();
    if let Some(last) = wide_both.last_mut() {
        *last = 268_435_456;
    }
    lists.push(("70,000 ids, none wide".to_string(), narrow));
    lists.push(("70,000 ids, the first wide".to_string(), wide_first));
    lists.push(("70,000 ids, the last wide".to_string(), wide_last));
    lists.push((
        "70,000 ids, the first and the last wide".to_string(),
        wide_both,
    ));
    lists.push((
        "one whole run of three-byte ids".to_string(),
        vec![16_384; 65_536],
    ));
    lists.push((
        "one run and one id of three-byte ids".to_string(),
        vec![16_384; 65_537],
    ));
    for (name, ids) in &lists {
        for (wire, request) in tokenized_wires("a short text", ids).into_iter().enumerate() {
            assert_counted(request, &format!("wire {wire}, {name}"));
        }
    }
}

/// A request with no tokenized prompt (a text prompt, where the wire has
/// one, or no prompt at all) is counted by prost's read as it stands.
#[test]
fn the_counted_wire_size_of_a_request_without_prompt_ids_is_prosts() {
    let text = "a text prompt".to_string();
    let requests = [
        ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
            request_id: "wire".to_string(),
            input: Some(vllm::generate_request::Input::Text(text.clone())),
            ..Default::default()
        })),
        ProtoGenerateRequest::Mlx(Box::new(mlx::GenerateRequest {
            request_id: "wire".to_string(),
            input: Some(mlx::generate_request::Input::Text(text)),
            ..Default::default()
        })),
        ProtoGenerateRequest::Sglang(Box::default()),
        ProtoGenerateRequest::Vllm(Box::default()),
        ProtoGenerateRequest::Trtllm(Box::default()),
        ProtoGenerateRequest::Mlx(Box::default()),
        ProtoGenerateRequest::TokenSpeed(Box::default()),
    ];
    for (case, request) in requests.into_iter().enumerate() {
        assert_counted(request, &format!("request {case}"));
    }
}
