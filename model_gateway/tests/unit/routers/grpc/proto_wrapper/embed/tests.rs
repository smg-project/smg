use super::{super::request::ProtoRequest, *};

/// Both counters of the embed pair come from the wire's own fields, on each wire.
#[test]
fn embed_counters_read_each_wires_own_fields() {
    let one = ProtoEmbedComplete::Sglang(sglang::EmbedResponse {
        embedding_dim: 7,
        prompt_tokens: 3,
        ..Default::default()
    });
    let other = ProtoEmbedComplete::Vllm(vllm::EmbedResponse {
        embedding_dim: 11,
        prompt_tokens: 5,
        ..Default::default()
    });
    assert_eq!((one.prompt_tokens(), one.embedding_dim()), (3, 7));
    assert_eq!((other.prompt_tokens(), other.embedding_dim()), (5, 11));
}

/// The embedding comes from the wire's own vector, on each wire.
#[test]
fn the_embedding_reads_each_wires_own_vector() {
    let one = ProtoEmbedComplete::Sglang(sglang::EmbedResponse {
        embedding: vec![0.5, 0.25],
        ..Default::default()
    });
    let other = ProtoEmbedComplete::Vllm(vllm::EmbedResponse {
        embedding: vec![0.125],
        ..Default::default()
    });
    assert_eq!(one.embedding(), &[0.5, 0.25][..]);
    assert_eq!(other.embedding(), &[0.125][..]);
}

/// The bytes prost writes for the request, whichever its wire.
fn encoded(request: &ProtoEmbedRequest) -> Vec<u8> {
    use prost::Message;
    match request {
        ProtoEmbedRequest::Sglang(req) => req.encode_to_vec(),
        ProtoEmbedRequest::Vllm(req) => req.encode_to_vec(),
    }
}

/// One embedding request a wire, its input the ids `ids` beside the text
/// `text`.
fn tokenized_wires(text: &str, ids: &[u32]) -> [ProtoEmbedRequest; 2] {
    [
        ProtoEmbedRequest::Sglang(Box::new(sglang::EmbedRequest {
            request_id: "wire".to_string(),
            tokenized: Some(sglang::TokenizedInput {
                original_text: text.to_string(),
                input_ids: ids.to_vec(),
            }),
            ..Default::default()
        })),
        ProtoEmbedRequest::Vllm(Box::new(vllm::EmbedRequest {
            request_id: "wire".to_string(),
            tokenized: Some(vllm::TokenizedInput {
                original_text: text.to_string(),
                input_ids: ids.to_vec(),
            }),
        })),
    ]
}

/// Holds the count against prost's read of `request`: the length `wire_len`
/// returns, the length of the bytes written, and a request that reads
/// behind the count as it read before it.
fn assert_counted(mut request: ProtoEmbedRequest, case: &str) {
    let before = encoded(&request);
    let counted = request.counted_wire_len();
    assert_eq!(counted, request.wire_len(), "{case}: against wire_len");
    assert_eq!(counted, before.len(), "{case}: against the bytes written");
    assert!(
        encoded(&request) == before,
        "{case}: the request reads as before the count"
    );
    let mut wrapped = ProtoRequest::Embed(request);
    assert_eq!(
        wrapped.counted_wire_len(),
        counted,
        "{case}: under the request wrapper"
    );
}

/// The release metric's count of an embedding request's wire size is
/// prost's read of it to the byte on both wires: at every input length
/// around the lengths where a length prefix grows by a byte, for ids of
/// every width, for a list longer than one run of the count with and
/// without a wider id, and for a request with no tokenized input.
#[test]
fn the_counted_wire_size_of_an_embedding_request_is_prosts() {
    let mut lists: Vec<Vec<u32>> = (0..=140)
        .chain(16_350..=16_390)
        .map(|len| vec![7; len])
        .collect();
    lists.push(vec![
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
    ]);
    let mut long: Vec<u32> = (0..70_000_u32).map(|i| (i * 7_919) % 20_000).collect();
    lists.push(long.clone());
    if let Some(last) = long.last_mut() {
        *last = u32::MAX;
    }
    lists.push(long);
    for text in ["", "a short text"] {
        for ids in &lists {
            for (wire, request) in tokenized_wires(text, ids).into_iter().enumerate() {
                let case = format!(
                    "wire {wire}, {} ids, a text of {} bytes",
                    ids.len(),
                    text.len()
                );
                assert_counted(request, &case);
            }
        }
    }
    let bare = [
        ProtoEmbedRequest::Sglang(Box::default()),
        ProtoEmbedRequest::Vllm(Box::default()),
    ];
    for (wire, request) in bare.into_iter().enumerate() {
        assert_counted(request, &format!("wire {wire}, no tokenized input"));
    }
}
