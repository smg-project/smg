use super::*;

fn reference_parse(name: &str) -> Option<EngineHash> {
    match name.trim().to_ascii_lowercase().replace('_', "-").as_str() {
        "sglang" => Some(EngineHash::Sglang),
        "vllm-sha256-cbor" => Some(EngineHash::VllmSha256Cbor),
        _ => None,
    }
}

fn reference_sglang_page(prior: Option<&Digest32>, words: &[u32]) -> Digest32 {
    let mut bytes = Vec::with_capacity(prior.map_or(0, |_| 32) + words.len() * 4);
    if let Some(prior) = prior {
        bytes.extend_from_slice(prior);
    }
    for &word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    Sha256::digest(&bytes).into()
}

fn reference_vllm_block(
    parent: Option<&Digest32>,
    tokens: &[u32],
    extra_keys: Option<&[VllmExtraKey]>,
) -> Digest32 {
    let mut buf = Vec::new();
    cbor::array(&mut buf, 3);
    let none = {
        let mut h = Sha256::new();
        cbor::text(&mut h, VLLM_NONE_HASH_SEED);
        let d: Digest32 = h.finalize().into();
        d
    };
    cbor::bytes(&mut buf, parent.unwrap_or(&none));
    cbor::array(&mut buf, tokens.len());
    for &token in tokens {
        cbor::uint(&mut buf, u64::from(token));
    }
    match extra_keys {
        None => cbor::null(&mut buf),
        Some(keys) => {
            cbor::array(&mut buf, keys.len());
            for key in keys {
                match key {
                    VllmExtraKey::Lora { name, path } => {
                        cbor::array(&mut buf, 3);
                        cbor::text(&mut buf, "lora");
                        cbor::text(&mut buf, name);
                        cbor::text(&mut buf, path);
                    }
                    VllmExtraKey::Mm { identifier, offset } => {
                        cbor::array(&mut buf, 3);
                        cbor::text(&mut buf, "mm");
                        cbor::text(&mut buf, identifier);
                        cbor::int(&mut buf, *offset);
                    }
                    VllmExtraKey::CacheSalt(salt) => {
                        cbor::array(&mut buf, 2);
                        cbor::text(&mut buf, "cache_salt");
                        cbor::text(&mut buf, salt);
                    }
                    VllmExtraKey::PromptEmbeds(digest) => {
                        cbor::array(&mut buf, 2);
                        cbor::text(&mut buf, "prompt_embeds");
                        cbor::bytes(&mut buf, digest);
                    }
                }
            }
        }
    }
    Sha256::digest(&buf).into()
}

#[test]
fn parse_matches_reference_across_case_separators_unicode_and_invalid_inputs() {
    let cases = [
        "",
        "   ",
        "\t\r\n",
        "\u{00a0}sglang\u{3000}",
        "sglang",
        "SGLANG",
        "SgLaNg",
        "sgl_ang",
        "sgl-ang",
        "sglang_",
        "sglang-",
        "sglang2",
        "sglan",
        "vllm-sha256-cbor",
        "VLLM-SHA256-CBOR",
        "vllm_sha256_cbor",
        "VLLM_SHA256_CBOR",
        "vllm_sha256-cbor",
        "vllm-sha256_cbor",
        "\u{00a0} vLlM_sHa256-CbOr \t\n",
        "vllm-sha256-cbo",
        "vllm-sha256-cborx",
        "vllm-sha256-cbor-",
        "vllm--sha256-cbor",
        "vllm.sha256.cbor",
        "vllm-sha256-cbör",
        "vllm-sha256-cb\u{0130}r",
        "sgl\u{0130}ng",
    ];
    for case in cases {
        assert_eq!(
            EngineHash::parse(case),
            reference_parse(case),
            "case={case:?}"
        );
    }
}

#[test]
fn vllm_none_hash_is_repeatable_and_matches_direct_cbor_sha256() {
    let mut direct = Sha256::new();
    cbor::text(&mut direct, VLLM_NONE_HASH_SEED);
    let expected: Digest32 = direct.finalize().into();
    for _ in 0..8 {
        assert_eq!(vllm_none_hash(), expected);
    }
}

#[test]
fn sglang_page_matches_reference_across_chunk_boundaries() {
    let prior = sglang_salt_seed("chunk-boundary-seed");
    for len in [
        0usize, 1, 2, 15, 16, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257, 513,
    ] {
        let words: Vec<u32> = (0..len)
            .map(|i| match i {
                0 => 0,
                1 => 1,
                2 => 0x0102_0304,
                3 => u32::MAX,
                _ => (i as u32).wrapping_mul(0x9e37_79b1),
            })
            .collect();
        assert_eq!(
            sglang_page(None, &words),
            reference_sglang_page(None, &words),
            "len={len} prior=None"
        );
        assert_eq!(
            sglang_page(Some(&prior), &words),
            reference_sglang_page(Some(&prior), &words),
            "len={len} prior=Some"
        );
    }
}

#[test]
fn vllm_block_matches_reference_across_sizes_and_oversized_extra_keys() {
    let parent = vllm_block(None, &[1, 2, 3, 4], None);
    for len in [0usize, 1, 16, 63, 64, 65, 128, 256, 300] {
        let tokens: Vec<u32> = (0..len)
            .map(|i| match i % 7 {
                0 => 0,
                1 => 23,
                2 => 24,
                3 => 255,
                4 => 256,
                5 => 65_536,
                _ => u32::MAX - i as u32,
            })
            .collect();
        assert_eq!(
            vllm_block(None, &tokens, None),
            reference_vllm_block(None, &tokens, None),
            "len={len} root"
        );
        assert_eq!(
            vllm_block(Some(&parent), &tokens, None),
            reference_vllm_block(Some(&parent), &tokens, None),
            "len={len} chained"
        );
    }

    for blob_len in [0usize, 1, 255, 256, 257, 512] {
        let extra = [
            VllmExtraKey::Lora {
                name: "adapter".to_string(),
                path: "/p".repeat(blob_len / 2),
            },
            VllmExtraKey::Mm {
                identifier: "img".to_string(),
                offset: if blob_len % 2 == 0 { -257 } else { 65_536 },
            },
            VllmExtraKey::CacheSalt("s".repeat(blob_len)),
            VllmExtraKey::PromptEmbeds(vec![0x5au8; blob_len]),
        ];
        assert_eq!(
            vllm_block(None, &[7, 8, 9], Some(&extra)),
            reference_vllm_block(None, &[7, 8, 9], Some(&extra)),
            "blob_len={blob_len}"
        );
    }
}

#[test]
fn cbor_uints_batches_into_stack_chunks_and_matches_single_uint() {
    #[derive(Default)]
    struct Recorder {
        puts: Vec<Vec<u8>>,
    }
    impl cbor::Sink for Recorder {
        fn put(&mut self, bytes: &[u8]) {
            self.puts.push(bytes.to_vec());
        }
    }

    // Empty slice emits zero puts.
    let mut empty = Recorder::default();
    cbor::uints(&mut empty, &[]);
    assert!(empty.puts.is_empty());

    // 16 typical tokens (48 bytes <= 64) emit a single batched put.
    let tokens: Vec<u32> = (1_000..1_016).collect();
    let mut single = Recorder::default();
    cbor::uints(&mut single, &tokens);
    assert_eq!(single.puts.len(), 1);
    assert_eq!(single.puts[0].len(), 48);

    // Exact flush boundary: 59 one-byte tokens fill `len == 59 == SHA_BUF_BYTES - 5`, so the next
    // 5-byte token fits inside the first chunk (`len == 64`), and one more triggers a second put.
    let mut boundary = vec![1u32; SHA_BUF_BYTES - 5];
    boundary.push(u32::MAX);
    let mut fits_one = Recorder::default();
    cbor::uints(&mut fits_one, &boundary);
    assert_eq!(fits_one.puts.len(), 1);
    assert_eq!(fits_one.puts[0].len(), SHA_BUF_BYTES);

    boundary.push(2);
    let mut spills = Recorder::default();
    cbor::uints(&mut spills, &boundary);
    assert_eq!(spills.puts.len(), 2);
    assert_eq!(spills.puts[0].len(), SHA_BUF_BYTES);
    assert_eq!(spills.puts[1], vec![2]);

    // Every CBOR u32 width border matches scalar `cbor::uint`.
    let borders = [
        0u32,
        1,
        23,
        24,
        255,
        256,
        65_535,
        65_536,
        u32::MAX - 1,
        u32::MAX,
    ];
    let mut batched = Vec::new();
    cbor::uints(&mut batched, &borders);
    let mut scalar = Vec::new();
    for &v in &borders {
        cbor::uint(&mut scalar, u64::from(v));
    }
    assert_eq!(batched, scalar);
}
