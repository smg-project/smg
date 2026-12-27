//! Every id's bytes over the model's `vocab_size` as a grammar compiler reads them from this
//! crate's tokenizer (`Decoder::token_bytes`, else the token string), against what xgrammar's
//! Hugging Face integration takes from the checkpoint's own tokenizer: equal digests mean every
//! id agrees. `scripts/oracle/grammar_vocabulary.py` prints each pinned row. The files come from
//! the public repositories at the pinned commits, once, into
//! `.tokenizer_cache/grammar_vocabulary/`.

use std::path::PathBuf;

use llm_tokenizer::create_tokenizer;

use crate::common::{self, hub_fetch};

const CACHE_DIR: &str = ".tokenizer_cache/grammar_vocabulary";

/// Repository, commit, the model's `vocab_size`, and the reference digest.
type Checkpoint = (&'static str, &'static str, u32, &'static str);

const TIKTOKEN: &[Checkpoint] = &[
    (
        "moonshotai/Kimi-K2.5",
        "94b44e57fb4797fde1c1872bed70aef3c93a07f6",
        163840,
        "2fea5d257d396dc7cf7314a2f117e0e3da0ba56f3d72186dec88c397fba9b76b",
    ),
    (
        "moonshotai/Kimi-K2.6",
        "7eb5002f6aadc958aed6a9177b7ed26bb94011bb",
        163840,
        "2fea5d257d396dc7cf7314a2f117e0e3da0ba56f3d72186dec88c397fba9b76b",
    ),
    (
        "moonshotai/Kimi-K3",
        "0352df43ab9ad7b90c37b473adbcdda2d4a7a66b",
        163840,
        "0d9373a94a7393ad99c1001a4554d72fc1718e9e46678723bf39b46dc45511bc",
    ),
    (
        "moonshotai/Kimi-K3.1-Pro",
        "c51ef0766d2cef8b78c972f97710245f9866c939",
        163840,
        "0d9373a94a7393ad99c1001a4554d72fc1718e9e46678723bf39b46dc45511bc",
    ),
    (
        "nvidia/Kimi-K2.5-NVFP4",
        "0fd0a5e6879298d3476e3b61852a79792a35ae3d",
        163840,
        "2fea5d257d396dc7cf7314a2f117e0e3da0ba56f3d72186dec88c397fba9b76b",
    ),
    (
        "nvidia/Kimi-K2.6-NVFP4",
        "2fd3a800dedd098b8327eb49e93ebc75f85da19f",
        163840,
        "2fea5d257d396dc7cf7314a2f117e0e3da0ba56f3d72186dec88c397fba9b76b",
    ),
    (
        "nvidia/Kimi-K2.7-Code-NVFP4",
        "9f28d60908c98034bb288e755566764eac77cc0d",
        163840,
        "2fea5d257d396dc7cf7314a2f117e0e3da0ba56f3d72186dec88c397fba9b76b",
    ),
    (
        "Qwen/Qwen4-35B-A3B",
        "c93e56b88723044caa5fb44d752795e41f7a0cc8",
        248320,
        "16ab352a304ab8fac81ae2fd650ed19fbbcf50a801663d6babb0715215b7ec49",
    ),
    (
        "Qwen/Qwen4-35B-A3B-FP8",
        "96ea0a8503cae69ab63ba4710bce595e50d2998e",
        248320,
        "16ab352a304ab8fac81ae2fd650ed19fbbcf50a801663d6babb0715215b7ec49",
    ),
];

const TOKENIZER_JSON: &[Checkpoint] = &[
    (
        "Amazon-FMR/Ergo",
        "6c3135eb42c8ef2ae46eb693e1a503f57432ff26",
        262144,
        "722ba0a0026923625c74b6b051cd07142753c1c345f7f14b305c0549fce62712",
    ),
    (
        "Amazon-FMR/Ergo-bf16",
        "173c7520f36aca27fd694aeb5835c42b1a182827",
        262144,
        "722ba0a0026923625c74b6b051cd07142753c1c345f7f14b305c0549fce62712",
    ),
    (
        "amd/GLM-5.3-Flash-Quark-MXFP4",
        "b5688f25491202978c19c4d036eef579f61bbe07",
        154880,
        "f223b4bf91249fa2b30e1b9a785df2ddc42f196b850e155c551565e23cb462fc",
    ),
    (
        "amd/GLM-5.3-Quark-MXFP4-AttnFP8",
        "6d884236d374188085584333d8672ec534afdc27",
        154880,
        "f223b4bf91249fa2b30e1b9a785df2ddc42f196b850e155c551565e23cb462fc",
    ),
    (
        "amd/gpt-oss-120b-w-mxfp4-a-fp8",
        "67f173edc7899c7cc8322de699df6b849d8448e9",
        201088,
        "29f64091cbb259c1eefcb342b9a0367f2b8f72144400f8457c9241e92dc03461",
    ),
    (
        "amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4",
        "ecc220db44dca24beace6208b4b551f3128f8fbf",
        202048,
        "a4bc794a0290a3addfb7f7905ecc3b99437d4e13f479d7ceb76f8ce035e23907",
    ),
    (
        "amd/Qwen3.8-Flash-Next-Quark-MXFP4",
        "71ba1321dbf6330448e8b05851186d01e0c70c77",
        248320,
        "e4187a4bfe61038a5f32c78fcfe7605f2de3b064fc720b140f98503e6427bd57",
    ),
    (
        "amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8",
        "bd6e49d9abfe0ce1da53a45593daaee83580035b",
        248320,
        "e4187a4bfe61038a5f32c78fcfe7605f2de3b064fc720b140f98503e6427bd57",
    ),
    (
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "314113f8a7dadb388215396ba5fbee2c610a04d6",
        129280,
        "a8d5c5211c775adc0480b9d76ce7c6785809c4a57a40a4e36f2b1eb6754705aa",
    ),
    (
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "08c8657f02291e11b6f6b63e0e16014f8e748518",
        129280,
        "a8d5c5211c775adc0480b9d76ce7c6785809c4a57a40a4e36f2b1eb6754705aa",
    ),
    (
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "1589ebaad349c28fa53ee02584ff0b48c1728522",
        129280,
        "a8d5c5211c775adc0480b9d76ce7c6785809c4a57a40a4e36f2b1eb6754705aa",
    ),
    (
        "lightseekorg/Inkling-MXFP4",
        "bc3fdef230dd1432e8ae769159c16d893d3020ed",
        201024,
        "8dd22f922226d4fdf968646eefa206da6b1da4997fe2a367b4523cb92623ff1e",
    ),
    (
        "MiniMaxAI/MiniMax-M3",
        "8f11016727d9e05be3ca12d45ce8ad88ccb2bafe",
        200064,
        "2039c20c44c68541346ae290f255a58e5e81b99bd452991cb4cfe6fb8406b865",
    ),
    (
        "MiniMaxAI/MiniMax-M3.1-Flash",
        "ce7f4df87d2e05262f5775f373dac4772f134041",
        200064,
        "2039c20c44c68541346ae290f255a58e5e81b99bd452991cb4cfe6fb8406b865",
    ),
    (
        "nvidia/GLM-5.2-NVFP4",
        "53e0691e21895a3863a606dfd12910c69eba94ab",
        154880,
        "f223b4bf91249fa2b30e1b9a785df2ddc42f196b850e155c551565e23cb462fc",
    ),
    (
        "nvidia/MiniMax-M3-NVFP4",
        "901464083161bf8612a29ff7ad29914cd4ab4a85",
        200064,
        "2039c20c44c68541346ae290f255a58e5e81b99bd452991cb4cfe6fb8406b865",
    ),
    (
        "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
        "ff433f5493e25d631c9f12b5d55c674229923d02",
        131072,
        "2af6190b0789d0572be9bca85be9f891c80de645f4c3ba4834facbc4a429cb58",
    ),
    (
        "nvidia/Qwen3.5-122B-A10B-NVFP4",
        "98915d837c4e7c87ac8296d02e89de19b3207e6d",
        248320,
        "e4187a4bfe61038a5f32c78fcfe7605f2de3b064fc720b140f98503e6427bd57",
    ),
    (
        "nvidia/Qwen3.5-397B-A17B-NVFP4",
        "12b28061efd8145b11226e4fab2528ee4f39ef09",
        248320,
        "e4187a4bfe61038a5f32c78fcfe7605f2de3b064fc720b140f98503e6427bd57",
    ),
    (
        "nvidia/Qwen3.8-Flash-Next-NVFP4",
        "fc694b54fb0174e0913e6adf86691ef85a4ead47",
        248320,
        "e4187a4bfe61038a5f32c78fcfe7605f2de3b064fc720b140f98503e6427bd57",
    ),
    (
        "openai/gpt-oss-120b",
        "b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
        201088,
        "29f64091cbb259c1eefcb342b9a0367f2b8f72144400f8457c9241e92dc03461",
    ),
    (
        "openai/gpt-oss-20b",
        "6cee5e81ee83917806bbde320786a8fb61efebee",
        201088,
        "29f64091cbb259c1eefcb342b9a0367f2b8f72144400f8457c9241e92dc03461",
    ),
    (
        "Qwen/Qwen3-0.6B",
        "c1899de289a04d12100db370d81485cdf75e47ca",
        151936,
        "904c85b232aa7935696dc6579db012460fb6037306f5422969a6fe7eed396c51",
    ),
    (
        "Qwen/Qwen3.5-122B-A10B",
        "dc4d348443bc740c68e2d77492492c11606384d5",
        248320,
        "e4187a4bfe61038a5f32c78fcfe7605f2de3b064fc720b140f98503e6427bd57",
    ),
    (
        "Qwen/Qwen3.5-27B",
        "81a287ca484a5e71148f5beb7f367bb5286d70f9",
        248320,
        "e4187a4bfe61038a5f32c78fcfe7605f2de3b064fc720b140f98503e6427bd57",
    ),
    (
        "Qwen/Qwen3.5-35B-A3B",
        "2508b2437e382c605eb0fc52b83f5545960f6b4a",
        248320,
        "e4187a4bfe61038a5f32c78fcfe7605f2de3b064fc720b140f98503e6427bd57",
    ),
    (
        "Qwen/Qwen3.5-35B-A3B-FP8",
        "9d1823d2dee688a6b25e77009dc727688c44936e",
        248320,
        "e4187a4bfe61038a5f32c78fcfe7605f2de3b064fc720b140f98503e6427bd57",
    ),
    (
        "Qwen/Qwen3.8-2.4T-A95B",
        "4f885e51d6bbfee5866446d56d3f96f336c39723",
        248320,
        "e4187a4bfe61038a5f32c78fcfe7605f2de3b064fc720b140f98503e6427bd57",
    ),
    (
        "Qwen/Qwen3.8-27B-FP8",
        "c3a462cc3d38cf351f3b26cbd763469eeb74ef81",
        248320,
        "e4187a4bfe61038a5f32c78fcfe7605f2de3b064fc720b140f98503e6427bd57",
    ),
    (
        "Qwen/Qwen3.8-Flash-Next-FP8",
        "7fb48d708ca6cd8eeed8f4db0433be18af96984f",
        248320,
        "e4187a4bfe61038a5f32c78fcfe7605f2de3b064fc720b140f98503e6427bd57",
    ),
    (
        "reflection/Beam-1.0-501B-A23B",
        "26ffcbfd40e0167180348f80658bc36f33fe9b10",
        151936,
        "42ae7c37380d923384e49d890e3b98f83b6bc952b9d0e36d216e6ccf948551fe",
    ),
    (
        "reflection/Beam-1.0-501B-A23B-FP8",
        "a94a81409022ec1bc1e3f5c85adc3eee61ba7867",
        151936,
        "42ae7c37380d923384e49d890e3b98f83b6bc952b9d0e36d216e6ccf948551fe",
    ),
    (
        "reflection/Beam-1.0-501B-A23B-NVFP4",
        "bf06a4cef0664104f4dec6b2dd6777c5ff8be2d8",
        151936,
        "42ae7c37380d923384e49d890e3b98f83b6bc952b9d0e36d216e6ccf948551fe",
    ),
    (
        "thinkingmachines/Inkling",
        "828496eeae4c243ff1a22f7f28ff83694f2f7bc9",
        201024,
        "8dd22f922226d4fdf968646eefa206da6b1da4997fe2a367b4523cb92623ff1e",
    ),
    (
        "thinkingmachines/Inkling-2-Mini",
        "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
        201024,
        "5c98d4908d60f0764d09fdee05c050e13706db9b37c65d42e646a52fb613ec87",
    ),
    (
        "thinkingmachines/Inkling-2-Small",
        "885d78bfca61a7e9a498e33cfa7ad35850533b8c",
        201024,
        "5c98d4908d60f0764d09fdee05c050e13706db9b37c65d42e646a52fb613ec87",
    ),
    (
        "thinkingmachines/Inkling-NVFP4",
        "42a75a99a40eb2ba1e0717db6357a0bf15205044",
        201024,
        "8dd22f922226d4fdf968646eefa206da6b1da4997fe2a367b4523cb92623ff1e",
    ),
    (
        "zai-org/GLM-5.2",
        "cf457fa734ab149ffef225f80893eb38c6ff5cdc",
        154880,
        "f223b4bf91249fa2b30e1b9a785df2ddc42f196b850e155c551565e23cb462fc",
    ),
    (
        "zai-org/GLM-5.3",
        "ba32f8c19c8738e2c57c71798c601d477a7bf844",
        154880,
        "f223b4bf91249fa2b30e1b9a785df2ddc42f196b850e155c551565e23cb462fc",
    ),
    (
        "zai-org/GLM-5.3-Flash",
        "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
        154880,
        "f223b4bf91249fa2b30e1b9a785df2ddc42f196b850e155c551565e23cb462fc",
    ),
];

/// The checkpoint's files, or the error of a hub that gave no answer.
fn cached(repo: &str, revision: &str, files: &[(&str, usize)]) -> reqwest::Result<PathBuf> {
    let dir = PathBuf::from(CACHE_DIR).join(format!("{}@{revision}", repo.replace('/', "--")));
    let client = common::http_client();
    for &(file, min_bytes) in files {
        let url = format!("https://huggingface.co/{repo}/resolve/{revision}/{file}");
        hub_fetch::cached_download_if_answered(&client, &url, &dir.join(file), min_bytes)?;
    }
    Ok(dir)
}

/// Fails on a checkpoint whose vocabulary differs from the reference; skips, saying so, when the
/// hub gives no answer for files the cache lacks.
#[expect(clippy::expect_used, reason = "test helper — panics are intentional")]
#[expect(clippy::panic, reason = "test helper — panics are intentional")]
#[expect(clippy::print_stdout, reason = "test diagnostic output")]
fn assert_parity(checkpoints: &[Checkpoint], files: &[(&str, usize)]) {
    let mut differing = Vec::new();
    for &(repo, revision, vocab_size, reference) in checkpoints {
        let dir = match cached(repo, revision, files) {
            Ok(dir) => dir,
            Err(error) => {
                println!("grammar vocabulary parity stopped at {repo} (transport error): {error}");
                break;
            }
        };
        let tokenizer = create_tokenizer(dir.to_str().expect("a UTF-8 path"))
            .unwrap_or_else(|e| panic!("{repo}: {e}"));
        let mut digest = blake3::Hasher::new();
        let mut unnamed = 0;
        for id in 0..vocab_size {
            let token = tokenizer
                .token_bytes(id)
                .or_else(|| tokenizer.id_to_token(id).map(String::into_bytes))
                .unwrap_or_default();
            unnamed += usize::from(token.is_empty());
            digest.update(&(token.len() as u32).to_le_bytes());
            digest.update(&token);
        }
        let digest = digest.finalize().to_hex();
        if digest.as_str() != reference {
            differing.push(format!("{repo}: {digest}, {unnamed} ids without a token"));
        }
        // A tiktoken vocabulary ends where the model's does: `vocab_size()` is its largest id
        // plus one, Python's `len()`.
        let tiktoken = files.iter().any(|&(file, _)| file == "tiktoken.model");
        if tiktoken && tokenizer.vocab_size() != vocab_size as usize {
            differing.push(format!(
                "{repo}: vocab_size() is {}",
                tokenizer.vocab_size()
            ));
        }
    }
    assert!(differing.is_empty(), "{differing:#?}");
}

#[test]
fn tiktoken_vocabularies_match_the_checkpoints_own_tokenizers() {
    assert_parity(
        TIKTOKEN,
        &[
            ("tiktoken.model", 1_000_000),
            ("tokenizer_config.json", 500),
        ],
    );
}

#[test]
#[ignore = "downloads the tokenizer.json of 40 checkpoints (some 700 MB)"]
fn tokenizer_json_vocabularies_match_the_checkpoints_own_tokenizers() {
    assert_parity(
        TOKENIZER_JSON,
        &[
            ("tokenizer.json", 1_000_000),
            ("tokenizer_config.json", 500),
        ],
    );
}
