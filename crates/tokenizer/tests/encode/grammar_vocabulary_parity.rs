//! The vocabulary a grammar compiler reads from a tiktoken checkpoint, against the checkpoint's
//! own tokenizer.
//!
//! A grammar compiler needs every id's bytes. The reference is what xgrammar's Hugging Face
//! integration builds from the checkpoint's own (remote code) tokenizer over the model's
//! `vocab_size`; `scripts/oracle/grammar_vocabulary.py` prints each row of [`CHECKPOINTS`] from
//! it. Here the same listing is read from this crate's tokenizer: an id's raw bytes
//! ([`Decoder::token_bytes`]) or, for a special or added token, its name. The two agree on every
//! id exactly when the digests are equal.
//!
//! The tokenizer files come from the public repositories at the pinned commits, once, into
//! `.tokenizer_cache/grammar_vocabulary/`.

use std::{fs, path::PathBuf};

use llm_tokenizer::create_tokenizer;

use crate::common::{self, hub_fetch};

const CACHE_DIR: &str = ".tokenizer_cache/grammar_vocabulary";

/// Repository, commit, the model's `vocab_size`, and the reference digest.
const CHECKPOINTS: &[(&str, &str, u32, &str)] = &[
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

#[expect(clippy::expect_used, reason = "test helper — panics are intentional")]
#[expect(clippy::panic, reason = "test helper — panics are intentional")]
fn cached(repo: &str, revision: &str) -> PathBuf {
    let _guard = hub_fetch::download_lock();
    let dir = PathBuf::from(CACHE_DIR).join(format!("{}@{revision}", repo.replace('/', "--")));
    fs::create_dir_all(&dir).expect("Failed to create cache directory");
    for file in ["tiktoken.model", "tokenizer_config.json"] {
        let path = dir.join(file);
        if path.exists() {
            continue;
        }
        let url = format!("https://huggingface.co/{repo}/resolve/{revision}/{file}");
        let answer = hub_fetch::fetch(&common::http_client(), &url)
            .unwrap_or_else(|e| panic!("Failed to download {url}: {e}"));
        assert!(
            answer.status.is_success(),
            "Failed to download {url}: HTTP {}",
            answer.status
        );
        // Renamed into place, so a failed write leaves no short file a later run would trust.
        let part = dir.join(format!("{file}.part"));
        fs::write(&part, answer.body).expect("Failed to write to cache");
        fs::rename(&part, &path).expect("Failed to move download into place");
    }
    dir
}

#[test]
fn tiktoken_vocabularies_match_the_checkpoints_own_tokenizers() {
    let mut differing = Vec::new();
    for &(repo, revision, vocab_size, reference) in CHECKPOINTS {
        let dir = cached(repo, revision);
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
        if digest.as_str() != reference || unnamed != 0 {
            differing.push(format!("{repo}: {digest}, {unnamed} ids without a token"));
        }
        // Nothing past the model's vocabulary, as the checkpoint's own tokenizer has it.
        if tokenizer.id_to_token(vocab_size).is_some() {
            differing.push(format!("{repo}: a token at id {vocab_size}"));
        }
    }
    assert!(differing.is_empty(), "{differing:#?}");
}
