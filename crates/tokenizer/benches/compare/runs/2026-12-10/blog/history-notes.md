# `crates/tokenizer` (`llm-tokenizer`): engineering history, 2026-08-25 to 2026-12-08

Source: `git log origin/main -- crates/tokenizer` and the tree at `origin/main` (tip `ac16c079d`, 2026-12-10; last tokenizer commit `34abd039c`, 2026-12-08).

**Limits of this evidence**

- The clone is shallow. The oldest commit is `4ddb7474f` (2026-08-25); the crate already existed then, and nothing earlier is visible.
- Every commit is a squash whose message is a subject line plus trailers. No commit message carries a measured number. Every number below comes from a file a commit added or changed, cited with the commit that last wrote it.
- I read code and history only. I ran no test and no benchmark.

## 1. Timeline

### Phase 0: wrapper era, 25 Aug to 5 Oct (about 19 commits)

At `4ddb7474f` the crate was about 13,000 lines in `src/`: a wrapper over `tokenizers` 0.23.1 and `tiktoken-rs` 0.12, with the L0/L1 caches, minijinja chat templates, and hand-ported DeepSeek and Kimi prompt encoders already present. Work in this phase was model enablement.

- `5343e759e` 09-06, `1369a2456` 09-17: Kimi-K3 prompt segments and prompt parity fixes.
- `c030e5d09` 09-14: DeepSeek-V4.1 native renderer "with reference parity fixtures"; adds `scripts/oracle/`.
- `56da8f693` 09-21: cache activity metrics.

### Phase 1: reference fixtures and the first native paths, 6 to 18 Oct (about 85 commits)

- `200ed03b1` 10-06: adds `tests/bellwether_fixtures.rs`, checking encode and incremental decode against recorded references. `0d0808f2e` 10-07 adds the CI workflow.
- `910162c69` 10-08: adds `src/byte_level.rs`, incremental decode from a per-id byte table instead of decoding a window twice per token. `d0ba89982` 10-09 does the same for tiktoken streams.
- `635b19235` 10-09: **native encode path for byte-level BPE** (`src/native/`, +6,421 lines). It had its own pre-tokenizer matcher, but pieces were still merged by the `tokenizers` BPE model, and non-NFC text and `add_special_tokens=true` went back to `tokenizers` (its own module doc at that commit).
- `b36fb2503` 10-09: CI pins a 78-model fixture tree; the known-differences list becomes non-empty for the first time.
- 10-09 to 10-10: about 15 chat-template fixes, each making minijinja match transformers/Jinja2 (`50d01d0e9`, `8364ee76d`, `c5645d583`, `0a48950a3`, `beb9a1f2f`).
- `6076f5956`, `2051e71a9`, `0adc9159a` 10-09/10: bound and release the per-thread word and piece caches.
- `aa50e5559`, `567d18a7f`, `836c61530` 10-11/12: ByteFallback streaming emits characters as they complete.
- `39bfd2cfe` 10-13: opt-in `tokenizers-v1` feature. `benches/v1/RESULTS.md` (this commit) reports single-caller encode speedups of 5.83x to 11.75x over the then-default wrapper on four models.
- `94fd83e79` 10-13: table-driven full decode, at first opt-in. `benches/decode/RESULTS.md` (this commit) reports 16.72x to 18.52x on the mixed workload across four models.
- `d937b085b` 10-13, `eadda8763` 10-14: piece-table decode for sentencepiece-style vocabularies (`src/byte_fallback.rs`).
- `6c3521db1` 10-13: `src/encode_path.rs`, one place that chooses the encode path and records why others declined.
- `fd2017f03` 10-16: long prompts encode unit by unit on the thread pool.
- `a6682e367` 10-16 (outside the crate): `scripts/bench_gate.py` and `.github/bench-gates/tokenizer.toml`; benchmark jobs now fail a PR on regression.
- `7cef88403` 10-16, `8bc21e294` 10-17: the known-differences list grows (combining-mark splits in four vocabularies), then is emptied.

### Phase 2: hardening against fixtures, 19 Oct to 1 Nov (about 55 commits)

- `5a8f095c3` 10-23, `df0d113c8` 10-22, `e2aed5fc8` 10-23: the pre-tokenizer matcher becomes a compiled program with an explicit choice stack and table-driven ASCII classes.
- `38f4c675c` 10-23, `b5e259c12` 11-02, `29344b61c` 11-03: Llama-class checkpoints encode "as their reference class", not as the legacy file pipeline.
- `54c9b5492`, `b6421b1d5`, `414474d98`, `1e9850f1c`, `2d207e263` 10-22/23: Python `repr`, `str` and `tojson(indent=)` semantics; template files read byte for byte.
- `7e0d29ac9` 10-23: CI unpacks hand-written sets plus a sample of benchmark sets; a known-unloaded list appears.
- `13ef87223` 10-25: fixes the v1 pipeline's Metaspace added-token cut.
- `282fa457a` 10-23, `d9c13e22c` 10-26: decoders append into the caller's buffer.

### Phase 3: the encoder becomes self-sufficient, 2 to 16 Nov (about 140 commits)

- `a058e94ac` 11-03: **the native path merges its own cache misses** over the model's merges (`native/merge.rs`).
- `cf92485ac` 11-03, `ab6171dba` 11-03, `c79c1ab7c` 11-06: common pre-tokenizer shapes run as single-pass scanners (`native/chain.rs`, `scan.rs`, `cased.rs`) instead of the backtracking program.
- `473fbde09` 11-03: native path frames special tokens and normalizes non-NFC text itself.
- `61130ef26` 11-03: packed piece tables, one seeded from the vocabulary and shared by all threads.
- `c747395b1` 11-03: a tokenizer.json truncation/padding block is cleared at load.
- `6747edc18` 11-04: `tests/allocation_pins.rs`.
- `4a22ade1e` 11-05: byte-level table decode moves from opt-in to every build.
- `bc1bca084` 11-06: tiktoken vocabularies take the native encoder. `ca115dab5` 11-06: byte-fallback (sentencepiece-style) vocabularies take it too.
- `7d7773c78` 11-09: `tekken.json` loader.
- `b63b68876` 11-10: generic path encodes without offsets and decodes through a token-text table (`src/token_text.rs`).
- `0064daceb`, `00e76a008`, `7bd300602` 11-10: load reads the file once and keeps no vocabulary copy.
- 11-11 to 11-14: about 20 "the native path takes …" commits widening coverage (NFKC `cb9d4a682`, Digits `2ee6aee65`, Punctuation `fc7a16541`, lstrip/rstrip added tokens `d1db3d044`, lookaheads `4d9228bb0`).
- `c3ac52b9c` 11-13, reverted by `03ff7f375` 11-14: slab storage for the map tiers. The only revert in the window.

### Phase 4: other model types, published benchmarks, 17 to 23 Nov (about 87 commits)

- `ef1a0230a` 11-17: 64-byte block pre-tokenization (`native/block.rs`) plus its own gate, `.github/bench-gates/tokenizer-blocks.toml`, which says the row reads 2.5 times slower if the compiler stops vectorizing the loop.
- `018c483a1` 11-17: native WordPiece encoder. `1c1885fed` 11-19: native Unigram encoder.
- `9e63bbfd1` 11-18: Unigram scores re-read as the reference reads them (a last-bit float parsing difference changed ids).
- `86f5f0e48` 11-18, `3f1943248` 11-03, `40bd00395` 11-19: load-order and added-token id fixes.
- `3aa3219b5` 11-18: comparative harness `benches/compare/` and the "1.16.0" tables in the README.
- `c1fd01623` 11-19: once eight threads call an encoder, they share merged pieces.
- `36399e9c4` 11-19: incomplete characters dropped at stream end.
- `db44be7fd` 11-22: a byte-fallback BPE file loads without building a `tokenizers` model.
- 11-21/22: about 40 load-time and merge-table micro-optimizations.

### Phase 5: tail risks and the template path, 24 Nov to 8 Dec (about 66 commits)

- `6ed04347f` 11-26: the PR bench gate now measures the default build (it had carried `--features tokenizers-v1`).
- `3e882a940`, `fa329526a`, `5623ebd24`, `1cb1b0c83`, `2e8d6ad85`, `1c17b8cd2` 11-30 to 12-01: streaming-decode fixes (linear time for withheld U+FFFD runs; byte runs across skipped special tokens).
- `a44ac2883` 11-30, `4e0f9eb91` 12-06, `2840f6019` 12-06: linear-time tool references, large stop lists, bounded piece-table probe.
- `d0f81c625` 12-03: Python chat renderer fallback (subprocess running transformers).
- `a06b132d9` 12-02, `351db34ae` 12-01, `87e5322bc` 12-05: prefix cache keys chained by digest; misses encoded on the pool.
- `abcbe9604`, `29f8d34ac`, `bc9ddc6d9` 12-07: prompt JSON floats written as Python `json.dumps` writes them.

## 2. Architecture on `origin/main` (read from code)

**Encode path choice** (`src/encode_path.rs`, `src/huggingface.rs` `DirectEncoders::choose`). Chosen once per load, in order: opt-in v1 pipeline (feature `tokenizers-v1`, `tokenizers` 1.0.0-rc.3, `src/v1.rs`); native byte-level encoder; native WordPiece; native Unigram; else `tokenizers` 0.23 `encode_fast`. Each path declines with a logged reason. Counters `smg_tokenizer_encode_path_loads_total` and `smg_tokenizer_encode_fallbacks_total` expose the outcome.

**Native byte-level encoder** (`src/native/mod.rs` and submodules).

- Added tokens are cut with aho-corasick, following `AddedVocabulary` rules.
- Normalization is NFC, NFKC or none, with a bitmap quick check (`nfc.rs`) and the same tables crate `tokenizers` uses (`unicode-normalization-alignments`).
- `Split` pre-tokenizers run in the crate's own regex-subset engine (`pattern.rs`, 6,598 lines), with Unicode tables generated from Oniguruma (`unicode.rs`, `tests/gen_unicode_tables.rs`). Known shapes run as single scans (`chain.rs`, `scan.rs`, `cased.rs`, `byte_split.rs`, `block.rs`).
- Pieces resolve through a per-thread packed cache and a shared vocabulary seed (`short_pieces.rs`, `wide_pieces.rs`, `learned_pieces.rs`, `long_entries.rs`); misses merge in `merge.rs`.
- Byte-fallback vocabularies (Gemma, Llama 2) go through `sentencepiece.rs`. Tiktoken rank files enter through `NativeEncoder::from_ranks`.
- Long texts fan out on rayon.

**What still reaches other crates.**

- Any tokenizer whose configuration the native paths decline: an unsupported normalizer, pre-tokenizer or regex construct, post-processor, or `single_word` added tokens.
- Single inputs the native encoder gives up (`Fallback::PieceDeclined`).
- Built-in OpenAI encodings (`from_model_name`: `native: None`, so `tiktoken-rs` `CoreBPE` encodes) and rank files the native encoder declines (`src/tiktoken.rs`).
- Parsing of `tokenizer.json`, and the model's vocabulary maps, still come from `tokenizers`. `.model` SentencePiece and GGUF files are unsupported (`README.md`).

**Decode** (`huggingface.rs` `impl Decoder`). Byte-level table (`byte_level.rs`), then byte-fallback piece table (`byte_fallback.rs`), then token-text table for WordPiece/Metaspace (`token_text.rs`), else the `tokenizers` decoder chain.

**Incremental decode.** `Sequence` (`sequence.rs`) and `DecodeStream` (`stream.rs`) use the backend's per-stream decoder where one exists. Byte-level vocabularies append each id's bytes to a pending buffer and emit once the lossy decode no longer ends in U+FFFD. `StopSequenceDecoder` (`stop.rs`) adds a jail buffer for partial stop matches.

**Caching** (`src/cache/`). L0 is an exact-match cache keyed by a foldhash, bounded by bytes. L1 is a prefix cache keyed by chained blake3 digests at special-token boundaries, with a memory budget and sampled eviction. The README says plainly that L1 can be slower than no cache when the reusable prefix is short.

**Chat templates.** minijinja pinned at `=2.24.0` with pycompat (`chat_template.rs`, 5,778 lines) and many Python-compatibility shims. Hand-written Rust renderers for specific families live in `src/encoders/` (DeepSeek V3.2/V4/V4.1, GLM-5.3, Kimi K2.5/K3, Inkling2) and `huggingface/deepseek_v31.rs`, `glm.rs`; they emit control-token segments so literal control spellings in user text stay text (`encoders/marks.rs`). `python_chat.rs` is an opt-in subprocess fallback behind `--trust-remote-code`.

## 3. Methodology

- **Reference fixtures.** `tests/bellwether_fixtures.rs` (`200ed03b1`) compares render-set ids and per-token incremental decode pieces against recordings from each checkpoint's own tokenizer. A companion harness outside the crate, `model_gateway/tests/bellwether_render_parity.rs`, compares rendered prompts. Both fail on an unlisted difference, on a listed case that starts matching, and on a stale entry. `.github/workflows/bellwether-fixtures.yml` (`0d0808f2e`) runs them on every PR touching the crate, at the commit pinned in `.github/versions/bellwether.ref`.
- **Differential tests.** `src/native/tests.rs` (138 tests) compares against `tokenizers` and `tiktoken_rs::CoreBPE`, including seeded pseudo-random texts (`ids_match_tokenizers_on_random_text_for_every_shape`). Opt-in real-vocabulary parity tests: `tests/encode/native_encode_parity.rs` (`635b19235`), `tests/encode/one_shot_decode_parity.rs` (`eadda8763`), `tests/cache/l1_prefix_cache_parity.rs` (`c919328f7`), `tests/v1_encode.rs` (`39bfd2cfe`).
- **Fuzzing.** I found no coverage-guided fuzzing (cargo-fuzz, proptest, arbitrary) in this crate. The randomized tests above use a hand-rolled seeded generator. `symphony-fuzz.yml` covers a different crate.
- **Allocation pins.** `tests/allocation_pins.rs` (`6747edc18`) with a counting allocator.
- **Benchmarks.** Eleven criterion benches under `benches/`; `benches/v1/` and `benches/decode/` (`39bfd2cfe`, `94fd83e79`); `benches/compare/` (`3aa3219b5`), one shared cell module behind an adapter per implementation, with pinned model revisions and lockfiles.
- **CI gates.** `.github/bench-gates/tokenizer.toml` (`a6682e367`) and `tokenizer-blocks.toml` (`ef1a0230a`), run by `benchmark-tokenizer.yml` with base and PR binaries interleaved. Thresholds are 10 to 30 %, and a row fails only if every PR run is slower than every base run.
- **`unsafe` policy.** Workspace `Cargo.toml` sets `unsafe_code = "deny"`, already present at `4ddb7474f`; the crate inherits it (`[lints] workspace = true`). Test count grew from 276 to 1,379 `#[test]` attributes over the window.

## 4. Turning points

1. `200ed03b1` 10-06, reference fixtures. Everything after is judged against recorded checkpoint behaviour.
2. `910162c69` 10-08, table-driven incremental decode.
3. `635b19235` 10-09, native byte-level BPE encoder and own pre-tokenizer engine.
4. `39bfd2cfe` / `94fd83e79` 10-13, the opt-in v1 pipeline and table decode, with the first checked-in measurements (5.83x to 11.75x encode; 16.72x to 18.52x decode).
5. `a6682e367` 10-16, PR-blocking benchmark gates.
6. `a058e94ac` + `473fbde09` 11-03, the native path stops calling the `tokenizers` model for merges, framing and normalization.
7. `cf92485ac` / `c79c1ab7c` 11-03/06, the backtracking matcher is replaced by single-pass scanners for common shapes.
8. `bc1bca084` / `ca115dab5` 11-06, tiktoken and byte-fallback vocabularies join the native encoder.
9. `018c483a1` 11-17 and `1c1885fed` 11-19, native WordPiece and Unigram. README (`3aa3219b5`): BERT base encode time changed by -91.4 % cold (median) between v1.15.0 and 1.16.0.
10. `9e63bbfd1` 11-18, Unigram score parsing, a correctness bug that rested on the last bit of a float.
11. `3aa3219b5` 11-18, the published comparison. README: of 192 encode cells, SMG 1.16.0 is fastest on 127 (42 of 96 cold, 85 of 96 warm); median change vs v1.15.0 is -17.3 % cold and -23.7 % warm.
12. `3e882a940` and neighbours 11-30, worst-case streaming decode made linear.

## 5. Counts

- Commits touching the crate: 451. By month: Aug 2, Sep 15, Oct 140, Nov 253, Dec 41 (to 12-08).
- By type prefix: perf 193, fix 132, test 37, refactor 26, feat 22, docs 15, ci 12, chore 11, build 2, revert 1.
- Distinct authors: 18.
- Lines, summed per commit: +180,376 / -23,181. By area: `src` +117,769 / -19,873; `tests` +36,766 / -2,560; `benches` +23,152 / -489 (much of it CSV results).
- Net diff from `4ddb7474f` to main: 203 files, +142,842 / -4,519. `src/` went from about 13,000 to about 98,000 lines.

## 6. What complicates the public claims

**"Built from the ground up."**

- The crate predates the window and began as a wrapper over `tokenizers` and `tiktoken-rs`. Both are still mandatory dependencies.
- The native encoders were written here, but they are explicitly built to reproduce `tokenizers` output, use its Unicode tables and normalization crate, and parse files through it.
- Chat templates run on minijinja. There is a Python/transformers subprocess fallback (`d0f81c625`).
- Unsupported configurations and built-in OpenAI encodings still encode in the other crates, and some decodes fall back to the `tokenizers` chain.

**"Zero unsafe code."**

- Holds for `crates/tokenizer/src` at every commit I checked: no `unsafe` keyword, no `std::arch`, no `get_unchecked`; the workspace lint denies it. Speed comes from autovectorization, which `tokenizer-blocks.toml` exists to guard.
- No commit in the window "removed" unsafe from the tokenizer, so there is no removal story to tell.
- Exceptions: `unsafe impl GlobalAlloc` counting allocators in `tests/common/counting_alloc.rs`, `benches/encode_cost.rs` and `benches/compare/harness/cells.rs`, under `#[expect(unsafe_code)]`.
- The claim covers this crate's own code only, not its dependencies (Oniguruma via `tokenizers` is C).

**"100 % correct on bellwether across all models."**

- The tokenizer harness's `KNOWN_DIFFERENCES` is empty on main, but it was non-empty in several stretches: 10-09 to 10-10, 10-16 to 10-17, 10-23 to 10-25, and 11-03 to 11-05 (roughly 3 to 48 entries by my count of the file at each commit).
- 22 models are listed in `KNOWN_UNLOADED` on main (gated repositories; CI has no token), so they are not compared at all.
- CI compares a sample: the workflow comment says the pin records 1,470 models, 814 with sets, and the job unpacks the hand-written sets plus one benchmark set in 3,500.
- The gateway render-parity harness has a non-empty `KNOWN_DIFFERENCES` on main, about 50 entries across about 23 models. Most are deliberate divergences, where the port follows the vendor encoder rather than the shipped Jinja template, or the gateway's request schema drops a field. One is a minijinja-versus-Jinja2 spelling difference; one is an unseeded `random` filter that no renderer can reproduce.

**Performance.**

- The README's own tables show SMG behind fastokens beyond the noise band on 36 of 96 cold encode cells (margins down to -43 %), and behind v1 on 3 warm cells.
- One regression vs v1.15.0 is listed: Mistral tekken, 64-stream first delta, +100.8 %.
- The tables were measured at `378df2a52`, before the native Unigram encoder landed, so the T5 row reflects the `tokenizers` crate.
- The README states a 20 % code-placement band between builds, and that other work ran on the machine during part of the run.
- The PR gate times only warm, repeated encodes; no gate covers a first encode.

**Other.**

- One revert: `03ff7f375` undid `c3ac52b9c` a day later.
- `fix` commits are 29 % of the total. Several fix defects introduced by earlier perf work in the window: cache bounds (`6076f5956`), an uninitialised field (`bc77f55b1`), the piece-table probe bound (`2840f6019`).
