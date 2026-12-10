# Short forms

## X / Bluesky thread (each post under 280 characters)

1/ Fifteen weeks ago SMG's tokenizer was a wrapper around HF tokenizers. Today it is its own engine in Rust: encode, decode, streaming, chat templates, zero unsafe. We checked it on 875 models and benchmarked it against five others. Every number, including where we lose. 🧵

2/ Correctness first. 875 models compared against recordings of each model's own tokenizer: 20,508 encodes (2.17M ids) and 7,598 token-by-token streaming decodes. Zero differences.

3/ We also ran 3,489 adversarial strings per model through all six tokenizers. Where another one disagreed with ours, we asked Transformers: 797 disagreements, SMG matched the reference on every one.

4/ Decode is the biggest gap: 6.7x faster than fastokens and 30x faster than HF tokenizers on a full decode. Streaming decode: 4.8x and 9.2x. Every generated token goes through this path.

5/ Encode, 192 measurements on one core: SMG has the lowest time of the six on 116. fastokens on 60, gigatoken on 11.

6/ Where we lose: short, never-seen prompts on plain byte-level BPE models (Llama 3, Qwen, DeepSeek). fastokens is about 1.5x faster there. At 2k tokens warm we are level; on long warm prompts we lead.

7/ Chat templates in the same crate: messages to token ids in 14 µs for one turn, 1.9 ms for a 100-turn, 41k-token conversation. Transformers in Python: 231 µs and 88 ms. Output identical on all 65 renders we could compare.

8/ Loads 4.3x faster than fastokens, 3.5x less peak memory on a 1M-token prompt, 1 to 6 allocations per 2k-token encode on 15 of 16 models. Zero `unsafe` in the crate's own source, enforced by a lint.

9/ How: reference fixtures before the first encoder, benchmark gates that block a merge, 451 commits. Measured with one shared module, an adapter per library, pinned models, a seeded multilingual corpus. Rerun it: github.com/smg-project/smg

## Hacker News / Reddit (r/rust, r/LocalLLaMA)

**Title:** A Rust tokenizer with no unsafe, checked on 875 models and benchmarked against fastokens, gigatoken, HF tokenizers and tiktoken-rs

**Body:**

Over fifteen weeks we replaced the tokenizer wrappers in our LLM gateway with our own encoders (byte-level BPE, byte-fallback BPE, tiktoken, WordPiece, Unigram), decoders, streaming decoders and a chat-template path. The crate still uses `tokenizers` to parse `tokenizer.json` and as a fallback for configurations ours declines.

Correctness: a fixture harness replays recordings of each model's reference tokenizer. 875 models, 20,508 encode cases and 7,598 streaming-decode cases, zero differences (22 gated models are skipped without a Hugging Face token). Against the other implementations on 3,489 adversarial strings per model, every disagreement that Transformers could arbitrate (797) went SMG's way.

Speed: one shared measurement module behind a thin adapter per library, 16 pinned model vocabularies, a seeded multilingual corpus, texts from 256 tokens to 1M, cold and warm, one fresh pinned process per measurement, seven rounds. Results on a 4-vCPU cloud VM, where a cell moves about 1.5x between its best and worst round, so treat single cells with care:

- Encode: lowest time of six on 116 of 192 cells; fastokens on 60, gigatoken on 11. Fastest in every round on 73 cells, in no round on 34.
- We lose to fastokens by about 1.5x on short cold prompts for plain byte-level BPE vocabularies.
- Decode: 6.7x faster than fastokens, 30x faster than HF tokenizers 0.23; streaming 4.8x and 9.2x.
- Chat template render plus encode: 14 µs for one turn against 231 µs for Transformers in Python.
- Load 4.3x faster than fastokens; 1 to 6 allocator calls per 2k-token encode on 15 of 16 models, against 5,600 to 34,600 for tokenizers 0.23.
- No `unsafe` in the crate's own source (`unsafe_code = "deny"`), so no hand-written SIMD; a CI gate checks that the hot scanner still autovectorizes. Dependencies such as memchr do use `unsafe`.

gigatoken is built for multi-core bulk encoding of datasets, which this harness does not measure; we ran it single-threaded, one document per call.

Harness, adapters, corpus script, raw per-process results and the commands: crates/tokenizer/benches/compare in github.com/smg-project/smg

## One-line summary (release notes, newsletter)

`llm-tokenizer` 2.0: a Rust tokenizer with no `unsafe` of its own that matches the reference tokenizer on all 875 models checked, decodes 6.7x faster than fastokens, has the lowest encode time of six implementations on 116 of 192 measurements across 16 model vocabularies, and renders and encodes chat templates in microseconds.
