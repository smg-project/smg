# Short forms

## X / Bluesky thread (each post under 280 characters)

1/ We wrote SMG's tokenizer from scratch in Rust and benchmarked it against fastokens, gigatoken, HF tokenizers (0.23 and 1.0-rc) and tiktoken-rs. 16 model vocabularies, 256 to 1M tokens, cold and warm. Every number, including where we lose. 🧵

2/ Encode, 192 measurements on one core: SMG is fastest of the six on 105. fastokens on 60, gigatoken on 22.

3/ Where we lose: short, never-seen prompts on plain byte-level BPE models (Llama 3, Qwen, DeepSeek). fastokens is about 1.5x faster there. Warm, we are level.

4/ Where we win big: decode. Full decode is 6.5x faster than fastokens and 29x faster than HF tokenizers. Streaming decode: 4.7x and 8.9x. Every generated token goes through this path.

5/ Chat templates in the same crate: messages to token ids in 15 µs for one turn, 2 ms for a 100-turn, 41k-token conversation. Transformers in Python: 232 µs and 89 ms.

6/ Loads 4.3x faster than fastokens, 3.5x less peak memory on a 1M-token prompt, 1 to 6 allocations per 2k-token encode.

7/ Zero `unsafe` in the crate's own source, enforced by a workspace lint. Token ids checked against every other implementation on 3,489 strings per model before any timing.

8/ How we ran it: one shared measurement module, one adapter per library, pinned model revisions, a seeded multilingual corpus, one fresh pinned process per measurement. All in the repo. Rerun it: github.com/smg-project/smg

## Hacker News / Reddit (r/rust, r/LocalLLaMA)

**Title:** A from-scratch Rust tokenizer with no unsafe, benchmarked against fastokens, gigatoken, HF tokenizers and tiktoken-rs

**Body:**

We replaced the tokenizer wrappers in our LLM gateway with our own encoder, decoder, streaming decoder and chat-template path, then built a harness to compare it with five other implementations: one shared measurement module behind a thin adapter per library, 16 pinned model vocabularies (byte-level BPE, byte-fallback BPE, tekken, tiktoken, WordPiece, Unigram), a seeded multilingual corpus, texts from 256 tokens to 1M, cold and warm, one fresh pinned process per measurement.

Results on a 4-vCPU cloud VM (so treat single cells with care; counts and geometric means are steadier):

- Encode: fastest of six on 105 of 192 cells; fastokens on 60, gigatoken on 22.
- We lose to fastokens by about 1.5x on short cold prompts for plain byte-level BPE vocabularies. Level when warm.
- Decode: 6.5x faster than fastokens, 29x faster than HF tokenizers 0.23; streaming 4.7x and 8.9x.
- Chat template render plus encode: 15 µs for one turn against 232 µs for Transformers in Python.
- Load 4.3x faster than fastokens; 1 to 6 allocator calls per 2k-token encode against about 23,000 for tokenizers 0.23.
- No `unsafe` in the crate's own source (`unsafe_code = "deny"`). Dependencies such as memchr do use it.

gigatoken is built for multi-core bulk encoding of datasets, which this harness does not measure; we ran it single-threaded, one document per call.

Harness, adapters, corpus script, raw per-process results and the commands: crates/tokenizer/benches/compare in github.com/smg-project/smg

## One-line summary (release notes, newsletter)

`llm-tokenizer` 2.0: a from-scratch Rust tokenizer with no `unsafe` of its own, fastest of six implementations on 105 of 192 encode measurements across 16 model vocabularies, 6.5x faster decode than fastokens, and chat templates rendered and encoded in microseconds.
