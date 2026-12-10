# We benchmarked our tokenizer against five others on 16 models. Here is every number, including the ones we lose.

*Long form, for Medium, dev.to or the project blog. About 1,900 words. Figures are in `../charts/`.*

Tokenization is the one piece of an LLM gateway that touches every request twice: once to turn the prompt into ids, and once per generated token to turn ids back into text. For SMG we stopped wrapping other people's tokenizers and wrote our own encoder, decoder, streaming decoder and chat-template path in Rust. The crate is [`llm-tokenizer`](https://github.com/smg-project/smg/tree/main/crates/tokenizer).

This post is the benchmark: six implementations, sixteen model vocabularies, six text sizes from 256 tokens to a million, cold and warm, plus decode, streaming, concurrency, memory and chat templates. The harness is in the repository and every step is reproducible, so we will show how we ran it before we show what it says.

The short version:

- Across 192 encode measurements, SMG is the fastest of the six on 105. fastokens is fastest on 60, gigatoken on 22.
- SMG is not the fastest everywhere. On short, never-seen-before prompts for plain byte-level BPE models (Llama 3, Qwen, DeepSeek and friends), fastokens is about 1.5x faster than we are.
- Decoding is where the gap is widest: 6.5x faster than fastokens and 29x faster than Hugging Face `tokenizers` on a full decode, 4.7x and 8.9x on streaming.
- Applying a chat template and encoding the result takes 15 µs for a one-turn chat. The usual Python path takes 232 µs.
- The crate's own source has no `unsafe`. The workspace lint denies it.

## What we compared

| Implementation | Version | What it is |
|---|---|---|
| **SMG** | `llm-tokenizer` 2.0.0 | Our crate. All sixteen models ran on its own encoder. |
| **fastokens** | 0.3.5 (with `riptoken` 0.3.0 and `tekken` 0.2.0) | The Rust tokenizer stack used by vLLM's Rust frontend |
| **gigatoken** | 0.11.0 | A SIMD tokenizer built for bulk, multi-core encoding of datasets |
| **Hugging Face `tokenizers`** | 0.23.2 | The default almost everyone runs today |
| **Hugging Face `tokenizers` 1.0** | 1.0.0-rc.3 | The upcoming rewrite of the encode pipeline |
| **tiktoken-rs** | 0.12.1 | On the two models that have tiktoken ranks (gpt-oss, Kimi K3) |

Sixteen public checkpoints cover the vocabulary types in use: nine plain byte-level BPE models (DeepSeek V4.1 and V3.2, Llama 3.2 and 4, gpt-oss, Qwen 3.6, GLM-5.3, MiniMax M3, MiMo V2.6), Mistral's `tekken.json`, three byte-fallback BPE models (Gemma 3, Gemma 4, Llama 2), a tiktoken file (Kimi K3), WordPiece (BERT) and Unigram (T5).

## How we ran it

A benchmark you cannot rerun is an advertisement, so here is the method.

**One measurement module, one thin adapter per implementation.** Every implementation is compiled behind the same Rust trait and runs the same cell code on the same texts. Each adapter is its own Cargo workspace with its own lock file, so every library is built with its own dependency graph. All are release builds with fat LTO, except fastokens, which keeps its own workspace profile.

**Pinned inputs.** Tokenizer files are fetched at pinned Hugging Face revisions and checked against SHA-256 hashes. The corpus is assembled by a seeded script from public text: XL-Sum news articles in Arabic, Chinese, English, Hindi, Japanese, Korean, Russian and Thai, plus open-source code and configuration (Rust, Python, Go, shell, C, Jinja, TOML, YAML, protobuf, JSON) and generated tool-call payloads. About 37 % of the bytes are outside ASCII, because production traffic is not English prose.

**Correctness before speed.** Before any timing, every implementation encodes 3,489 parity strings per model (emoji sequences, combining marks, control characters, random bytes, code) and we count how often its ids equal ours. Timing two tokenizers that produce different tokens compares different work.

**One fresh process per measurement, pinned to one core.** Three warm-ups, thirty timed encodes, the median of nanoseconds per token. Implementations are interleaved in a rotating order so drift hits them equally. Three rounds, and we report the median of the rounds.

**Cold and warm are separate.** *Cold* means every encode gets a different text. *Warm* means the same text again and again. Tokenizers with internal caches look very different in the two, and a gateway sees both.

```sh
python crates/tokenizer/benches/compare/corpus.py --news <xlsum> --repo . --c-source <c tree> --models <models> --out <corpus>
python crates/tokenizer/benches/compare/run.py prepare --corpus <corpus> --any-corpus \
    --columns smg,v1,fastokens,tokenizers,tiktoken-rs,gigatoken
python crates/tokenizer/benches/compare/run.py ids --corpus <corpus>
python crates/tokenizer/benches/compare/run.py run --corpus <corpus> --cores 1,2,3
python crates/tokenizer/benches/compare/ext.py threads --corpus <corpus> --threads 1,2,4
python crates/tokenizer/benches/compare/ext.py chat --corpus <corpus>
python crates/tokenizer/benches/compare/report.py --output <output> --to <results>
```

**The machine, and a caveat.** These numbers come from a 4-vCPU cloud VM (Intel Xeon 2.1 GHz, KVM, Linux 6.18, Rust 1.100) on 2026-12-10. A shared VM is noisy: individual cells move by tens of percent between rounds. So we lean on counts and geometric means over many cells, and we do not claim a win on any single cell by less than about 50 %. [NOTE BEFORE PUBLISHING: rerun on an idle bare-metal machine and replace the numbers; the commands are the ones above.]

## Encode

![Encode time relative to SMG, byte-level BPE models](../charts/encode-ratio-bpe.png)

There are 192 encode cells: 16 models, 6 sizes, cold and warm. SMG posts the lowest time of all six implementations on 105 of them. fastokens wins 60, gigatoken 22, and the Hugging Face 1.0 release candidate 5.

Averaged over every cell (geometric mean of the other implementation's time divided by ours):

| vs SMG | cold | warm |
|---|---|---|
| fastokens | 1.9x slower | 2.9x slower |
| gigatoken | 1.3x slower | 1.25x slower |
| HF `tokenizers` 1.0-rc | 2.6x slower | 4.1x slower |
| HF `tokenizers` 0.23 | 23x slower | 68x slower |
| tiktoken-rs | 5.2x slower | 18x slower |

Those averages flatter us, and the split matters more than the mean.

**Where we lose.** On the nine plain byte-level BPE models, which are most of what people serve, fastokens is faster than SMG on cold text: about 1.5x faster at 256 and 2,000 tokens, narrowing to parity at 500k and a slight SMG lead at 1M. Warm, the two are level. gigatoken is level with us in both. If your workload is short, unique prompts on Llama- or Qwen-style vocabularies and encode time is all you care about, fastokens is the faster encoder today. We are working on that path.

**Where we win.** On the other seven vocabularies SMG is ahead of everything: 5.4x faster than fastokens cold and 10.6x warm, 1.65x faster than gigatoken. That covers Gemma 3 and 4, Llama 2, Mistral's tekken, Kimi K3, BERT and T5. gigatoken does not load WordPiece or Unigram models at all.

![Encode time relative to SMG, other vocabulary types](../charts/encode-ratio-other.png)

In absolute terms, on one core of this VM, SMG encodes cold 2,000-token prompts for the BPE models at 6 to 12 million tokens per second, and a prompt it has seen before at 60 to 115 million.

## Decode and streaming

![Decode and streaming](../charts/decode.png)

Every generated token passes through the decoder, and a gateway runs thousands of streams at once. This is where a serving tokenizer earns its keep, and it is the part most tokenizer benchmarks skip.

| Geometric mean over the models | SMG | fastokens | HF `tokenizers` 0.23 |
|---|---|---|---|
| Full decode of 2,048 ids, per token | 7.2 ns | 47 ns | 213 ns |
| Streaming decode, per token | 121 ns | 572 ns | 1,080 ns |
| 64 interleaved streams, per step | 65 ns | 481 ns | 970 ns |

SMG is ahead of fastokens on all 16 models in each row, by 1.5x at the least (full decode on Kimi K3) and by two orders of magnitude at the most (BERT). The time to the first streamed text of a fresh stream is 4x shorter than fastokens and 8x shorter than `tokenizers`. gigatoken has no streaming decoder; it was built for a different job.

## Chat templates

Most tokenizer libraries stop at `encode` and `decode`. A serving stack also has to turn a list of messages and tool definitions into a prompt, which usually means Jinja in Python through Transformers' `apply_chat_template`. SMG does it in the same crate, in Rust.

![Chat template: render and encode](../charts/chat.png)

| Conversation | SMG | Transformers 5.27 (Python) | |
|---|---|---|---|
| One turn (~50 tokens) | 15 µs | 232 µs | 15x |
| 10 turns (~1,800 tokens) | 85 µs | 4.1 ms | 48x |
| 8 tools, 12 agent steps (~3,000 tokens) | 442 µs | 9.0 ms | 20x |
| One long document (~18,700 tokens) | 319 µs | 54 ms | 169x |
| 100 turns, multilingual (~41,500 tokens) | 2.0 ms | 89 ms | 45x |

This is messages in, prompt token ids out, geometric mean over the 11 models both sides render. It is not a Rust-to-Rust comparison: the other Rust tokenizers have no chat-template call, so the reference is what a Python server pays per request. The render alone is 3x to 7.6x faster; the rest of the gap is the encode.

Of 65 renders, 57 are byte-identical to Transformers with identical ids. The eight that differ are whitespace: Gemma 4 on all six conversations and Llama 4 on two. We are tracking those down.

## Load time, memory and concurrency

![Load time and memory](../charts/load-memory.png)

- **Load.** SMG loads a tokenizer 4.3x faster than fastokens, 2.2x faster than gigatoken and 1.6x faster than `tokenizers` (geometric mean). Llama 4: 0.74 s against 3.6 s, 1.3 s and 1.1 s.
- **Memory.** After encoding a 1M-token text the high-water mark is 3.5x lower than fastokens and 5.6x lower than `tokenizers`.
- **Allocations.** One 2,000-token encode makes 1 to 6 allocator calls in SMG. `tokenizers` 0.23 makes about 23,000.
- **Many copies.** With 64 threads each holding its own tokenizer, the VM's 15 GB ran out for fastokens on 9 models and for `tokenizers` on 4. SMG finished all sixteen.
- **Threads.** On one shared tokenizer, SMG goes from 7 to 9 million tokens per second on one thread to 24 to 39 million on four. fastokens stays ahead in absolute throughput on the plain BPE models (27 to 44 million on four threads); SMG is ahead on Gemma 4 and Kimi K3 by about 2x. With only four cores, this is the thinnest part of the study.

## Correctness, and "zero unsafe"

On the parity strings, fastokens produces our ids on 99.3 % and `tokenizers` on 99.3 %. Nearly all of the difference is one model: Llama 2 with leading or repeated spaces, where SMG follows `tokenizer_config.json` the way Transformers does and the bare `tokenizer.json` readers do not. We checked those against Transformers and SMG matches it. For a gateway, the serving engine's tokenizer is the reference, not the file on its own.

On safety: `llm-tokenizer` has no `unsafe` block, function or impl in its own source, and the workspace sets `unsafe_code = "deny"` so one cannot slip in. Counting lines with the keyword in each crate's own source gives 147 for fastokens, 413 for gigatoken, 7 for `tokenizers` 0.23 and 1 for tiktoken-rs. That is not a criticism: SIMD and unchecked indexing are how those crates get their speed, and their authors chose that trade. We chose the other side of it, for code that parses untrusted input on every request, and the numbers above are what that costs and does not cost. Our dependencies (`memchr`, `aho-corasick` and others) do contain `unsafe`; the claim is about the code we write and review.

## What this is for

gigatoken is built to tokenize a dataset at gigabytes per second across 144 cores, and it does. fastokens has the fastest cold BPE encode we measured. `llm-tokenizer` is built for the request path of a gateway: encode, apply a chat template, stream-decode thousands of responses, stay small in memory, and do it without `unsafe` in our own code. Measured across all of that, it is the fastest overall, and we have shown where it is not.

Everything here is in the repository: the harness, the adapters, the corpus script, the raw per-process results and the scripts that drew the charts. If you get different numbers, we want to see them.

*Harness and results: `crates/tokenizer/benches/compare` in [smg-project/smg](https://github.com/smg-project/smg).*
