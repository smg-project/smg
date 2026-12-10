# Pushing tokenization to the frontier: fifteen weeks, 451 commits, and every number including the ones we lose

*Long form, for Medium, dev.to or the project blog. About 2,900 words. Figures are in `../charts/` as SVG; the repository ignores PNG files, so export PNGs from them for platforms that need one.*

> **Title options**
>
> 1. *Pushing tokenization to the frontier: fifteen weeks, 451 commits, and every number including the ones we lose* (this draft)
> 2. *Pushing tokenization to the frontier* (short form of the same; works if the subtitle carries the rest)
> 3. *From wrapper to engine: how we rebuilt SMG's tokenizer in fifteen weeks, and what it measures*
> 4. *A production tokenizer with no `unsafe`: 875 models checked, six implementations benchmarked*
> 5. *We benchmarked our tokenizer against five others on 16 models. Here is every number.*
>
> "Frontier" is a claim the post has to earn. It holds for decode, streaming, chat templates, load time, memory and seven of the sixteen vocabularies on encode; on short cold prompts for plain byte-level BPE, fastokens is ahead and the post says so. If you would rather not defend the word, option 3 or 4 makes the same case without it.

Tokenization is the one piece of an LLM gateway that touches every request twice: once to turn the prompt into ids, and once per generated token to turn ids back into text. Fifteen weeks ago SMG's tokenizer crate, [`llm-tokenizer`](https://github.com/smg-project/smg/tree/main/crates/tokenizer), was a 13,000-line wrapper around Hugging Face `tokenizers` and `tiktoken-rs`. Today it has its own encoders for byte-level BPE, byte-fallback BPE, tiktoken, WordPiece and Unigram vocabularies, its own decoders and streaming decoders, and a chat-template path, in about 98,000 lines of Rust with no `unsafe`.

This post covers three things: how we got there, how we know it is correct, and how fast it is against five other implementations. The benchmark harness is in the repository, so we show how we ran it before we show what it says.

The short version:

- **Correct.** Our reference-fixture harness compares 875 models against recordings of each model's own tokenizer: 20,508 encodes (2.17 million token ids) and 7,598 token-by-token streaming decodes, with zero differences.
- **Fast where a gateway spends its time.** Decode is 6.7x faster than fastokens and 30x faster than Hugging Face `tokenizers`; streaming decode 4.8x and 9.2x. A chat template is rendered and encoded in 14 µs.
- **Encode: ahead on most, not on all.** Of 192 encode measurements SMG has the lowest time on 116. On short, never-seen prompts for plain byte-level BPE models, fastokens is about 1.5x faster than we are.
- **No `unsafe`** in the crate's own source. The workspace lint denies it.

## How we got here

The history below is from `git log` on the crate: 451 commits between 25 August and 8 December, 193 of them tagged `perf` and 132 `fix`.

**Fixtures first (6 October).** Before writing an encoder we wrote the test that would judge it. [Bellwether](https://github.com/smg-project/bellwether) records what each model's reference tokenizer does: the token ids for rendered prompts, and the text that comes out after each token of a streamed decode. A test in the crate replays those recordings and fails on any difference that is not on an explicit list, and also fails if a listed difference starts matching, so the list cannot go stale. CI has run it on changes to the crate since 7 October.

**Table-driven decode (8 to 13 October).** The wrapper decoded a stream by decoding a window of ids twice per token. We replaced that with a byte table per token id: append the bytes, emit when they form complete characters. The first checked-in measurement showed full decode 16.7x to 18.5x faster than the wrapper across four models.

**A native byte-level BPE encoder (9 October to 3 November).** The first version had its own pre-tokenizer but still called the `tokenizers` BPE model for merges and fell back to it for special tokens and non-NFC text. On 3 November it started doing its own merges, special-token framing and normalization. In the same week the backtracking regex matcher gave way to single-pass scanners for the pre-tokenizer patterns that models use.

**Benchmark gates that block a merge (16 October).** Every pull request runs the base and the candidate binaries interleaved, and a regression beyond a threshold fails the build. A separate gate guards the 64-byte block scanner, which is fast only while the compiler vectorizes it: with no `unsafe` and no hand-written SIMD, we depend on autovectorization, so we test for it.

**The other vocabulary types (6 to 19 November).** Tiktoken rank files and byte-fallback (SentencePiece-style) vocabularies joined the native encoder on 6 November, Mistral's `tekken.json` on the 9th, WordPiece on the 17th, Unigram on the 19th. One Unigram bug was a single bit: scores parsed to a float that differed in the last place from the reference's, which changed ids on rare inputs.

**Tail risks (late November to December).** Worst-case streaming decode (long runs of incomplete characters) made linear in time; large stop-sequence lists; a bounded probe in the piece table; allocation counts pinned by a test with a counting allocator.

Two things about this history are worth saying plainly. First, it was not a straight line: 29 % of the commits are fixes, several of them for bugs that earlier speed work introduced, and the list of known fixture differences was non-empty in four stretches before reaching empty. The fixtures are what made it safe to move that fast. Second, "from the ground up" needs a boundary. The encoders, decoders and streaming decoders are ours. The crate still uses `tokenizers` to parse `tokenizer.json` and as the encoder for configurations ours declines, `tiktoken-rs` for OpenAI's built-in encodings, and `minijinja` for templates. In this benchmark all sixteen models ran on our own encoder.

## How we know it is correct

Speed on the wrong ids is worth nothing, so correctness was checked three ways.

**Against each model's own tokenizer.** We ran the fixture harness at the bellwether revision CI pins. It compared 875 models: 20,508 encode cases covering 2,169,309 token ids, and 7,598 streaming-decode cases covering 274,832 ids. Zero differences, with an empty known-differences list. Two limits: 22 gated models (Gemma, Llama 3 and 4, Cohere) are skipped when no Hugging Face token is present, and this run used the hand-written fixture sets, not the larger sampled sets. [If you have a full run with a token and the sampled sets, put its totals here.]

**Against the other implementations.** Before any timing, all six implementations encoded 3,489 adversarial strings per model: emoji sequences, combining marks, control characters, random bytes, code, special-token spellings inside ordinary text. fastokens and `tokenizers` each produce our ids on 99.3 % of them. We then gave every disagreeing string to Transformers in Python. On all 797 disagreements that have a Python reference, SMG's ids are the reference's. Most are one model: Llama 2 with leading or repeated spaces, where the reference follows `tokenizer_config.json` and readers of the bare `tokenizer.json` do not. Five strings on Kimi K3 have no reference we could run.

**Chat templates against Transformers.** All 65 renders that have a Transformers reference are byte-identical to it, with identical ids.

## How we ran the benchmark

A benchmark you cannot rerun is an advertisement, so here is the method.

| Implementation | Version | What it is |
|---|---|---|
| **SMG** | `llm-tokenizer` 2.0.0 | Our crate |
| **fastokens** | 0.3.5 (with `riptoken` 0.3.0 and `tekken` 0.2.0) | The Rust tokenizer stack used by vLLM's Rust frontend |
| **gigatoken** | 0.11.0 | A SIMD tokenizer built for bulk, multi-core encoding of datasets |
| **Hugging Face `tokenizers`** | 0.23.2 | The default almost everyone runs today |
| **Hugging Face `tokenizers` 1.0** | 1.0.0-rc.3 | The upcoming rewrite of the encode pipeline |
| **tiktoken-rs** | 0.12.1 | On the two models that have tiktoken ranks (gpt-oss, Kimi K3) |

Sixteen public checkpoints cover the vocabulary types in use: nine plain byte-level BPE models (DeepSeek V4.1 and V3.2, Llama 3.2 and 4, gpt-oss, Qwen 3.6, GLM-5.3, MiniMax M3, MiMo V2.6), Mistral's `tekken.json`, three byte-fallback BPE models (Gemma 3, Gemma 4, Llama 2), a tiktoken file (Kimi K3), WordPiece (BERT) and Unigram (T5).

**One measurement module, one thin adapter per implementation.** Every implementation is compiled behind the same Rust trait and runs the same cell code on the same texts. Each adapter is its own Cargo workspace with its own lock file. All are release builds with fat LTO, except fastokens, which keeps its own workspace profile.

**Pinned inputs.** Tokenizer files are fetched at pinned Hugging Face revisions and checked against SHA-256 hashes. The corpus is assembled by a seeded script from public text: XL-Sum news articles in Arabic, Chinese, English, Hindi, Japanese, Korean, Russian and Thai, plus open-source code and configuration and generated tool-call payloads. About 37 % of the bytes are outside ASCII, because production traffic is not English prose.

**One fresh process per measurement, pinned to one core.** Three warm-ups, thirty timed encodes, the median of nanoseconds per token. Implementations are interleaved in a rotating order so drift hits them equally. Seven rounds for encode and five for decode, and we report the median of the rounds.

**Cold and warm are separate.** *Cold* means every encode gets a different text. *Warm* means the same text again and again. Tokenizers with internal caches look very different in the two, and a gateway sees both.

```sh
python crates/tokenizer/benches/compare/corpus.py --news <xlsum> --repo . --c-source <c tree> --models <models> --out <corpus>
python crates/tokenizer/benches/compare/run.py prepare --corpus <corpus> --any-corpus \
    --columns smg,v1,fastokens,tokenizers,tiktoken-rs,gigatoken
python crates/tokenizer/benches/compare/run.py ids --corpus <corpus>           # token ids before timing
python crates/tokenizer/benches/compare/iddiff.py --corpus <corpus> --models <models> --output <output> --to <results>  # disagreements, judged by Transformers
python crates/tokenizer/benches/compare/run.py run --corpus <corpus> --cores 1,2,3 --rounds 7
python crates/tokenizer/benches/compare/ext.py threads --corpus <corpus> --threads 1,2,4
python crates/tokenizer/benches/compare/ext.py chat --corpus <corpus>
python crates/tokenizer/benches/compare/report.py --output <output> --to <results>
```

**The machine, and how much to trust a cell.** These numbers come from a 4-vCPU cloud VM (Intel Xeon 2.1 GHz, KVM, Linux 6.18, Rust 1.100) on 2026-12-10. A shared VM is noisy: the same implementation on the same cell typically reads 1.5x slower in its worst round than in its best. So we report three things: medians over seven rounds, geometric means over many cells, and a strict count of cells where one implementation is the fastest in *every* round. [NOTE BEFORE PUBLISHING: rerun on an idle bare-metal machine and replace the numbers; the commands are the ones above.]

## Encode

![Encode time relative to SMG, byte-level BPE models](../charts/encode-ratio-bpe.svg)

There are 192 encode cells: 16 models, 6 sizes, cold and warm. By median, SMG has the lowest time of the six on 116 of them, fastokens on 60, gigatoken on 11, and the Hugging Face 1.0 release candidate on 5.

The strict count is the one to rely on with this much noise. SMG is the fastest in every round on 73 cells. It is the fastest in no round on 34. The remaining 85 change hands from round to round, which mostly means two implementations are within noise of each other.

Averaged over every cell (geometric mean of the other implementation's time divided by ours):

| vs SMG | cold | warm |
|---|---|---|
| fastokens | 1.9x slower | 3.0x slower |
| gigatoken | 1.4x slower | 1.3x slower |
| HF `tokenizers` 1.0-rc | 2.7x slower | 4.4x slower |
| HF `tokenizers` 0.23 | 23x slower | 71x slower |
| tiktoken-rs | 5.5x slower | 17x slower |

Those averages flatter us, and the split matters more than the mean.

**Where we lose.** On the nine plain byte-level BPE models, which are most of what people serve, fastokens is faster than SMG on cold text: about 1.5x faster at 256 and 2,000 tokens, narrowing to parity at 1M. Warm, fastokens leads at 256 tokens, the two are level at 2,000, and SMG leads by about 1.3x from 128k up. gigatoken is ahead of us only on cold 256-token prompts and about 1.2x behind overall. If your workload is short, unique prompts on Llama- or Qwen-style vocabularies and encode time is all you care about, fastokens is the faster encoder today. We are working on that path.

**Where we win.** On the other seven vocabularies SMG is ahead of everything. Against fastokens it is 4.5x faster cold and 10.7x warm on Gemma 3 and 4, Llama 2, Mistral's tekken and Kimi K3. fastokens does not encode WordPiece or Unigram itself (it hands BERT and T5 to `tokenizers`), and gigatoken does not load them at all, so we leave those two models out of those ratios. Against gigatoken SMG is 1.6x faster on the five it loads.

![Encode time relative to SMG, other vocabulary types](../charts/encode-ratio-other.svg)

In absolute terms, on one core of this VM, SMG encodes cold 2,000-token prompts for the BPE models at 8 to 12 million tokens per second, and a prompt it has seen before at 100 to 120 million.

## Decode and streaming

![Decode and streaming](../charts/decode.svg)

Every generated token passes through the decoder, and a gateway runs thousands of streams at once. This is where a serving tokenizer earns its keep, and it is the part most tokenizer benchmarks skip.

| Geometric mean over the models | SMG | fastokens | HF `tokenizers` 0.23 |
|---|---|---|---|
| Full decode of 2,048 ids, per token | 6.1 ns | 41 ns | 185 ns |
| Streaming decode, per token | 107 ns | 518 ns | 993 ns |
| 64 interleaved streams, per step | 59 ns | 450 ns | 869 ns |
| First text of a new stream | 93 ns | 410 ns | 827 ns |

SMG is ahead of fastokens on all 16 models in every row, by 1.5x at the least (full decode on Kimi K3) and by 91x at the most (BERT). These gaps are several times the noise, so this is the firmest result in the study. gigatoken has no streaming decoder; it was built for a different job.

## Chat templates

Most tokenizer libraries stop at `encode` and `decode`. A serving stack also has to turn a list of messages and tool definitions into a prompt, which usually means Jinja in Python through Transformers' `apply_chat_template`. SMG does it in the same crate, in Rust.

![Chat template: render and encode](../charts/chat.svg)

| Conversation | SMG | Transformers 5.27 (Python) | |
|---|---|---|---|
| One turn (~50 tokens) | 14 µs | 231 µs | 17x |
| 10 turns (~1,800 tokens) | 78 µs | 3.8 ms | 49x |
| 8 tools, 12 agent steps (~2,900 tokens) | 410 µs | 8.9 ms | 22x |
| One long document (~18,700 tokens) | 324 µs | 55 ms | 169x |
| 100 turns, multilingual (~41,400 tokens) | 1.9 ms | 88 ms | 47x |

This is messages in, prompt token ids out, geometric mean over the models both sides render. It is not a Rust-to-Rust comparison: the other Rust tokenizers have no chat-template call, so the reference is what a Python server pays per request. The render alone is 2.7x to 7.8x faster; the rest of the gap is the encode.

## Load time, memory and concurrency

![Load time and memory](../charts/load-memory.svg)

- **Load.** SMG loads a tokenizer 4.3x faster than fastokens, 2.2x faster than gigatoken and 1.6x faster than `tokenizers` (geometric mean). Llama 4: 0.74 s against 3.6 s, 1.3 s and 1.1 s. tiktoken-rs loads its two models in about half our time.
- **Memory.** After encoding a 1M-token text the high-water mark is 3.5x lower than fastokens and 5.6x lower than `tokenizers`.
- **Allocations.** One 2,000-token encode makes 1 to 6 allocator calls in SMG on fifteen of the sixteen models (235 on T5). `tokenizers` 0.23 makes between 5,600 and 34,600.
- **Many copies.** With 64 threads each holding its own tokenizer, the VM's 15 GB ran out for fastokens on 9 models and for `tokenizers` on 4. SMG finished all sixteen.
- **Threads.** On one shared tokenizer, SMG goes from 7 to 9 million tokens per second on one thread to 24 to 39 million on four. fastokens stays ahead in absolute throughput on the plain BPE models (27 to 44 million on four threads); SMG is ahead on Gemma 4 and Kimi K3 by about 2x. With only four cores, this is the thinnest part of the study.

## On "zero unsafe"

`llm-tokenizer` has no `unsafe` block, function or impl in its own source, and the workspace sets `unsafe_code = "deny"` so one cannot slip in. It has been that way since before this work started, so there was never an unsafe version to clean up. Counting lines with the keyword in each crate's own source gives 147 for fastokens, 413 for gigatoken, 7 for `tokenizers` 0.23 and 1 for tiktoken-rs.

That is not a criticism: SIMD intrinsics and unchecked indexing are how those crates get their speed, and their authors chose that trade. We chose the other side of it, for code that parses untrusted input on every request, and the numbers above are what that costs and does not cost. Our dependencies (`memchr`, `aho-corasick` and others) do contain `unsafe`, and our test code has a counting allocator that needs it; the claim is about the library code we write and review.

## What this is for

gigatoken is built to tokenize a dataset at gigabytes per second across many cores, and it does. fastokens has the fastest cold BPE encode we measured. `llm-tokenizer` is built for the request path of a gateway: encode, apply a chat template, stream-decode thousands of responses, stay small in memory, match the model's reference tokenizer exactly, and do it without `unsafe` in our own code. Measured across all of that, it is at the frontier on most of it, and we have shown where it is not.

Everything here is in the repository: the harness, the adapters, the corpus script, the raw per-process results, the id-disagreement audit and the scripts that drew the charts. If you get different numbers, we want to see them.

*Harness and results: `crates/tokenizer/benches/compare` in [smg-project/smg](https://github.com/smg-project/smg).*
