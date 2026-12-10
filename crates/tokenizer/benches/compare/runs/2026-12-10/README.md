# Run of 2026-12-10: six implementations, sixteen vocabularies

A run of the comparative harness ([../../README.md](../../README.md)) with one more column (gigatoken)
and two more cell groups (concurrency, chat templates), on a corpus assembled for it.
[RESULTS.md](RESULTS.md) holds every table; `summary.json` the medians behind them; the csv files one line
per process; `charts/` the figures; `blog/` three write-ups of different lengths.

## What ran

| | |
|---|---|
| SMG | `llm-tokenizer` 2.0.0, commit `19220b3fb`, default features. All sixteen checkpoints took its own encoder (`backend` in `encode-rounds.csv`). |
| fastokens | the fastokens stack of `references.json`: `fastokens` 0.3.5, `riptoken` 0.3.0, `tekken` 0.2.0, `tokenizers` 0.22.2 as its fallback |
| gigatoken | 0.11.0, commit `cd5ee648c`, as a Rust library, one document per call on the calling thread |
| tokenizers | the Hugging Face `tokenizers` crate 0.23.2, default pipeline |
| v1 | SMG built with `--features tokenizers-v1`: the `tokenizers` 1.0.0-rc.3 pipeline as the encoder |
| tiktoken-rs | 0.12.1, on gpt-oss and Kimi K3 |
| Transformers | 5.27.0 (Python 3.13, `tokenizers` 0.23.3), the chat-template reference only |
| Machine | a 4-vCPU cloud VM (Intel Xeon 2.1 GHz under KVM, AVX-512, 15 GB), Linux 6.18, Rust 1.100.0 |
| Models | the sixteen checkpoints of `models.json`, every file hash-verified |
| Corpus | `corpus.py`, seed 20261210: 33 texts per size class (256 to 500k tokens, 1M derived), 36 to 40 % of the bytes outside ASCII; 3,489 parity strings in 35 classes (`corpus-manifest.json`) |
| Rounds | encode 3, decode/streaming/batch 3, concurrency 3, chat 3, load and memory 1 |

## How it ran

```sh
# tokenizer files (pinned revisions, SHA-256 checked) and the six binaries
python crates/tokenizer/benches/compare/corpus.py --news <xlsum parquet> --repo . --c-source <pcre2 sources> \
    --models <models> --out <corpus>
python crates/tokenizer/benches/compare/chat_cases.py --corpus <corpus> --out <corpus>/chat.jsonl
python crates/tokenizer/benches/compare/run.py prepare --corpus <corpus> --any-corpus --models <models> \
    --columns smg,v1,fastokens,tokenizers,tiktoken-rs,gigatoken
# token ids first: timing two implementations that tokenize differently compares different work
python crates/tokenizer/benches/compare/run.py ids --corpus <corpus> --models <models>
# one fresh process per implementation and cell, pinned to a core
python crates/tokenizer/benches/compare/run.py run --corpus <corpus> --models <models> --cores 1,2,3 --cells encode
python crates/tokenizer/benches/compare/run.py run --corpus <corpus> --models <models> --cores 1 --cells decode
python crates/tokenizer/benches/compare/run.py run --corpus <corpus> --models <models> --cores 0,1,2,3 --cells memory
python crates/tokenizer/benches/compare/ext.py threads --corpus <corpus> --models <models> --threads 1,2,4,16 \
    --families deepseek-v4.1-flash,llama-3.2-1b,qwen3.6-27b,gpt-oss-20b,gemma-4-e2b-it,kimi-k3 \
    --columns smg,fastokens,tokenizers,gigatoken
python crates/tokenizer/benches/compare/ext.py chat --corpus <corpus> --models <models> --core 1
python crates/tokenizer/benches/compare/report.py --output <output> --to <this directory>
python crates/tokenizer/benches/compare/charts.py --summary summary.json --to charts
```

## What it shows

Encode, 192 cells (16 checkpoints, 6 sizes, cold and warm), one core:

- SMG reads the lowest time of all six implementations on 105 cells (52 cold, 53 warm); fastokens on 60,
  gigatoken on 22, the v1 pipeline on 5.
- Geometric mean of a reference's time over SMG's, cold / warm: fastokens 1.89x / 2.93x, gigatoken
  1.32x / 1.25x, `tokenizers` 1.0-rc 2.64x / 4.14x, `tokenizers` 0.23 22.8x / 67.7x, tiktoken-rs
  5.2x / 18.2x.
- Those means hide a split. On the nine plain byte-level BPE checkpoints fastokens is ahead cold
  (0.83x overall: 0.66x at 256 and 2k tokens, 1.07x at 1M) and level warm (1.08x); gigatoken is level
  (1.17x cold, 1.07x warm). On the other seven (tekken, byte-fallback BPE, a tiktoken file, WordPiece,
  Unigram) SMG is ahead of fastokens 5.4x cold and 10.6x warm and of gigatoken 1.65x and 1.68x, and
  gigatoken does not load two of them.

Decode and streaming (geometric mean over the families): a full decode of 2,048 ids takes SMG 7.2 ns
per token, 6.5x less than fastokens and 29x less than `tokenizers`; a streamed token 121 ns (4.7x,
8.9x); a step of 64 interleaved streams 65 ns (7.4x, 14.7x). tiktoken-rs is 1.5x to 2x behind on its two
families. gigatoken has no streaming decoder.

Chat templates (65 renders on 11 checkpoints both sides render): messages to prompt ids take SMG 15 µs
for one turn and 2.0 ms for 100 turns (about 41,500 tokens); Transformers in Python takes 232 µs and
89 ms. The ratio runs from 15x (one turn) to 169x (one long document); the render alone from 3x to 7.6x.
Prompt and ids are equal on 57 of the 65; the 8 that differ are Gemma 4 (all six conversations) and
Llama 4 (two), by whitespace: see below.

Load and memory (reference over SMG, geometric mean): load time fastokens 4.3x, gigatoken 2.2x,
`tokenizers` 1.6x; resident memory after the load 2.7x, 1.2x, 1.7x; high-water mark after a 1M-token
encode 3.5x, 1.4x, 5.6x. One 2k-token encode makes 1 to 6 allocator calls in SMG (235 on T5) and about
23,000 in `tokenizers`. With 64 threads each holding a tokenizer of its own, the kernel killed fastokens
on 9 checkpoints and `tokenizers` on 4 for lack of memory (15 GB); SMG and gigatoken finished all.

Concurrency (2k-token texts, threads on one shared tokenizer): from 1 to 4 threads SMG goes from 7-9 to
24-39 Mtok/s. fastokens reads higher on the four byte-level BPE checkpoints (27-44 Mtok/s at 4 threads),
SMG on Gemma 4 (24 against 11) and Kimi K3 (30 against 12). gigatoken's adapter holds its encoder behind
a lock, so its column is not its own parallel engine.

Token ids (3,489 strings per checkpoint): fastokens equals SMG on 55,433 of 55,824, `tokenizers` on 51,948
of 52,335, v1 on 55,818 of 55,824, tiktoken-rs on 6,966 of 6,978.

## Read with care

- **A shared 4-vCPU VM, three rounds.** Neighbouring cells of one implementation differ by up to 2x in
  places (the warm table shows it), far beyond the 20 % placement band of the published tables. A
  single cell's margin under about 50 % is not a finding; the counts and geometric means over many
  cells are steadier. Absolute figures are slower than the crate README's (another machine). Before
  these numbers are published, run the same commands on an idle bare-metal machine.
- **Another corpus than the published tables'**, by the same recipe.
- **The lock of `harness/smg-tok` was stale** against crate 2.0.0; the SMG and v1 binaries were built
  without `--locked`, and the lock in this change is the one that build wrote.
- **Where ids differ.** Llama 2: on 385 strings with leading or repeated spaces SMG differs from
  fastokens and `tokenizers` and equals Transformers (`legacy: false` in `tokenizer_config.json`; checked on
  four strings). Kimi K3: on texts of 128k tokens and more SMG cuts the text in windows as
  `tiktoken.rs` documents for the engine's own tokenizer, and differs from tiktoken-rs, fastokens and
  gigatoken by a few ids per megabyte; this run did not check that against Kimi's Python tokenizer.
  Mistral (tekken) against fastokens, Qwen 3.6 against `tokenizers` and gigatoken, gpt-oss against
  tiktoken-rs: a handful of strings, not looked into.
- **Chat renders that differ from Transformers 5.27.** Gemma 4: SMG writes a space before `<turn|>`
  after the system text and no newline after the final `<|turn>model`. Llama 4: SMG drops a trailing
  space of a message's content. Not looked into further; either side may be the one to follow.
- **gigatoken** is built for bulk encoding of files on many cores, which no cell here measures. Its
  cache lives across calls, so its cold cells start warmer than the others'. Its full decode was not
  timed (the decode cell needs a streaming decoder).
- **Concurrency.** Four cores, so 1, 2 and 4 threads; the 16-thread column oversubscribes them. A
  size class holds 33 texts and every thread encodes all of them, so an implementation whose cache is
  shared between threads meets most texts warm.
- **Load and memory ran once**, with the other cells' cores in use; the 8-thread rerun of the killed
  processes supplies their figures before the thread phases only.
- **The chat reference is Python.** It is what a Python serving stack pays per request, not a
  Rust-to-Rust comparison; no other crate here has a chat template call.
- **`unsafe`.** Lines of each crate's own `src` holding the keyword outside comments (grep, 2026-12-10):
  SMG 0 (the workspace denies `unsafe_code`), fastokens 0.3.5 147, gigatoken 0.11.0 413, `tokenizers`
  0.23.2 7, tiktoken-rs 0.12.1 1. Dependencies are not counted for any of them, SMG included.
