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
| Rounds | encode 7 (6 on BERT and T5: a container restart cut one round short), decode/streaming/batch 5, concurrency 3, chat 3, load and memory 1 |
| Reference checks | token ids against Transformers (`id-differences.md`), chat prompts against Transformers in both content forms (`chat-forms.json`), the bellwether fixture harness (`bellwether/`) |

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

Encode, 192 cells (16 checkpoints, 6 sizes, cold and warm), one core, median of the rounds:

- SMG reads the lowest time of all six implementations on 116 cells (53 cold, 63 warm); fastokens on 60
  (39 cold, 21 warm), gigatoken on 11, the v1 pipeline on 5.
- Counted strictly (RESULTS.md, "how firm the figures are"): SMG is the fastest in every single round on
  73 cells (37 cold, 36 warm) and in no round on 34 (24 cold, 10 warm); the other 85 change hands between
  rounds. Against the fastest other implementation, SMG is ahead by more than 20 % on 80 cells (38 cold, 42
  warm), inside 20 % on 86, behind by more than 20 % on 26 (21 cold, 5 warm).
- Geometric mean of a reference's time over SMG's, cold / warm: fastokens 1.91x / 3.04x, gigatoken
  1.36x / 1.33x, `tokenizers` 1.0-rc 2.69x / 4.38x, `tokenizers` 0.23 22.6x / 71.4x, tiktoken-rs
  5.5x / 17.0x.
- Those means hide a split. On the nine plain byte-level BPE checkpoints fastokens is ahead cold
  (0.84x overall: 0.67x at 256 tokens, 0.66x at 2k, 1.02x at 1M) and behind warm from 32k tokens up
  (1.15x overall: 0.80x at 256, 1.00x at 2k, 1.3x at 128k and more); gigatoken is behind by 1.23x cold and
  1.18x warm (ahead at 256 tokens cold, 0.85x). On the other seven (tekken, byte-fallback BPE, a tiktoken
  file, WordPiece, Unigram) SMG is ahead of fastokens 4.5x cold and 10.7x warm on the five checkpoints
  fastokens encodes itself, and of gigatoken 1.64x and 1.64x; gigatoken does not load BERT and T5, and on
  those two the fastokens column is `tokenizers` (fastokens declines the files), left out of these means.
- The 19 cold cells where fastokens leads by more than 20 % are all on the plain byte-level BPE
  checkpoints, mostly at 256 and 2k tokens. The v1 pipeline leads on three warm Llama 2 cells.

Decode and streaming (geometric mean over the families, five rounds): a full decode of 2,048 ids takes SMG
6.1 ns per token, 6.7x less than fastokens and 30x less than `tokenizers`; a streamed token 107 ns (4.8x,
9.2x); a step of 64 interleaved streams 59 ns (7.6x, 14.6x); the first text of a new stream 93 ns (4.4x,
8.6x). SMG leads fastokens on all 16 checkpoints in each of those rows (least: 1.5x, full decode on Kimi
K3). tiktoken-rs is 1.5x to 2x behind on its two families. gigatoken has no streaming decoder.

Chat templates: messages to prompt ids take SMG 14 µs for one turn and 1.9 ms for 100 turns (about 41,400
tokens); Transformers in Python takes 231 µs and 88 ms. The ratio runs from 17x (one turn) to 169x (one
long document); the render alone from 2.7x to 7.8x. All 65 renders that have a Transformers reference
(11 checkpoints) equal it in text and ids (`chat-forms.json`): 44 in either content form, 13 with string
content, 8 with parts content (Gemma 4, and two Llama 4 conversations). The timed reference rendered
string content, so those 8 cells are left out of the timing means.

Load and memory (reference over SMG, geometric mean): load time fastokens 4.3x, gigatoken 2.2x,
`tokenizers` 1.6x; resident memory after the load 2.7x, 1.2x, 1.7x; high-water mark after a 1M-token
encode 3.5x, 1.4x, 5.6x. tiktoken-rs loads its two families in half SMG's time. One 2k-token encode
makes 1 to 6 allocator calls in SMG (235 on T5) and 5,600 to 34,600 in `tokenizers`. With 64 threads
each holding a tokenizer of its own, the kernel killed fastokens on 9 checkpoints and `tokenizers` on 4
for lack of memory (15 GB); SMG and gigatoken finished all.

Concurrency (2k-token texts, threads on one shared tokenizer): from 1 to 4 threads SMG goes from 7-9 to
24-39 Mtok/s. fastokens reads higher on the four byte-level BPE checkpoints (27-44 Mtok/s at 4 threads),
SMG on Gemma 4 (24 against 11) and Kimi K3 (30 against 12). gigatoken's adapter holds its encoder behind
a lock, so its column is not its own parallel engine.

Token ids (3,489 strings per checkpoint): fastokens equals SMG on 55,433 of 55,824, `tokenizers` on 51,948
of 52,335, v1 on 55,818 of 55,824, tiktoken-rs on 6,966 of 6,978. Every string where a column differs
was then given to Transformers (`iddiff.py`, `id-differences.md`): on all 797 differing string/column
pairs that have a Python reference, SMG's ids are the reference's. Five Kimi K3 strings (against
tiktoken-rs) have no reference here.

Reference fixtures (`bellwether/`): the crate's fixture harness, run at the bellwether commit CI pins
(`40bc5125`) on the hand-written sets, compares 875 models: 20,508 encode cases (2,169,309 ids) and 7,598
per-token streaming-decode cases (274,832 ids) with no difference and an empty known-differences list.

## Read with care

- **A shared 4-vCPU VM.** A column's slowest round on a cell is typically 1.55x its fastest cold and
  1.64x warm (90th percentile 1.8x and 2.0x), far beyond the 20 % placement band of the published
  tables. A single cell's margin under about 50 % is not a finding; the per-round counts above and the
  geometric means over many cells are steadier. Absolute figures are slower than the crate README's
  (another machine). Before these numbers are published, run the same commands on an idle bare-metal
  machine.
- **Rounds were added in two sittings** (rounds 1 to 3, then 4 to 7 after a break, same binaries, same
  cores, three streams side by side); a container restart lost part of one round, which was dropped whole
  per checkpoint.
- **Another corpus than the published tables'**, by the same recipe.
- **The lock of `harness/smg-tok` was stale** against crate 2.0.0; the SMG and v1 binaries were built
  without `--locked`, and the lock in this change is the one that build wrote.
- **Where ids differ.** Llama 2: on 385 strings with leading or repeated spaces SMG differs from
  fastokens, gigatoken and `tokenizers` and equals Transformers (`legacy: false` in
  `tokenizer_config.json`). The rest are special-token spellings inside code or template text and
  random UTF-8: gpt-oss against tiktoken-rs (7), Qwen 3.6 against `tokenizers` and v1 (2) and gigatoken
  (4), MiniMax M3 and MiMo against v1 and gigatoken (2 each), Mistral tekken against fastokens (6); SMG
  equals Transformers on each. Kimi K3: on texts of 128k tokens and more SMG cuts the text in windows as
  `tiktoken.rs` documents for the engine's own tokenizer, and differs from tiktoken-rs, fastokens and
  gigatoken by a few ids per megabyte; Kimi's Python tokenizer needs `trust_remote_code` and was not run.
- **What the fixture run leaves out.** 22 gated models (Gemma, Llama 3.x and 4, Cohere and others) are
  not compared without a Hugging Face token; the sampled benchmark sets live in Git LFS, which this
  session could not fetch, so only the hand-written sets ran (CI adds one benchmark set in 3,500). The
  gateway's render-parity harness (`model_gateway/tests/bellwether_render_parity.rs`, about 50 listed
  differences, most of them deliberate) was not run.
- **Chat content form.** SMG hands a template the content in the form the template reads (a string or
  a list of parts). An earlier reading of this run compared SMG's parts-form prompt on Gemma 4 and Llama
  4 with Transformers' string-form prompt and called the whitespace a difference; `chat_forms.py`
  renders both forms and settles it.
- **gigatoken** is built for bulk encoding of files on many cores, which no cell here measures. Its
  cache lives across calls, so its cold cells start warmer than the others'. Its full decode was not
  timed (the decode cell needs a streaming decoder).
- **Concurrency.** Four cores, so 1, 2 and 4 threads; the 16-thread column oversubscribes them. A
  size class holds 33 texts and every thread encodes all of them, so an implementation whose cache is
  shared between threads meets most texts warm. Three rounds.
- **Load and memory ran once**, with the other cells' cores in use; the 8-thread rerun of the killed
  processes supplies their figures before the thread phases only.
- **The chat reference is Python.** It is what a Python serving stack pays per request, not a
  Rust-to-Rust comparison; no other crate here has a chat template call.
- **`unsafe`.** Lines of each crate's own `src` holding the keyword outside comments (grep, 2026-12-10):
  SMG 0 (the workspace denies `unsafe_code`), fastokens 0.3.5 147, gigatoken 0.11.0 413, `tokenizers`
  0.23.2 7, tiktoken-rs 0.12.1 1. Dependencies are not counted for any of them, SMG included; SMG's test
  and bench code holds counting allocators (`unsafe impl GlobalAlloc`) under `#[expect]`.
- **`run.py prepare --columns gigatoken`** was edited for this run and not run again end to end; the
  gigatoken binary was built by hand with the same command it issues.
