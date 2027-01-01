# smg-symphony

One parser for everything a model says. A model's output stream interleaves content, reasoning and
tool calls in a vendor-specific format; this crate turns it into typed events through one object
with one method, `Parser::feed`, whose lifecycle is expressed as input: the prompt the engine was
given, each decoded delta, the end of the stream. Every byte of output lands in exactly one event,
including bytes that were dropped or could not be parsed.

Status: the public types are the contract, the adapters render them for the Chat Completions,
Responses and Messages APIs, and the engine runs a format table; the tables under `formats` are
the families recorded so far, and the models table below says which, and how far each is.

## Architecture

[`docs/architecture.md`](docs/architecture.md) is the fuller account: how the parts depend on one another,
what each promises, how a table is added without touching the engine, and how a failure is classified and
surfaced.

Symphony is a library, not a service: a caller feeds it a model's output and takes typed events
back. SMG's gateway is its first caller, and the one crate of SMG's it depends on is
`openai-protocol`: the request's `tools` as the OpenAI API spells them, and the response shapes of
the three APIs the adapters render. Everything else here is the model families' own syntax.

### The pipeline

```text
prompt, output bytes --> Engine, running a Format table --> Events --> adapter --> API response
                         |                                   ^
                         +---- the call syntax's assembler --+   (json, tagged, pythonic, shape)

request tools, Format table --> Format::grammar --> Grammar --> the engine's structural tag
```

One object, one method. A `Parser` is fed `Input`s in lifecycle order: one `Prompt` (the prompt
the engine was given, so the parser knows where the model starts, inside its thought or not), any
number of `Delta`s (each engine chunk, decoded, with the spans that say which token wrote which
byte), one `End` (the engine's finish reason). Each call appends `Event`s to an `Events` list;
whole-output parsing is the same sequence with one `Delta`, so streaming and non-streaming share
one implementation.

Every byte of output lands in exactly one event: content, reasoning, a call's name, a fragment of
its arguments, bytes the format dropped as wrapping (`Dropped`, with the reason), or bytes a region
could not be parsed from (`Malformed`, returned whole with the reason, or as `Dropped` bytes behind
an event of no bytes where the syntax's block is never prose). Nothing vanishes silently, and a
client that wants the raw text back can have it. The one exception is asked for: an engine given
the request's stop strings reads nothing from a stop on, so a hidden stop's bytes and the output
after it reach no event.

### The public types

The surface is the crate root: the modules it declares public and the names it re-exports, which
the gateway, the bindings and the tests build on (`tests/parser/surface.rs` pins the list). The assemblers,
the scanner and the token ledger are the engine's own.

| Type or function | What it is |
|---|---|
| `Parser` (`feed`) | The one trait: one instance per generated choice, fed `Input`s, filling `Events`. |
| `Input`, `TokenSpan`, `EngineFinish` | The lifecycle steps and the token-to-byte alignment the gateway's decoder gives. |
| `formats::for_model`, `formats::Table` | The registry: the table that reads a model id's output, with the model's own turn opener, for every checkpoint in the models table below with a table; `Table::named` the table an operator names (`Table::name`: the gateway's `--tool-call-parser` and `--reasoning-parser`, or a worker's labels, select the model's output format). |
| `Event`, `Events`, `Text` | The output: `Content`, `ReasoningStart`/`Reasoning`/`ReasoningEnd`, `ToolCallStart`/`ToolCallArguments`/`ToolCallEnd`, `Dropped`, `Malformed`, `Finish`. `Text` carries the bytes and the engine tokens they cost. |
| `DropReason`, `MalformedReason`, `FinishReason` | Why bytes were dropped, why a region could not be parsed, and the refined finish (`tool_calls` when calls were made). |
| `CallEnd` | How each call ended, on its `ToolCallEnd`: closed by the model, left open at the model's own stop, or cut. A driver that must not hand on a call the model did not finish reads it there. |
| `ParseError` | Lifecycle misuse, the one error: a step fed out of order. A parser never fails on the output's bytes; what was pushed before the error is final. |
| `Format`, `Emits`, `CallSyntax` | A model family's table: terminals (the marker strings), states (what the text in them is: content, reasoning, a call's arguments, wrapping), rows (`state + terminal = state`), the call syntax inside the arguments state, and the turn opener. The call syntax is a family's, or a call given as data (`CallSyntax::Shaped`, a `shape::CallShape`) as a response template writes it. A table read from a response template has the rows its fields need as well: turn anchors, the state a turn starts in, framing whose text is dropped, stays trimmed as the template's fields are, a stop that closes a call, and the terminals that are stop tokens. A table whose template opens the turn after a user message only names the state a turn the prompt leaves unopened starts in (DeepSeek V4: the thought). Built with a small builder and checked by `Format::validate`. `Format::turn_opener` names the opener, `Format::replay` cuts the prompt to the part the engine replays, and `Format::reasoning_open` says whether that replay leaves the model inside its thought; `Format::thinks_first` says the template writes the thought before every call and answer. |
| `Engine` | The one parser that runs any table: `Engine::new(format, declared)`. |
| `StopStrings`, `Engine::stopping_at` | A request's stop strings, matched by the engine itself: outside a thought the output ends at the first of them and a call one falls in stays cut, and inside a thought they rest. `Engine::stopped_at` names the stop that ended the output, `Engine::tokens_resolved` counts the tokens resolved, and `Engine::settle_stops` reads what is held as the output's end (`docs/engine.md`). |
| `ValueRead`, `Inferred`, `Format::reads_values_with` | How a shaped call's values read: a tagged value's text by the template's parser (`shape::ValueParser`), typed by its parameter's schema; a member of JSON arguments held and typed where the reader says; a key written twice. A table names its reader; `Inferred`, the default, reads as the tagged tables do, and a crate that implements a template library's semantics gives its own. |
| `shape::Layout`, `Format::with_layout` | How the model's chat template writes a turn where a response template's patterns leave the text open: the whitespace a `\s*` stands for, the text outside every field, each part of a call, the values, a thought and an answer, and which close the template writes for a region it closes more than one way. Whoever compiles the table learns it from a rendering, reading the call's shape through `Format::call_syntax` and the markers through `Format::terminal_texts`, and gives it to the table; `Layout::check` says whether it fits. Parsing does not read it; the structural tags of a shaped call are written from it. |
| `Declared` | What the request's tools declare: the parameter types, which type a tagged call's values and the quoted pythonic dialect's (`Declared::kind`), and whether a tool declares a function (`Declared::declares`), which decides whether a list after content is held and read as calls. |
| `formats::*` | One function per family, each returning its table: `qwen3(syntax)`, `qwen2_5()`, `deepseek_v3()`, `deepseek_v3_1()`, `deepseek_v3_2()`, `deepseek_v4()`, `deepseek_v4_1()`, `seed_oss()`, `hy4()`, `ling()`, `iquest()`, `glm()`, `glm4()`, `k2_horizon()`, `longcat()`, `olmo3()`, `lfm2_5()`, `lfm2_5_quoted()`, `lfm2_5_single_quoted()`, `llama4()`, `xlam()`, `sarashina()`, `json()`, `minimax_m2()`, `minimax_m3()`, `step5()`, `steptml()`, `kimi_k3()`, `kimi_k2()`, `kimi()`, `inkling()`, `inkling2()`, `minicpm5()`, `dots3()`, `gemma4()`, `function_gemma()`, `mistral()`, `mistral_v13()`, `llama_nemotron()`, `command()`, `gpt_oss()`, `ergo()`, `ripple()`, `zaya()`, `beam()`, `forced()`, `plain()`. |
| `adapt::chat`, `adapt::responses`, `adapt::messages` | Pure functions from events to Chat Completions, Responses and Messages API shapes, streamed (`delta`, `Stream`) and whole (`message`, `output`); the driver adds only the envelope. |
| `Grammar`, `Tag`, `Format::grammar`, `Format::grammar_for`, `grammar::Options` | The structural tag an engine takes for a forced or required call, derived from the same table and the request's tools, or `None` for a table without calls: `to_json()` as the engine reads it, `payload()` as a request carries it. `grammar_for` takes the request's `Options`, one call among them (a named function, `parallel_tool_calls: false`); `Format::answer_grammar` is the tag for an answer that is JSON a schema accepts (`response_format`). Where the prompt opened that answer itself (`Format::answer_opened`), `Format::opened_answer_grammar` is its tag: the schema and the answer's end alone, and `Format::opened_call_grammar` is the tag of a call the request owes there: the way from the answer to the calls first; `Format::left_inside` says from one replay of the prompt whether it leaves the model inside its thought or inside such an answer. A table given its vocabulary's added tokens (`Format::marker_tokens`) writes each marker that is one token as that token (`Grammar::Token`) inside its tags; `CallSyntax::tag_texts` lists each syntax's own tags. A call given as data gets its tag from the table's layout (`Format::with_layout`): what the model's chat template writes, and no tag without one. |
| `Format::turn_grammar`, `Turn`, `Format::output_spelling`, `OutputSpelling`, `Output`, `Format::output_position` | The output grammar for a whole assistant turn, for a table whose calls are addressed to a tool (a call given as data whose header names the tool and whose parameters are tags around raw text): the thought, then an answer (free, JSON, a regex or an EBNF grammar) or calls to the tools the request lets the model call, each held to its schema, from the first token. `output_spelling` reads the turn's texts from the table's rows and the call's shape; `OutputSpelling::grammar` builds the grammar for one request (`Output`: where `output_position` says the prompt leaves the model, the tools, the choice, the answer's format). `turn_grammar` is the one call a gateway makes: it builds that grammar for a request (`Turn`) or refuses what it cannot hold. A tag may end at any of several texts (`Bound`), and JSON may keep words out of its strings. |

### The modules

- `format`, `formats`: the table type and the tables, one per family. A table is data, read by
  the engine and by the grammar derivation alike; it says what the template writes and nothing
  about how to parse it.
- `engine`, `markers`, `tokens`, `ids`: the engine, its scanner and its token ledger (both
  crate-private) and the call ids it mints (`CallIds`, for a harness that replays a nonce).
- `declared`: the parameter types the request's tools declare and the function its `tool_choice`
  forces, which type a tagged call's values.
- `json`: the JSON family's assembler (`{"name": ..., "arguments": {...}}` as it arrives,
  streaming the model's own argument bytes), the JSON list (xLAM's bare, Llama Nemotron's between
  markers), the named call (a tool's name, a marker, then the call's object as Inkling writes it
  or the arguments alone as Mistral does: one reader, what follows the marker its parameter), the
  forced call's arguments as the whole output, and the partial-JSON and prefix readers they rest
  on.
- `tagged`: the assemblers for arguments written as tags: Qwen 3.5's `<function=`/`<parameter=`,
  the keyed `<arg_key>`/`<arg_value>` pairs (GLM, Ling, Hy4, IQuest), the attributed
  `<parameter name="…">` tags in four spellings (MiniMax M2, dots3, MiniCPM5, DeepSeek's DSML,
  Kimi K3's XTML), MiniMax M3's XML tree; and the value reader that turns a value's text into the
  JSON the request's tools declare.
- `pythonic`: calls written as Python, `name(key=value)`.
- `shape`: a call's parts given as data, as a template's own patterns write them: linear patterns
  (literals, runs of a class of characters, `\b`, optional literals) and the ways a value ends,
  checked for what a stream can decide; a matcher that runs them over the output as it arrives
  and answers as Python's `regex` module does for the whole text, and a search that finds where
  the text before a closing marker starts; an interner that keeps a shape built at run time
  `'static`; and the call they make up, its header after the region's marker, its arguments (one
  JSON value, an object that names the call, or tagged parameters found as `finditer` finds them)
  and its trailer before the closing marker, with the assembler that reads it: a marker whose
  header does not match opens no call and is given back to the state it came in.
- `grammar`: the structural-tag derivation and its per-syntax spellings (`keyed`, `xtml`,
  `tagged`, `pythonic`, `attributed` for MiniMax M2's, dots3's, MiniCPM5's and DSML's, `xml`
  for MiniMax M3's, `json` for the JSON family's: a call's object, xLAM's and Llama Nemotron's
  lists, Inkling's named JSON and Mistral's named arguments; the compact keyed spelling sits beside
  `keyed`'s), with the argument shapes a JSON schema pins (`schema`).
- `adapt`: the three API adapters, every response policy in one place.
- `event`, `input`, `parser`: the contract above.

### Adding a model

A model of a known syntax costs a table and evidence, no engine change:

1. Read the chat template and write the table under `formats/`: the markers as terminals, the
   states, the rows, the call syntax, the turn opener. Unit tests on the recorded shapes.
2. Add the model's parity row to `tests/bellwether_parse_fixtures.rs`, which replays bellwether's
   recorded sets through the table at every chunking and compares every byte against the reference.
3. Replay the whole set on a checkout; the models table below records the result.

A new call syntax costs an assembler under `json`, `tagged` or `pythonic`, a `CallSyntax` variant,
and a grammar module under `grammar`, each with the same evidence. A syntax a template writes as
patterns (a response template's) costs none of them: it is a `shape::CallShape`, data the shaped
syntax runs. Its structural tag comes from the layout its chat template renders, which no table
derives yet.

### Evidence

Symphony is judged against [bellwether](https://github.com/smg-project/bellwether), a corpus of
recorded fixtures: for every checkpoint group, the chat template's own renders and the model's
outputs, at benchmark scale, with the reference parse beside each. The parity test replays them
through the tables; a derived grammar is pinned in unit tests to the hand-written tag it replaces
where one existed, and was checked in review against the recorded calls where none did.

`cargo bench -p smg-symphony --bench throughput` measures what a table costs on its own: the bytes
per second of a turn fed whole and in eight-byte pieces, one subject per call syntax, the bytes per
second of prose with no marker in it, and the construction of an engine, which is the parser's
per-request setup. Over the recorded slices of bellwether's hand-written sets (per table, one
output of each family: plain text, one call, parallel calls, a thought and a call, and a malformed
call cut from the one call's; `tests/common/slices.rs` reads them from the tree
`BELLWETHER_FIXTURES` names, and the rows are skipped with a notice without it) it measures the
output fed whole, one character at a time and in pieces of about a token
(`slice/<family>/{whole,chars,tokens}`, in bytes or tokens per second), the parts of the setup
(`setup/{table,validate,scanner,declared,engine}`) and the adapters over the events a slice
produces (`adapt/{chat_deltas,chat_message,messages_stream}`, per event). A change to the decode
path carries its rows.

#### Producing a throughput row

A Symphony change carries a throughput row measured from this bench, not from a gateway bed:
three interleaved repeats on one pinned core, against `main` built the same way.

1. Build the bench on `main` and on the change, each in its own checkout and target directory:
   `cargo bench -p smg-symphony --bench throughput --no-run` prints the binary's path. The two
   binaries must carry the same rows: where `main`'s bench lacks a group the change measures (the
   `slice` and `adapt` groups are this harness's), copy the change's `crates/symphony/benches/`
   and `crates/symphony/tests/common/slices.rs` into the `main` checkout before building there,
   so each binary reads its own crate through one harness. Both runs read the slices from one
   unpacked bellwether tree, the commit `.github/versions/bellwether.ref` pins:
   `BELLWETHER_FIXTURES=<tree>` on both commands.
2. Run the two binaries interleaved, three repeats each, pinned to one core, saving one baseline
   per repeat, with the directory the baselines go to named outright (a bench binary run on its
   own, outside `cargo bench`, writes to `./target/criterion` of the current directory otherwise):
   `CRITERION_HOME=<baselines dir> taskset -c 7 <main binary> --bench --save-baseline main-1 'slice/thought_call/tokens'`,
   then the change's binary with `pr-1`, then `main-2`, `pr-2`, `main-3`, `pr-3`. One directory
   serves both sides: the labels keep them apart.
3. Render the table for the pull request's Numbers section:
   `python3 crates/symphony/scripts/throughput_row.py --filter slice/thought_call/tokens main=<baselines dir> pr=<baselines dir>`
   prints, per bench, the median of the repeats with their spread and the change against `main`.
   A label is a name of your own (`main`, `pr`): `base`, `new` and `change` are criterion's and
   are refused.

The filter names the question: `slice/<family>/tokens` for the streaming cost per token,
`slice/<family>/chars` for the per-delta floor, `slice/<family>/whole` for an output read at once,
`setup/` for the per-request fixed cost, `adapt/` for the adapters and `prose/` for text with no
marker in it. A slice row is the reading alone, the engine built outside the timing; the
per-request setup is `setup/engine`'s row. A row measured on a loaded machine is provisional and
says so; a regression in a row is a regression, reverted before it is explained.

`fuzz/` holds coverage-guided fuzz targets for the engine over every table (cargo-fuzz on a
nightly toolchain, a workspace of its own): the fuzzer's bytes, cut into deltas it also chooses,
are replayed whole and in pieces and checked against the contract on every input, with the
recorded slices of bellwether's hand-written sets (one output per table and family: plain text,
one call, parallel calls, a thought and a call, a malformed call cut from the one call's) as the
seeds, read from the fixture tree at fuzz time. `fuzz/README.md` says how a target is run, what
it checks, where its seeds come from and how a crash is minimized and filed; the nightly workflow
runs every target for a bounded time.

## Models

Symphony's target is every checkpoint group bellwether has a manifest for; a group is the
checkpoints that share a tokenizer and a template, recorded once by its primary. The table below
lists the groups bellwether has recorded, and the groups it listed before bellwether's manifests
outgrew it; its rows are edited by hand, and `tests/readme.rs` checks them against the registry on
`cargo test`, so it says what this branch holds: a row that differs from the registry fails the
build. It runs newest first: **Released** is the day the
primary's Hugging Face repository was created. The registry behind `formats::for_model` keeps its
groups as data, `src/formats/groups.json` (one group per line: the table, the group's own turn
opener and its own text after the thought's close where its template differs from the table's;
compiled in by the crate's build script), and the test checks this table against it.

A group is **ready** when its table is on main, bellwether's `main` holds the group's
benchmark-scale set (the count in **bellwether set**), and a run of the fixture test
(`tests/bellwether_parse_fixtures.rs`) on main's code has replayed every case of that set at every
chunking with no difference. That run is local, and the pull request that marked the group ready
records it: SMG's CI runs the fixture test on every change to the crate against the tree its
fixture job unpacks from the bellwether commit pinned in `.github/versions/bellwether.ref` (every
hand-written set, and one compressed set in 3,500 of bellwether's), every case of it: of a ready
group's benchmark-scale sets, CI guards the ones that sample picks, not the whole count. **Replaying the set**
means the table is on main and bellwether's `main` holds the set, and that run has not finished.
A group bellwether recorded under another checkpoint's slug, because that checkpoint shares its
tokenizer, template and generation config (the group's manifest names it), replays that recording
under its own row.
**Awaiting fixtures** means the table is on main and bellwether has not recorded the group's set
yet; every such table was previewed against bellwether's scale run of 2026-10-06 with no
difference. **Pending** means no table yet.

The gateway reads reasoning and tool calls with one Symphony table. A registered checkpoint
uses its table automatically. An unregistered checkpoint uses plain text unless a model card,
worker label, configured model alias, or parser flag identifies its format. Use a registered
table name with `--tool-call-parser` or `--reasoning-parser`. For example,
`--tool-call-parser qwen3_tagged` reads Qwen3's tagged calls, and
`--tool-call-parser sarashina` reads Sarashina's function-call dictionaries.
Use `hf` for the format compiled from the tokenizer's `response_template`.

<!-- models: begin -->
Newest first; the status column reads ready, replaying the set, awaiting fixtures, or pending.

| Released | Group | Model | Also | Table | bellwether set | Status |
|---|---|---|---|---|---:|---|
| 2026-12-16 | [nemochonk-flash-422b-a24b-preview](https://github.com/smg-project/bellwether/tree/main/fixtures/nemochonk-flash-422b-a24b-preview) | mistralai/NemoChonk-Flash-422B-A24B-Preview | NemoChonk-Nano-95B-A7B-Preview | `mistral_v13` | 34 | replaying the set |
| 2026-12-03 | [qwen4-35b-a3b](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen4-35b-a3b) | Qwen/Qwen4-35B-A3B | Qwen4-35B-A3B-FP8 | `qwen3`, tagged calls | — | awaiting fixtures |
| 2026-11-23 | [ergo](https://github.com/smg-project/bellwether/tree/main/fixtures/ergo) | Amazon-FMR/Ergo | Ergo-bf16, Ergo-mxfp8 | `ergo` | 488,181 | replaying the set |
| 2026-11-17 | [hy4-flash](https://github.com/smg-project/bellwether/tree/main/fixtures/hy4-flash) | tencent/Hy4-flash |  | `hy4` | 487,816 | replaying the set |
| 2026-11-11 | [singvl-s1-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/singvl-s1-4b) | inclusionAI/SingVL_S1_4B |  | `qwen3`, tagged calls | 28 | replaying the set |
| 2026-11-10 | [zoomgain-9b](https://github.com/smg-project/bellwether/tree/main/fixtures/zoomgain-9b) | inclusionAI/ZoomGain-9B | ZoomGain-4B | `qwen3`, tagged calls | 28 | replaying the set |
| 2026-11-08 | [minimax-h3-image-pe](https://github.com/smg-project/bellwether/tree/main/fixtures/minimax-h3-image-pe) | MiniMaxAI/MiniMax-H3-Image-PE |  | `qwen3`, tagged calls | 28 | replaying the set |
| 2026-11-06 | [arete-27b](https://github.com/smg-project/bellwether/tree/main/fixtures/arete-27b) | NousResearch/Arete-27B |  | `qwen3`, tagged calls | 28 | replaying the set |
| 2026-11-06 | [cola2](https://github.com/smg-project/bellwether/tree/main/fixtures/cola2) | ByteDance-Seed/Cola2 |  | `qwen3` | — | awaiting fixtures |
| 2026-11-04 | [inkling-2-small](https://github.com/smg-project/bellwether/tree/main/fixtures/inkling-2-small) | thinkingmachines/Inkling-2-Small | Inkling-2-Small-MXFP8 | `inkling2` | 488,180 | replaying the set |
| 2026-11-04 | [longcat-2.5](https://github.com/smg-project/bellwether/tree/main/fixtures/longcat-2.5) | meituan-longcat/LongCat-2.5 |  | `longcat` | 474,993 | replaying the set |
| 2026-11-04 | [ripple-65b-preview](https://github.com/smg-project/bellwether/tree/main/fixtures/ripple-65b-preview) | ricursiveAI/Ripple-65B-Preview |  | `ripple` | 488,178 | replaying the set |
| 2026-10-31 | [silentvision-52m](https://github.com/smg-project/bellwether/tree/main/fixtures/silentvision-52m) | srmortal/SilentVision-52M |  | `plain` | 5 | replaying the set |
| 2026-10-30 | [mage-vl-cowork](https://github.com/smg-project/bellwether/tree/main/fixtures/mage-vl-cowork) | microsoft/Mage-VL-Cowork |  | `qwen3` | 28 | replaying the set |
| 2026-10-29 | [hy4](https://github.com/smg-project/bellwether/tree/main/fixtures/hy4) | tencent/Hy4 |  | `hy4` | 487,816 | replaying the set |
| 2026-10-26 | [lbs-27b](https://github.com/smg-project/bellwether/tree/main/fixtures/lbs-27b) | inclusionAI/LBS-27B |  | `qwen3`, tagged calls | 28 | replaying the set |
| 2026-10-26 | [otel-2.0-llm-31b-it](https://github.com/smg-project/bellwether/tree/main/fixtures/otel-2.0-llm-31b-it) | RedHatAI/OTel-2.0-LLM-31B-IT |  | `gemma4` | 31 | replaying the set |
| 2026-10-24 | [d1-2b](https://github.com/smg-project/bellwether/tree/main/fixtures/d1-2b) | LiquidAI/d1-2B |  | `qwen3`, tagged calls | 9 | replaying the set |
| 2026-10-24 | [d1-omni-2b](https://github.com/smg-project/bellwether/tree/main/fixtures/d1-omni-2b) | LiquidAI/d1-Omni-2B |  | `qwen3`, tagged calls | — | awaiting fixtures |
| 2026-10-24 | [lfm3-1.7b-nvfp4](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm3-1.7b-nvfp4) | LiquidAI/LFM3-1.7B-NVFP4 |  | `qwen3`, tagged calls | 28 | replaying the set |
| 2026-10-24 | [nanbeige4.3-33b](https://github.com/smg-project/bellwether/tree/main/fixtures/nanbeige4.3-33b) | Nanbeige/Nanbeige4.3-33B |  | `qwen3`, tagged calls | 28 | replaying the set |
| 2026-10-23 | [atria-dawn](https://github.com/smg-project/bellwether/tree/main/fixtures/atria-dawn) | internlm/Atria-Dawn |  | `glm` | 32 | replaying the set |
| 2026-10-23 | [lfm3-1.7b](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm3-1.7b) | LiquidAI/LFM3-1.7B |  | `qwen3`, tagged calls | 32 | replaying the set |
| 2026-10-23 | [minicpm-ocr-jev](https://github.com/smg-project/bellwether/tree/main/fixtures/minicpm-ocr-jev) | openbmb/MiniCPM-OCR-Jev | MiniCPM-OCR-Jev-AWQ, MiniCPM-OCR-Jev-GPTQ | `qwen3`, tagged calls | 19 | replaying the set |
| 2026-10-22 | [wevisone-vl-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/wevisone-vl-4b) | tencent/WeVisOne-VL-4B | WeVisOne-VL-2B | `qwen3` | 19 | replaying the set |
| 2026-10-21 | [flint](https://github.com/smg-project/bellwether/tree/main/fixtures/flint) | RecursiveSI/flint |  | `glm` | 30 | replaying the set |
| 2026-10-21 | [lfm3-omni-2b](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm3-omni-2b) | LiquidAI/LFM3-Omni-2B |  | `qwen3`, tagged calls | 23 | replaying the set |
| 2026-10-21 | [minicpm-ocr-1.0](https://github.com/smg-project/bellwether/tree/main/fixtures/minicpm-ocr-1.0) | openbmb/MiniCPM-OCR-1.0 | MiniCPM-OCR-1.0-AWQ, MiniCPM-OCR-1.0-GPTQ | `qwen3`, tagged calls | 19 | replaying the set |
| 2026-10-21 | [ovisocr3](https://github.com/smg-project/bellwether/tree/main/fixtures/ovisocr3) | ATH-MaaS/OvisOCR3 |  | `qwen3`, tagged calls | 19 | replaying the set |
| 2026-10-19 | [lfm3-vl-2b](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm3-vl-2b) | LiquidAI/LFM3-VL-2B |  | `qwen3`, tagged calls | 32 | replaying the set |
| 2026-10-19 | [spark-x2.6-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/spark-x2.6-4b) | XHToken/Spark-X2.6-4B | Spark-X2.6-1.7B | `glm` | 27 | replaying the set |
| 2026-10-17 | [sentiment-analysis-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/sentiment-analysis-7b) | microsoft/Sentiment-Analysis-7B |  | `plain` | — | awaiting fixtures |
| 2026-10-16 | [nvidia-nemotron-labs-dory1.0-4b-bf16](https://github.com/smg-project/bellwether/tree/main/fixtures/nvidia-nemotron-labs-dory1.0-4b-bf16) | nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 | NVIDIA-Nemotron-Labs-Dory1.0-4B-MXFP8, NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4 | `qwen3`, tagged calls | 27 | replaying the set |
| 2026-10-16 | [ornith-1.5-122b](https://github.com/smg-project/bellwether/tree/main/fixtures/ornith-1.5-122b) | ornith-ai/Ornith-1.5-122B |  | `qwen3`, tagged calls | 28 | replaying the set |
| 2026-10-16 | [zwz2-27b](https://github.com/smg-project/bellwether/tree/main/fixtures/zwz2-27b) | inclusionAI/ZwZ2-27B |  | `qwen3`, tagged calls | 19 | replaying the set |
| 2026-10-16 | [zwz2-9b](https://github.com/smg-project/bellwether/tree/main/fixtures/zwz2-9b) | inclusionAI/ZwZ2-9B | ZwZ2-4B | `qwen3`, tagged calls | 19 | replaying the set |
| 2026-10-15 | [hy-memory-30b-a3b](https://github.com/smg-project/bellwether/tree/main/fixtures/hy-memory-30b-a3b) | tencent/Hy-Memory-30B-A3B | Hy-Memory-30B-A3B-FP8 | `hy_v3` | 468,421 | replaying the set |
| 2026-10-15 | [memt-1.0-nano](https://github.com/smg-project/bellwether/tree/main/fixtures/memt-1.0-nano) | MemTensor/MemT-1.0-Nano |  | `qwen3`, tagged calls | 28 | replaying the set |
| 2026-10-15 | [muse-spark-open-816b-a42b](https://github.com/smg-project/bellwether/tree/main/fixtures/muse-spark-open-816b-a42b) | meta-models/Muse-Spark-Open-816B-A42B | Muse-Spark-Open-816B-A42B-NVFP4 | `muse_spark` | — | awaiting fixtures |
| 2026-10-15 | [sage-a1.5](https://github.com/smg-project/bellwether/tree/main/fixtures/sage-a1.5) | InternScience/Sage-A1.5 |  | `qwen3`, tagged calls | 28 | replaying the set |
| 2026-10-14 | [granite-switch-4.1-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/granite-switch-4.1-8b) | ibm-granite/granite-switch-4.1-8b | granite-switch-4.1-30b | `qwen2.5` | 19 | replaying the set |
| 2026-10-13 | [ling-3.1-flash](https://github.com/smg-project/bellwether/tree/main/fixtures/ling-3.1-flash) | inclusionAI/Ling-3.1-flash | Ling-3.1-flash-1019 | `ling` | 32 | replaying the set |
| 2026-10-12 | [lfm2.5-24b-a2b](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2.5-24b-a2b) | LiquidAI/LFM2.5-24B-A2B | LFM2.5-24B-A2B-FP8 | `lfm2.5` | 13 | replaying the set |
| 2026-10-12 | [nvidia-nemotron-3.5-super-vl-120b-a12b-bf16](https://github.com/smg-project/bellwether/tree/main/fixtures/nvidia-nemotron-3.5-super-vl-120b-a12b-bf16) | nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 | NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 | `qwen3`, tagged calls | 27 | replaying the set |
| 2026-10-09 | [glm5.3-flash-e192-dgx-spark](https://github.com/smg-project/bellwether/tree/main/fixtures/glm5.3-flash-e192-dgx-spark) | autotrust/GLM5.3-Flash-E192-DGX-Spark |  | `glm` | 30 | replaying the set |
| 2026-10-09 | [nvidia-nemotron-3.5-bolt-74b-a9b-bf16](https://github.com/smg-project/bellwether/tree/main/fixtures/nvidia-nemotron-3.5-bolt-74b-a9b-bf16) | nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16 | NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB | `qwen3`, tagged calls | 27 | replaying the set |
| 2026-10-09 | [youtu-parsing-omni](https://github.com/smg-project/bellwether/tree/main/fixtures/youtu-parsing-omni) | tencent/Youtu-Parsing-Omni |  | `qwen3` | 1 | replaying the set |
| 2026-10-07 | [beam-1.0-501b-a23b](https://github.com/smg-project/bellwether/tree/main/fixtures/beam-1.0-501b-a23b) | reflection/Beam-1.0-501B-A23B | Beam-1.0-501B-A23B-FP8, Beam-1.0-501B-A23B-NVFP4 | `beam` | 32 | replaying the set |
| 2026-10-07 | [lightonocr-3-0.8b](https://github.com/smg-project/bellwether/tree/main/fixtures/lightonocr-3-0.8b) | lightonai/LightOnOCR-3-0.8B |  | `qwen3`, tagged calls | 19 | replaying the set |
| 2026-10-07 | [lightonocr-3-1b](https://github.com/smg-project/bellwether/tree/main/fixtures/lightonocr-3-1b) | lightonai/LightOnOCR-3-1B |  | `plain` | 5 | replaying the set |
| 2026-10-07 | [minicpm-v-4.7-35b-a3b](https://github.com/smg-project/bellwether/tree/main/fixtures/minicpm-v-4.7-35b-a3b) | openbmb/MiniCPM-V-4.7-35B-A3B |  | `qwen3`, tagged calls | 19 | replaying the set |
| 2026-10-06 | [lightonocr-3-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/lightonocr-3-4b) | lightonai/LightOnOCR-3-4B |  | `qwen3`, tagged calls | 19 | replaying the set |
| 2026-10-06 | [minicpm-v-4.7-1b](https://github.com/smg-project/bellwether/tree/main/fixtures/minicpm-v-4.7-1b) | openbmb/MiniCPM-V-4.7-1B | MiniCPM-V-4.7-1B-GPTQ | `qwen3`, tagged calls | 19 | replaying the set |
| 2026-10-05 | [d1-3b](https://github.com/smg-project/bellwether/tree/main/fixtures/d1-3b) | LiquidAI/d1-3B |  | `lfm2.5` | 589,657 | replaying the set |
| 2026-10-05 | [nld-uni](https://github.com/smg-project/bellwether/tree/main/fixtures/nld-uni) | nvidia/NLD-Uni |  | `qwen3`, tagged calls | 27 | replaying the set |
| 2026-10-05 | [nvidia-nemotron-3.5-bolt-e4b-bf16](https://github.com/smg-project/bellwether/tree/main/fixtures/nvidia-nemotron-3.5-bolt-e4b-bf16) | nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 |  | `gemma4` | 28 | replaying the set |
| 2026-10-03 | [colgrep-agent-2b](https://github.com/smg-project/bellwether/tree/main/fixtures/colgrep-agent-2b) | lightonai/colgrep-agent-2B |  | `minicpm5` | 31 | replaying the set |
| 2026-10-02 | [flora-rewarder](https://github.com/smg-project/bellwether/tree/main/fixtures/flora-rewarder) | nvidia/Flora-Rewarder |  | `qwen3`, tagged calls | 19 | replaying the set |
| 2026-10-02 | [h2o-lightning-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/h2o-lightning-4b) | h2oai/h2o-lightning-4b |  | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-10-02 | [kolibri-1](https://github.com/smg-project/bellwether/tree/main/fixtures/kolibri-1) | Aleph-Alpha/Kolibri-1 |  | `qwen3` | 31 | replaying the set |
| 2026-10-01 | [flora-captioner](https://github.com/smg-project/bellwether/tree/main/fixtures/flora-captioner) | nvidia/Flora-Captioner |  | `plain` | 2 | replaying the set |
| 2026-10-01 | [granite-4.1-3b-llmon-preview](https://github.com/smg-project/bellwether/tree/main/fixtures/granite-4.1-3b-llmon-preview) | ibm-granite/granite-4.1-3b-llmon-preview |  | `qwen2.5` | 15 | replaying the set |
| 2026-10-01 | [userlm-2.0](https://github.com/smg-project/bellwether/tree/main/fixtures/userlm-2.0) | microsoft/UserLM-2.0 |  | `plain` | — | awaiting fixtures |
| 2026-09-30 | [mistral-large-4-1t-a52b](https://github.com/smg-project/bellwether/tree/main/fixtures/mistral-large-4-1t-a52b) | mistralai/Mistral-Large-4-1T-A52B | Mistral-Large-4-1T-A52B-NVFP4 | `mistral_v13` | 32 | replaying the set |
| 2026-09-29 | [arex-2](https://github.com/smg-project/bellwether/tree/main/fixtures/arex-2) | BAAI/AREX-2 |  | `qwen3`, tagged calls | 474,563 | replaying the set |
| 2026-09-29 | [jais-3-32b-fp8](https://github.com/smg-project/bellwether/tree/main/fixtures/jais-3-32b-fp8) | IFM/Jais-3-32B-FP8 | Jais-3-3.7B-FP8, Jais-3-375B-A23B-FP8, Jais-3-7B-FP8 | `k2_horizon` | 12 | replaying the set |
| 2026-09-29 | [jais-3-mova-36b-a4b-fp8](https://github.com/smg-project/bellwether/tree/main/fixtures/jais-3-mova-36b-a4b-fp8) | IFM/Jais-3-MoVA-36B-A4B-FP8 |  | `k2_horizon` | 8 | replaying the set |
| 2026-09-28 | [iquest-q1](https://github.com/smg-project/bellwether/tree/main/fixtures/iquest-q1) | IQuestLab/IQuest-Q1 |  | `iquest` | 503,289 | replaying the set |
| 2026-09-27 | [naive-n0.5-flash](https://github.com/smg-project/bellwether/tree/main/fixtures/naive-n0.5-flash) | NaiveAI/Naive-N0.5-Flash |  | `qwen3`, tagged calls, the value between the tags | 32 | replaying the set |
| 2026-09-26 | [intern-decision-0.8b](https://github.com/smg-project/bellwether/tree/main/fixtures/intern-decision-0.8b) | internlm/Intern-Decision-0.8B | Intern-Decision-2B | `qwen3`, tagged calls | 461,722 | replaying the set |
| 2026-09-26 | [intern-decision-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/intern-decision-4b) | internlm/Intern-Decision-4B |  | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-09-24 | [huatuogpt-3-27b](https://github.com/smg-project/bellwether/tree/main/fixtures/huatuogpt-3-27b) | FreedomIntelligence/HuatuoGPT-3-27B |  | `qwen3`, tagged calls | 474,563 | replaying the set |
| 2026-09-23 | [midashenglm-spatial](https://github.com/smg-project/bellwether/tree/main/fixtures/midashenglm-spatial) | mispeech/midashenglm-spatial |  | `plain` | 5 | replaying the set |
| 2026-09-21 | [mimo-v2.6-distill-qwen-9b](https://github.com/smg-project/bellwether/tree/main/fixtures/mimo-v2.6-distill-qwen-9b) | XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B |  | `qwen3`, tagged calls, the value between the tags | 589,298 | replaying the set |
| 2026-09-21 | [mimo-v2.6-flash-rl](https://github.com/smg-project/bellwether/tree/main/fixtures/mimo-v2.6-flash-rl) | XiaomiMiMo/MiMo-V2.6-Flash-RL |  | `qwen3`, tagged calls, the value between the tags | 589,298 | replaying the set |
| 2026-09-21 | [mimo-v2.6-pro-rl](https://github.com/smg-project/bellwether/tree/main/fixtures/mimo-v2.6-pro-rl) | XiaomiMiMo/MiMo-V2.6-Pro-RL | MiMo-V2.6-Flash-MOPD, MiMo-V2.6-Pro-MOPD | `qwen3`, tagged calls, the value between the tags | 589,298 | replaying the set |
| 2026-09-20 | [mellum2.1-12b-a2.5b-thinking](https://github.com/smg-project/bellwether/tree/main/fixtures/mellum2.1-12b-a2.5b-thinking) | JetBrains/Mellum2.1-12B-A2.5B-Thinking |  | `qwen3` | 589,647 | replaying the set |
| 2026-09-20 | [qwen-image-2.1-pe-i2i](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen-image-2.1-pe-i2i) | Qwen/Qwen-Image-2.1-PE-I2I |  | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-09-20 | [qwen-image-2.1-pe-t2i](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen-image-2.1-pe-t2i) | Qwen/Qwen-Image-2.1-PE-T2I |  | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-09-20 | [step-5-preview](https://github.com/smg-project/bellwether/tree/main/fixtures/step-5-preview) | stepfun-ai/Step-5-Preview | Step-5-Preview-NVFP4, Step-5-Preview-BF16 | `step5` | 32 | replaying the set |
| 2026-09-17 | [huatuogpt-3-9b](https://github.com/smg-project/bellwether/tree/main/fixtures/huatuogpt-3-9b) | FreedomIntelligence/HuatuoGPT-3-9B |  | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-09-17 | [huatuogpt-3-grader-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/huatuogpt-3-grader-8b) | FreedomIntelligence/HuatuoGPT-3-Grader-8B |  | `qwen3` | 541,389 | replaying the set |
| 2026-09-17 | [nvidia-nemotronlabs-ai-for-media-sports-basketball](https://github.com/smg-project/bellwether/tree/main/fixtures/nvidia-nemotronlabs-ai-for-media-sports-basketball) | nvidia/NVIDIA-NemotronLabs-AI-for-Media-Sports-Basketball |  | `qwen3`, tagged calls | 11 | replaying the set |
| 2026-09-14 | [qwen3.8-27b-w4a16-autoround-rtx3090](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3.8-27b-w4a16-autoround-rtx3090) | grevinden/qwen3.8-27b-w4a16-autoround-rtx3090 |  | `qwen3`, tagged calls | 28 | replaying the set |
| 2026-09-11 | [atria-dawn-preview](https://github.com/smg-project/bellwether/tree/main/fixtures/atria-dawn-preview) | internlm/Atria-Dawn-Preview | Atria-Dawn-Preview-Ascend-w8a8 | `glm` | 503,273 | replaying the set |
| 2026-09-10 | [deepseek-v4.1-flash](https://github.com/smg-project/bellwether/tree/main/fixtures/deepseek-v4.1-flash) | deepseek-ai/DeepSeek-V4.1-Flash | DeepSeek-V4.1-Flash-1017, DeepSeek-V4.1-Flash-1214, nvidia/DeepSeek-V4.1-Flash-1017-NVFP4, nvidia/DeepSeek-V4.1-Flash-NVFP4 | `deepseek_v4.1` | 589,671 | ready |
| 2026-09-08 | [lfm3-audio-2b](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm3-audio-2b) | LiquidAI/LFM3-Audio-2B |  | `qwen3`, tagged calls | 23 | replaying the set |
| 2026-09-08 | [ling-3.0-flash-vl-fp4](https://github.com/smg-project/bellwether/tree/main/fixtures/ling-3.0-flash-vl-fp4) | inclusionAI/Ling-3.0-flash-VL-fp4 |  | `ling` | 589,298 | replaying the set |
| 2026-09-08 | [qwen3-8b-djinnsdf-dolci](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-8b-djinnsdf-dolci) | EleutherAI/qwen3-8b-djinnsdf-dolci |  | `qwen3` | 583,086 | replaying the set |
| 2026-09-07 | [justrl-ii-base-model](https://github.com/smg-project/bellwether/tree/main/fixtures/justrl-ii-base-model) | openbmb/JustRL-II-base-model |  | `minicpm5` | 589,265 | replaying the set |
| 2026-09-06 | [minicpm5-2b](https://github.com/smg-project/bellwether/tree/main/fixtures/minicpm5-2b) | openbmb/MiniCPM5-2B |  | `minicpm5` | 589,289 | replaying the set |
| 2026-09-06 | [moss-vl-realtime-sglang](https://github.com/smg-project/bellwether/tree/main/fixtures/moss-vl-realtime-sglang) | OpenMOSS-Team/MOSS-VL-Realtime-SGLANG |  | `qwen2.5` | 576,772 | replaying the set |
| 2026-09-03 | [ling-3.0-flash-fin](https://github.com/smg-project/bellwether/tree/main/fixtures/ling-3.0-flash-fin) | inclusionAI/Ling-3.0-flash-Fin |  | `ling` | 589,298 | replaying the set |
| 2026-09-03 | [recon2reason-reasoning-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/recon2reason-reasoning-4b) | BAAI/Recon2Reason-Reasoning-4B |  | `qwen3` | 576,772 | replaying the set |
| 2026-09-01 | [k2-horizon-36b](https://github.com/smg-project/bellwether/tree/main/fixtures/k2-horizon-36b) | IFM/K2-Horizon-36B | K2-Horizon-32B, K2-Horizon-375B-A23B | `k2_horizon` | 12,815 | replaying the set |
| 2026-09-01 | [k2-horizon-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/k2-horizon-7b) | IFM/K2-Horizon-7B | K2-Horizon-3.7B | `k2_horizon` | 1,908 | replaying the set |
| 2026-09-01 | [nvidia-nemotronlabs-ai-for-media-sports-tennis](https://github.com/smg-project/bellwether/tree/main/fixtures/nvidia-nemotronlabs-ai-for-media-sports-tennis) | nvidia/NVIDIA-NemotronLabs-AI-for-Media-Sports-Tennis |  | `qwen3`, tagged calls | 12,820 | replaying the set |
| 2026-08-27 | [contextpilot-14b](https://github.com/smg-project/bellwether/tree/main/fixtures/contextpilot-14b) | tencent/ContextPilot-14B | ByteDance-Seed/cudaLLM-8B, FreedomIntelligence/HuatuoGPT-3-32B, nvidia/Nemotron-Terminal-14B, nvidia/Nemotron-Terminal-32B, nvidia/Nemotron-Terminal-8B, OpenMOSS-Team/Qwen3-32B-ABC, ContextPilot-8B | `qwen3` | 583,086 | replaying the set |
| 2026-08-27 | [hy4-preview](https://github.com/smg-project/bellwether/tree/main/fixtures/hy4-preview) | tencent/Hy4-preview |  | `hy4` | 589,314 | replaying the set |
| 2026-08-27 | [minicpm5-2b-base](https://github.com/smg-project/bellwether/tree/main/fixtures/minicpm5-2b-base) | openbmb/MiniCPM5-2B-Base |  | `minicpm5` | 589,277 | replaying the set |
| 2026-08-27 | [minicpm5-2b-sft](https://github.com/smg-project/bellwether/tree/main/fixtures/minicpm5-2b-sft) | openbmb/MiniCPM5-2B-SFT | MiniCPM5-2B-Midtrain | `minicpm5` | 589,277 | replaying the set |
| 2026-08-27 | [qwen-drive-1.0-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen-drive-1.0-4b) | Qwen/Qwen-Drive-1.0-4B |  | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-08-26 | [ui-venus-2-9b](https://github.com/smg-project/bellwether/tree/main/fixtures/ui-venus-2-9b) | inclusionAI/UI-Venus-2-9B |  | `qwen3`, tagged calls | 12,819 | replaying the set |
| 2026-08-25 | [glm-5.3](https://github.com/smg-project/bellwether/tree/main/fixtures/glm-5.3) | zai-org/GLM-5.3 | GLM-5.3-BF16 | `glm` | 503,275 | replaying the set |
| 2026-08-25 | [glm-5.3-flash](https://github.com/smg-project/bellwether/tree/main/fixtures/glm-5.3-flash) | zai-org/GLM-5.3-Flash | GLM-5.3-Flash-BF16 | `glm` | 503,287 | replaying the set |
| 2026-08-24 | [qwen3.8-flash-next](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3.8-flash-next) | Qwen/Qwen3.8-Flash-Next | autotrust/Qwen3.8-Flash-Next-E384-FP4-Local, nvidia/Qwen3.8-Flash-Next-FP4-Local | `qwen3`, tagged calls | 474,563 | replaying the set |
| 2026-08-14 | [mathform-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/mathform-8b) | openbmb/MathForm-8B |  | `qwen3` | 583,086 | replaying the set |
| 2026-08-14 | [ui-mate-9b](https://github.com/smg-project/bellwether/tree/main/fixtures/ui-mate-9b) | tencent/UI-Mate-9B |  | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-08-11 | [lfm2.5-vl-3b](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2.5-vl-3b) | LiquidAI/LFM2.5-VL-3B |  | `lfm2.5` | 589,657 | replaying the set |
| 2026-08-10 | [ling-3.0-tiny](https://github.com/smg-project/bellwether/tree/main/fixtures/ling-3.0-tiny) | inclusionAI/Ling-3.0-tiny |  | `ling` | 589,298 | replaying the set |
| 2026-08-09 | [dots3-note-prev](https://github.com/smg-project/bellwether/tree/main/fixtures/dots3-note-prev) | dots-studio/dots3-note-prev |  | `dots3` | 589,311 | replaying the set |
| 2026-08-09 | [muse-glimmer-30b](https://github.com/smg-project/bellwether/tree/main/fixtures/muse-glimmer-30b) | meta-models/Muse-Glimmer-30B |  | `muse_spark` | 494,683 | replaying the set |
| 2026-08-08 | [qwen3.8-2.4t-a95b](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3.8-2.4t-a95b) | Qwen/Qwen3.8-2.4T-A95B |  | `qwen3`, tagged calls | 474,553 | replaying the set |
| 2026-08-05 | [qwen3.8-27b](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3.8-27b) | Qwen/Qwen3.8-27B | JetBrains/Qwen3.8-3.6-27B-blend | `qwen3`, tagged calls | 474,563 | replaying the set |
| 2026-08-04 | [pi-mem-35b-a3b](https://github.com/smg-project/bellwether/tree/main/fixtures/pi-mem-35b-a3b) | JetLM/PI-Mem-35B-A3B |  | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-08-02 | [ling-3.0-flash](https://github.com/smg-project/bellwether/tree/main/fixtures/ling-3.0-flash) | inclusionAI/Ling-3.0-flash | Ling-3.0-flash-fp4, Ling-3.0-flash-Sante | `ling` | 589,298 | replaying the set |
| 2026-08-01 | [lfm2.5-2.6b-base](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2.5-2.6b-base) | LiquidAI/LFM2.5-2.6B-Base |  | `lfm2.5_single_quoted` | 576,784 | replaying the set |
| 2026-08-01 | [nvidia-nemotron-3.5-lightning-30b-a3b-bf16](https://github.com/smg-project/bellwether/tree/main/fixtures/nvidia-nemotron-3.5-lightning-30b-a3b-bf16) | nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 |  | `qwen3`, tagged calls | 12,829 | replaying the set |
| 2026-07-31 | [deepseek-v4-flash-0731](https://github.com/smg-project/bellwether/tree/main/fixtures/deepseek-v4-flash-0731) | deepseek-ai/DeepSeek-V4-Flash-0731 |  | `deepseek_v4` | — | awaiting fixtures |
| 2026-07-29 | [k-exaone-2.0-750b-a37b](https://github.com/smg-project/bellwether/tree/main/fixtures/k-exaone-2.0-750b-a37b) | LGAI-EXAONE/K-EXAONE-2.0-750B-A37B | K-EXAONE-2.0-750B-A37B-DSpark | `qwen3`, tagged calls | 503,273 | replaying the set |
| 2026-07-28 | [lfm2.5-2.6b](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2.5-2.6b) | LiquidAI/LFM2.5-2.6B |  | `lfm2.5` | 12,885 | replaying the set |
| 2026-07-24 | [kanana-2-3b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/kanana-2-3b-instruct) | kakaocorp/kanana-2-3b-instruct |  | `qwen3`, tagged calls | 461,740 | replaying the set |
| 2026-07-23 | [arex-base](https://github.com/smg-project/bellwether/tree/main/fixtures/arex-base) | BAAI/AREX-Base |  | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-07-23 | [arex-turbo](https://github.com/smg-project/bellwether/tree/main/fixtures/arex-turbo) | BAAI/AREX-Turbo |  | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-07-21 | [nanbeige4.2-3b](https://github.com/smg-project/bellwether/tree/main/fixtures/nanbeige4.2-3b) | Nanbeige/Nanbeige4.2-3B |  | `qwen3`, tagged calls | 589,310 | replaying the set |
| 2026-07-17 | [fara1.5-27b](https://github.com/smg-project/bellwether/tree/main/fixtures/fara1.5-27b) | microsoft/Fara1.5-27B |  | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-07-14 | [inkling](https://github.com/smg-project/bellwether/tree/main/fixtures/inkling) | thinkingmachines/Inkling | Inkling-Small, Inkling-NVFP4 | `inkling` | 589,679 | replaying the set |
| 2026-07-14 | [moss-vl-realtime](https://github.com/smg-project/bellwether/tree/main/fixtures/moss-vl-realtime) | OpenMOSS-Team/MOSS-VL-Realtime | MOSS-VL-Base-0408, MOSS-VL-Base-0708, MOSS-VL-Instruct-0408, MOSS-VL-Instruct-0708 | `qwen2.5` | 576,772 | replaying the set |
| 2026-07-13 | [laguna-s-2.1](https://github.com/smg-project/bellwether/tree/main/fixtures/laguna-s-2.1) | poolside/Laguna-S-2.1 |  | `glm` | 589,298 | replaying the set |
| 2026-07-10 | [singguard-nsfa-0.8b](https://github.com/smg-project/bellwether/tree/main/fixtures/singguard-nsfa-0.8b) | inclusionAI/SingGuard-NSFA-0.8B | SingGuard-NSFA-2B | `qwen3`, tagged calls | 461,722 | replaying the set |
| 2026-07-10 | [singguard-nsfa-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/singguard-nsfa-4b) | inclusionAI/SingGuard-NSFA-4B | SingGuard-NSFA-9B | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-07-09 | [cosmos3-edge-policy-droid](https://github.com/smg-project/bellwether/tree/main/fixtures/cosmos3-edge-policy-droid) | nvidia/Cosmos3-Edge-Policy-DROID |  | `qwen3`, tagged calls | 12,829 | replaying the set |
| 2026-07-08 | [lighton-rerank-lw-2b](https://github.com/smg-project/bellwether/tree/main/fixtures/lighton-rerank-lw-2b) | lightonai/LightOn-rerank-LW-2B | LightOn-rerank-LW-0.8B | `qwen3`, tagged calls | 461,722 | replaying the set |
| 2026-07-08 | [lighton-rerank-lw-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/lighton-rerank-lw-4b) | lightonai/LightOn-rerank-LW-4B |  | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-07-08 | [lighton-rerank-pw-2b](https://github.com/smg-project/bellwether/tree/main/fixtures/lighton-rerank-pw-2b) | lightonai/LightOn-rerank-PW-2B | LightOn-rerank-PW-0.8B | `qwen3`, tagged calls | 461,722 | replaying the set |
| 2026-07-08 | [lighton-rerank-pw-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/lighton-rerank-pw-4b) | lightonai/LightOn-rerank-PW-4B |  | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-07-02 | [harc-llama-3.1-8b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/harc-llama-3.1-8b-instruct) | microsoft/HARC-Llama-3.1-8B-Instruct |  | `json` | 458,185 | replaying the set |
| 2026-07-02 | [harc-qwen2.5-7b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/harc-qwen2.5-7b-instruct) | microsoft/HARC-Qwen2.5-7B-Instruct |  | `qwen2.5` | 576,772 | replaying the set |
| 2026-07-02 | [scijudge-30b-2605](https://github.com/smg-project/bellwether/tree/main/fixtures/scijudge-30b-2605) | OpenMOSS-Team/SciJudge-30B-2605 |  | `qwen2.5` | 576,772 | replaying the set |
| 2026-07-01 | [cosmos3-edge](https://github.com/smg-project/bellwether/tree/main/fixtures/cosmos3-edge) | nvidia/Cosmos3-Edge |  | `qwen3`, tagged calls | 12,829 | replaying the set |
| 2026-07-01 | [setox-qwen2.5-3b](https://github.com/smg-project/bellwether/tree/main/fixtures/setox-qwen2.5-3b) | thu-coai/SeTox-Qwen2.5-3B | SeTox-Qwen2.5-7B | `qwen2.5` | 576,772 | replaying the set |
| 2026-06-24 | [lfm2.5-230m](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2.5-230m) | LiquidAI/LFM2.5-230M |  | `lfm2.5_single_quoted` | 589,673 | replaying the set |
| 2026-06-24 | [nvidia-nemotron-labs-3-puzzle-75b-a9b-bf16](https://github.com/smg-project/bellwether/tree/main/fixtures/nvidia-nemotron-labs-3-puzzle-75b-a9b-bf16) | nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-BF16 |  | `qwen3`, tagged calls | 12,829 | replaying the set |
| 2026-06-24 | [singguard-0.8b](https://github.com/smg-project/bellwether/tree/main/fixtures/singguard-0.8b) | inclusionAI/SingGuard-0.8b |  | `qwen3`, tagged calls | 461,722 | replaying the set |
| 2026-06-22 | [qwen-agentworld-35b-a3b](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen-agentworld-35b-a3b) | Qwen/Qwen-AgentWorld-35B-A3B |  | `qwen3`, tagged calls | 474,575 | replaying the set |
| 2026-06-21 | [tmax-27b](https://github.com/smg-project/bellwether/tree/main/fixtures/tmax-27b) | allenai/tmax-27b |  | `qwen3`, tagged calls | 474,563 | replaying the set |
| 2026-06-20 | [laguna-xs-2.1](https://github.com/smg-project/bellwether/tree/main/fixtures/laguna-xs-2.1) | poolside/Laguna-XS-2.1 |  | `glm` | 576,475 | replaying the set |
| 2026-06-17 | [tmax-2b](https://github.com/smg-project/bellwether/tree/main/fixtures/tmax-2b) | allenai/tmax-2b |  | `qwen3`, tagged calls | 461,722 | replaying the set |
| 2026-06-17 | [tmax-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/tmax-4b) | allenai/tmax-4b |  | `qwen3`, tagged calls | 12,819 | replaying the set |
| 2026-06-17 | [tmax-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/tmax-8b) | allenai/tmax-8b |  | `qwen3` | 589,647 | replaying the set |
| 2026-06-17 | [tmax-9b](https://github.com/smg-project/bellwether/tree/main/fixtures/tmax-9b) | allenai/tmax-9b | qwen35-9b-cli-gym, qwen35-9b-endless, qwen35-9b-openthoughts, qwen35-9b-swesmith, qwen35-9b-termigen, qwen35-9b-terminaltraj | `qwen3`, tagged calls | 12,819 | replaying the set |
| 2026-06-17 | [tmax-sft-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/tmax-sft-8b) | allenai/tmax-sft-8b |  | `qwen3` | 589,647 | replaying the set |
| 2026-06-16 | [glm-5.2](https://github.com/smg-project/bellwether/tree/main/fixtures/glm-5.2) | zai-org/GLM-5.2 |  | `glm` | 492,391 | replaying the set |
| 2026-06-16 | [granite-4.0-h-3b-ar](https://github.com/smg-project/bellwether/tree/main/fixtures/granite-4.0-h-3b-ar) | ibm-research/granite-4.0-h-3b-ar |  | `qwen2.5` | 576,772 | replaying the set |
| 2026-06-16 | [lfm2.5-230m-base](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2.5-230m-base) | LiquidAI/LFM2.5-230M-Base |  | `lfm2.5_single_quoted` | 576,784 | replaying the set |
| 2026-06-15 | [laguna-m.1](https://github.com/smg-project/bellwether/tree/main/fixtures/laguna-m.1) | poolside/Laguna-M.1 |  | `glm4` | 490,452 | replaying the set |
| 2026-06-13 | [kimi-k3](https://github.com/smg-project/bellwether/tree/main/fixtures/kimi-k3) | moonshotai/Kimi-K3 | Kimi-K3.1-Pro, nvidia/Kimi-K3.1-Pro-NVFP4 | `kimi_k3` | 54,430 | ready |
| 2026-06-12 | [vista-9b](https://github.com/smg-project/bellwether/tree/main/fixtures/vista-9b) | inclusionAI/VISTA-9B | VISTA-4B | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-06-11 | [kimi-k2.7-code](https://github.com/smg-project/bellwether/tree/main/fixtures/kimi-k2.7-code) | moonshotai/Kimi-K2.7-Code |  | `kimi_k2` | 28 | replaying the set |
| 2026-06-08 | [privasis-cleaner-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/privasis-cleaner-4b) | nvidia/Privasis-Cleaner-4B | Privasis-Cleaner-0.6B | `qwen3` | 583,086 | replaying the set |
| 2026-06-05 | [north-mini-code-1.0](https://github.com/smg-project/bellwether/tree/main/fixtures/north-mini-code-1.0) | CohereLabs/North-Mini-Code-1.0 |  | `command` | 11,885 | replaying the set |
| 2026-06-03 | [nvidia-nemotron-3-ultra-550b-a55b-bf16](https://github.com/smg-project/bellwether/tree/main/fixtures/nvidia-nemotron-3-ultra-550b-a55b-bf16) | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | Nemotron-3-Labs-Ultra-Math-RL, NVIDIA-Nemotron-Labs-Teacher-Chat, NVIDIA-Nemotron-Labs-Teacher-Competition-Coding, NVIDIA-Nemotron-Labs-Teacher-General-Reasoning, NVIDIA-Nemotron-Labs-Teacher-Instruction-Following, NVIDIA-Nemotron-Labs-Teacher-STEM | `qwen3`, tagged calls | 12,829 | replaying the set |
| 2026-06-02 | [minimax-m3](https://github.com/smg-project/bellwether/tree/main/fixtures/minimax-m3) | MiniMaxAI/MiniMax-M3 | MiniMax-M3.1-Flash | `minimax_m3` | 589,314 | replaying the set |
| 2026-06-02 | [taskmem](https://github.com/smg-project/bellwether/tree/main/fixtures/taskmem) | ByteDance-Seed/TaskMem |  | `qwen3` | 554,276 | replaying the set |
| 2026-05-28 | [lfm2.5-8b-a1b](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2.5-8b-a1b) | LiquidAI/LFM2.5-8B-A1B |  | `lfm2.5_single_quoted` | 589,669 | replaying the set |
| 2026-05-28 | [lfm2.5-8b-a1b-base](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2.5-8b-a1b-base) | LiquidAI/LFM2.5-8B-A1B-Base |  | `lfm2.5_single_quoted` | 576,780 | replaying the set |
| 2026-05-26 | [lfm2.5-1.2b-jp-202606](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2.5-1.2b-jp-202606) | LiquidAI/LFM2.5-1.2B-JP-202606 |  | `lfm2.5` | 328,662 | replaying the set |
| 2026-05-26 | [lfm2.5-vl-1.6b-extract](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2.5-vl-1.6b-extract) | LiquidAI/LFM2.5-VL-1.6B-Extract |  | `lfm2.5` | 328,662 | replaying the set |
| 2026-05-26 | [lfm2.5-vl-450m-extract](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2.5-vl-450m-extract) | LiquidAI/LFM2.5-VL-450M-Extract |  | `lfm2.5_quoted` | 576,772 | replaying the set |
| 2026-05-26 | [mellum2-12b-a2.5b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/mellum2-12b-a2.5b-instruct) | JetBrains/Mellum2-12B-A2.5B-Instruct | Mellum2-12B-A2.5B-Instruct-SFT | `qwen2.5` | 576,772 | replaying the set |
| 2026-05-26 | [mellum2-12b-a2.5b-thinking](https://github.com/smg-project/bellwether/tree/main/fixtures/mellum2-12b-a2.5b-thinking) | JetBrains/Mellum2-12B-A2.5B-Thinking | Mellum2-12B-A2.5B-Thinking-SFT | `qwen3` | 583,086 | replaying the set |
| 2026-05-25 | [lfm2-2.6b-longevity](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2-2.6b-longevity) | LiquidAI/LFM2-2.6B-Longevity | LFM2-1.2B-Longevity | `lfm2.5` | 328,662 | replaying the set |
| 2026-05-25 | [singguard-2b](https://github.com/smg-project/bellwether/tree/main/fixtures/singguard-2b) | inclusionAI/SingGuard-2b | SingGuard-8b | `qwen2.5` | 439,594 | replaying the set |
| 2026-05-25 | [singguard-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/singguard-4b) | inclusionAI/SingGuard-4b |  | `qwen2.5` | 439,594 | replaying the set |
| 2026-05-22 | [caprl-video-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/caprl-video-4b) | internlm/CapRL-Video-4B | inclusionAI/ArmorOCR | `qwen3` | 576,772 | replaying the set |
| 2026-05-21 | [minicpm5-1b](https://github.com/smg-project/bellwether/tree/main/fixtures/minicpm5-1b) | openbmb/MiniCPM5-1B |  | `minicpm5` | 589,268 | replaying the set |
| 2026-05-21 | [minicpm5-1b-base](https://github.com/smg-project/bellwether/tree/main/fixtures/minicpm5-1b-base) | openbmb/MiniCPM5-1B-Base |  | `minicpm5` | 589,265 | replaying the set |
| 2026-05-21 | [minicpm5-1b-sft](https://github.com/smg-project/bellwether/tree/main/fixtures/minicpm5-1b-sft) | openbmb/MiniCPM5-1B-SFT |  | `minicpm5` | 589,265 | replaying the set |
| 2026-05-21 | [qwen-image-bench](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen-image-bench) | Qwen/Qwen-Image-Bench | tencent/UI-Mate-27B, tencent/UI-Mate-democua-27B | `qwen3`, tagged calls | 474,563 | replaying the set |
| 2026-05-18 | [bitcpm-cann-3b-unquantized](https://github.com/smg-project/bellwether/tree/main/fixtures/bitcpm-cann-3b-unquantized) | openbmb/BitCPM-CANN-3B-unquantized | BitCPM-CANN-1B, BitCPM-CANN-1B-unquantized, BitCPM-CANN-3B | `plain` | 328,662 | replaying the set |
| 2026-05-18 | [ernie-image-aes](https://github.com/smg-project/bellwether/tree/main/fixtures/ernie-image-aes) | baidu/ERNIE-Image-Aes |  | `qwen2.5` | 576,772 | replaying the set |
| 2026-05-15 | [sepsisagent-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/sepsisagent-4b) | FreedomIntelligence/SepsisAgent-4B |  | `qwen2.5` | 576,772 | replaying the set |
| 2026-05-14 | [ring-2.6-1t](https://github.com/smg-project/bellwether/tree/main/fixtures/ring-2.6-1t) | inclusionAI/Ring-2.6-1T |  | `ling` | 589,298 | replaying the set |
| 2026-05-12 | [fara1.5-9b](https://github.com/smg-project/bellwether/tree/main/fixtures/fara1.5-9b) | microsoft/Fara1.5-9B | Fara1.5-4B | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-05-12 | [magenticbrain](https://github.com/smg-project/bellwether/tree/main/fixtures/magenticbrain) | microsoft/MagenticBrain |  | `qwen3` | 583,086 | replaying the set |
| 2026-05-11 | [hy-mt2-30b-a3b](https://github.com/smg-project/bellwether/tree/main/fixtures/hy-mt2-30b-a3b) | tencent/Hy-MT2-30B-A3B |  | `hy_v3` | 569,901 | replaying the set |
| 2026-05-08 | [marco-deepresearch-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/marco-deepresearch-8b) | ATH-MaaS/Marco-DeepResearch-8B |  | `qwen3` | 583,086 | replaying the set |
| 2026-05-08 | [minicpm-v-4.6-thinking](https://github.com/smg-project/bellwether/tree/main/fixtures/minicpm-v-4.6-thinking) | openbmb/MiniCPM-V-4.6-Thinking |  | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-05-08 | [tiny-qwen35-1.8b-a0.8b](https://github.com/smg-project/bellwether/tree/main/fixtures/tiny-qwen35-1.8b-a0.8b) | imdatta0/tiny_qwen35_1.8B_A0.8B |  | `qwen3`, tagged calls | 474,563 | replaying the set |
| 2026-05-05 | [zaya1-74b-preview](https://github.com/smg-project/bellwether/tree/main/fixtures/zaya1-74b-preview) | Zyphra/ZAYA1-74B-preview | ZAYA1-74B-preview-legacy | `zaya` | 503,256 | replaying the set |
| 2026-05-04 | [zaya1-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/zaya1-8b) | Zyphra/ZAYA1-8B | ZAYA1-8B-legacy | `zaya` | 503,256 | replaying the set |
| 2026-05-01 | [apertus-v1.1-4b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/apertus-v1.1-4b-instruct) | swiss-ai/Apertus-v1.1-4B-Instruct | Apertus-v1.1-0.5B-Instruct, Apertus-v1.1-1.5B-Instruct | — | 184,972 | pending |
| 2026-04-29 | [gemma-4-e2b-it-qat-q4-0-unquantized](https://github.com/smg-project/bellwether/tree/main/fixtures/gemma-4-e2b-it-qat-q4-0-unquantized) | google/gemma-4-E2B-it-qat-q4_0-unquantized | gemma-4-E4B-it-qat-q4_0-unquantized | `gemma4` | 478,241 | replaying the set |
| 2026-04-29 | [ling-2.6-1t](https://github.com/smg-project/bellwether/tree/main/fixtures/ling-2.6-1t) | inclusionAI/Ling-2.6-1T | Ling-2.5-1T | `qwen3` | 589,657 | replaying the set |
| 2026-04-29 | [scicore-mol](https://github.com/smg-project/bellwether/tree/main/fixtures/scicore-mol) | openbmb/SciCore-Mol |  | `qwen3` | 583,086 | replaying the set |
| 2026-04-28 | [ling-2.6-flash](https://github.com/smg-project/bellwether/tree/main/fixtures/ling-2.6-flash) | inclusionAI/Ling-2.6-flash | Ling-2.6-flash-base | `qwen3` | 589,657 | replaying the set |
| 2026-04-27 | [mimo-v2.5](https://github.com/smg-project/bellwether/tree/main/fixtures/mimo-v2.5) | XiaomiMiMo/MiMo-V2.5 | MiMo-V2.5-Base | `qwen3`, tagged calls, the value between the tags | 589,290 | replaying the set |
| 2026-04-27 | [mimo-v2.5-pro-base](https://github.com/smg-project/bellwether/tree/main/fixtures/mimo-v2.5-pro-base) | XiaomiMiMo/MiMo-V2.5-Pro-Base |  | `qwen3`, tagged calls, the value between the tags | 589,278 | replaying the set |
| 2026-04-23 | [laguna-xs.2](https://github.com/smg-project/bellwether/tree/main/fixtures/laguna-xs.2) | poolside/Laguna-XS.2 |  | `glm4` | 490,460 | replaying the set |
| 2026-04-22 | [deepseek-v4-flash](https://github.com/smg-project/bellwether/tree/main/fixtures/deepseek-v4-flash) | deepseek-ai/DeepSeek-V4-Flash | DeepSeek-V4-Pro | `deepseek_v4` | 28 | replaying the set |
| 2026-04-21 | [dr-venus-4b-rl](https://github.com/smg-project/bellwether/tree/main/fixtures/dr-venus-4b-rl) | inclusionAI/DR-Venus-4B-RL |  | `qwen3` | 554,276 | replaying the set |
| 2026-04-21 | [dr-venus-4b-sft](https://github.com/smg-project/bellwether/tree/main/fixtures/dr-venus-4b-sft) | inclusionAI/DR-Venus-4B-SFT |  | `qwen3` | 554,276 | replaying the set |
| 2026-04-21 | [qwen3.6-27b](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3.6-27b) | Qwen/Qwen3.6-27B |  | `qwen3`, tagged calls | 474,563 | replaying the set |
| 2026-04-19 | [bar-2x7b-base](https://github.com/smg-project/bellwether/tree/main/fixtures/bar-2x7b-base) | allenai/BAR-2x7B-Base |  | `plain` | 328,662 | replaying the set |
| 2026-04-19 | [bar-2x7b-code](https://github.com/smg-project/bellwether/tree/main/fixtures/bar-2x7b-code) | allenai/BAR-2x7B-Code | BAR-2x7B-Code-SFT, BAR-2x7B-Safety, BAR-2x7B-Tool-Use, BAR-5x7B | — | 328,662 | pending |
| 2026-04-19 | [bar-2x7b-math](https://github.com/smg-project/bellwether/tree/main/fixtures/bar-2x7b-math) | allenai/BAR-2x7B-Math | BAR-2x7B-Math-SFT | — | 328,662 | pending |
| 2026-04-19 | [bar-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/bar-7b) | allenai/BAR-7B |  | — | 328,662 | pending |
| 2026-04-16 | [granite-guardian-4.1-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/granite-guardian-4.1-8b) | ibm-granite/granite-guardian-4.1-8b |  | `qwen2.5` | 576,772 | replaying the set |
| 2026-04-16 | [granite-speech-4.1-2b-plus](https://github.com/smg-project/bellwether/tree/main/fixtures/granite-speech-4.1-2b-plus) | ibm-granite/granite-speech-4.1-2b-plus |  | `qwen2.5` | 576,772 | replaying the set |
| 2026-04-16 | [granite-vision-4.1-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/granite-vision-4.1-4b) | ibm-granite/granite-vision-4.1-4b |  | `qwen2.5` | 576,772 | replaying the set |
| 2026-04-15 | [qwen3.6-35b-a3b](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3.6-35b-a3b) | Qwen/Qwen3.6-35B-A3B |  | `qwen3`, tagged calls | 474,563 | replaying the set |
| 2026-04-14 | [kimi-k2.6](https://github.com/smg-project/bellwether/tree/main/fixtures/kimi-k2.6) | moonshotai/Kimi-K2.6 |  | `kimi_k2` | 24 | replaying the set |
| 2026-04-13 | [minicpm-v-4.6](https://github.com/smg-project/bellwether/tree/main/fixtures/minicpm-v-4.6) | openbmb/MiniCPM-V-4.6 |  | `qwen3`, tagged calls | 461,722 | replaying the set |
| 2026-04-09 | [minimax-m2.7](https://github.com/smg-project/bellwether/tree/main/fixtures/minimax-m2.7) | MiniMaxAI/MiniMax-M2.7 |  | `minimax_m2` | 12,829 | replaying the set |
| 2026-04-08 | [lfm2.5-vl-450m](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2.5-vl-450m) | LiquidAI/LFM2.5-VL-450M |  | `lfm2.5_quoted` | 576,774 | replaying the set |
| 2026-04-08 | [marco-mini-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/marco-mini-instruct) | ATH-MaaS/Marco-Mini-Instruct | Marco-Mini-Base, Marco-Mini-Global-Base | `qwen2.5` | 576,772 | replaying the set |
| 2026-04-06 | [granite-4.1-3b](https://github.com/smg-project/bellwether/tree/main/fixtures/granite-4.1-3b) | ibm-granite/granite-4.1-3b | granite-4.1-30b | `qwen2.5` | 576,772 | replaying the set |
| 2026-04-04 | [exaone-4.5-33b](https://github.com/smg-project/bellwether/tree/main/fixtures/exaone-4.5-33b) | LGAI-EXAONE/EXAONE-4.5-33B |  | `qwen3` | 503,634 | replaying the set |
| 2026-04-03 | [glm-5.1](https://github.com/smg-project/bellwether/tree/main/fixtures/glm-5.1) | zai-org/GLM-5.1 |  | `glm` | 163,748 | replaying the set |
| 2026-04-03 | [marco-nano-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/marco-nano-instruct) | ATH-MaaS/Marco-Nano-Instruct | Marco-Nano-Base | `qwen2.5` | 576,772 | replaying the set |
| 2026-04-02 | [egm-4b-sft](https://github.com/smg-project/bellwether/tree/main/fixtures/egm-4b-sft) | nvidia/EGM-4B-SFT | EGM-8B-SFT | `qwen3` | 554,276 | replaying the set |
| 2026-04-01 | [nvidia-nemotron-labs-3-elastic-30b-a3b-bf16](https://github.com/smg-project/bellwether/tree/main/fixtures/nvidia-nemotron-labs-3-elastic-30b-a3b-bf16) | nvidia/NVIDIA-Nemotron-Labs-3-Elastic-30B-A3B-BF16 |  | `qwen3`, tagged calls | 12,829 | replaying the set |
| 2026-04-01 | [trinity-large-thinking](https://github.com/smg-project/bellwether/tree/main/fixtures/trinity-large-thinking) | arcee-ai/Trinity-Large-Thinking |  | `qwen3`, tagged calls | 12,819 | replaying the set |
| 2026-03-31 | [lfm2.5-350m](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2.5-350m) | LiquidAI/LFM2.5-350M |  | `lfm2.5` | 589,657 | replaying the set |
| 2026-03-31 | [lfm2.5-350m-base](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2.5-350m-base) | LiquidAI/LFM2.5-350M-Base |  | `lfm2.5` | 328,662 | replaying the set |
| 2026-03-31 | [mistral-medium-3.5-128b](https://github.com/smg-project/bellwether/tree/main/fixtures/mistral-medium-3.5-128b) | mistralai/Mistral-Medium-3.5-128B |  | `mistral_v13` | 583,079 | replaying the set |
| 2026-03-31 | [qwen3.5-0.8b-text-only](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3.5-0.8b-text-only) | codecho/Qwen3.5-0.8B-text-only |  | `qwen3`, tagged calls | 461,722 | replaying the set |
| 2026-03-31 | [qwen3.5-35b-a3b-text-only](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3.5-35b-a3b-text-only) | codecho/Qwen3.5-35B-A3B-text-only |  | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-03-30 | [ising-calibration-1-35b-a3b](https://github.com/smg-project/bellwether/tree/main/fixtures/ising-calibration-1-35b-a3b) | nvidia/Ising-Calibration-1-35B-A3B |  | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-03-23 | [qwen3-8b-fr](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-8b-fr) | lightonai/Qwen3-8B-FR | Qwen3-8B-DE, Qwen3-8B-DE-Pivot-EN, Qwen3-8B-DE-Swap, Qwen3-8B-EN, Qwen3-8B-ES, Qwen3-8B-ES-Pivot-EN, Qwen3-8B-ES-Swap, Qwen3-8B-FR-Pivot-EN, Qwen3-8B-FR-Swap, Qwen3-8B-SW, Qwen3-8B-SW-Pivot-EN, Qwen3-8B-SW-Swap, Qwen3-8B-ZH, Qwen3-8B-ZH-Pivot-EN, Qwen3-8B-ZH-Swap | `qwen3` | 554,276 | replaying the set |
| 2026-03-20 | [huatuogpt-3-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/huatuogpt-3-8b) | FreedomIntelligence/HuatuoGPT-3-8B |  | `qwen3` | 583,086 | replaying the set |
| 2026-03-19 | [dots.mocr](https://github.com/smg-project/bellwether/tree/main/fixtures/dots.mocr) | dots-studio/dots.mocr | dots.mocr-svg | `plain` | 328,662 | replaying the set |
| 2026-03-19 | [unirg-cxr](https://github.com/smg-project/bellwether/tree/main/fixtures/unirg-cxr) | microsoft/UniRG-CXR |  | `qwen3` | 576,772 | replaying the set |
| 2026-03-18 | [nemotron-cascade-2-30b-a3b](https://github.com/smg-project/bellwether/tree/main/fixtures/nemotron-cascade-2-30b-a3b) | nvidia/Nemotron-Cascade-2-30B-A3B |  | `qwen3`, tagged calls | 12,829 | replaying the set |
| 2026-03-16 | [scithinker-30b](https://github.com/smg-project/bellwether/tree/main/fixtures/scithinker-30b) | OpenMOSS-Team/SciThinker-30B |  | `qwen3` | 554,276 | replaying the set |
| 2026-03-16 | [scithinker-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/scithinker-4b) | OpenMOSS-Team/SciThinker-4B |  | `qwen3` | 554,276 | replaying the set |
| 2026-03-15 | [scijudge-30b](https://github.com/smg-project/bellwether/tree/main/fixtures/scijudge-30b) | OpenMOSS-Team/SciJudge-30B |  | `qwen2.5` | 576,772 | replaying the set |
| 2026-03-10 | [cosmos3-super](https://github.com/smg-project/bellwether/tree/main/fixtures/cosmos3-super) | nvidia/Cosmos3-Super | Cosmos3-Nano, Cosmos3-Nano-Policy-DROID, Cosmos3-Super-Image2Video, Cosmos3-Super-Image2Video-4Step, Cosmos3-Super-Text2Image, Cosmos3-Super-Text2Image-4Step | `qwen3` | 576,772 | replaying the set |
| 2026-03-10 | [nvidia-nemotron-3-super-120b-a12b-bf16](https://github.com/smg-project/bellwether/tree/main/fixtures/nvidia-nemotron-3-super-120b-a12b-bf16) | nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16 | Nemotron-3-Labs-Ultra-Math-SFT, NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 | `qwen3`, tagged calls | 12,829 | replaying the set |
| 2026-03-07 | [nvidia-nemotron-3-nano-4b-bf16](https://github.com/smg-project/bellwether/tree/main/fixtures/nvidia-nemotron-3-nano-4b-bf16) | nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 | h2oai/h2o-lightning-4b-nemotron-nano | `qwen3`, tagged calls | 12,829 | replaying the set |
| 2026-03-05 | [areal-tau2-telecom-sft-30b](https://github.com/smg-project/bellwether/tree/main/fixtures/areal-tau2-telecom-sft-30b) | inclusionAI/AReaL-tau2-telecom-sft-30B | AReaL-tau2-airline-sft-30B, AReaL-tau2-retail-sft-30B | `qwen3` | 554,276 | replaying the set |
| 2026-03-05 | [areal-tau2-telecom-user-sft-30b](https://github.com/smg-project/bellwether/tree/main/fixtures/areal-tau2-telecom-user-sft-30b) | inclusionAI/AReaL-tau2-telecom-user-sft-30B |  | `qwen3` | 583,086 | replaying the set |
| 2026-03-03 | [egm-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/egm-8b) | nvidia/EGM-8B | EGM-4B | `qwen3` | 554,276 | replaying the set |
| 2026-03-03 | [granite-4.0-3b-vision](https://github.com/smg-project/bellwether/tree/main/fixtures/granite-4.0-3b-vision) | ibm-granite/granite-4.0-3b-vision |  | `qwen2.5` | 576,772 | replaying the set |
| 2026-03-02 | [gemma-4-e4b-it](https://github.com/smg-project/bellwether/tree/main/fixtures/gemma-4-e4b-it) | google/gemma-4-E4B-it | gemma-4-E2B-it | `gemma4` | 478,255 | replaying the set |
| 2026-03-02 | [locateanything-3b](https://github.com/smg-project/bellwether/tree/main/fixtures/locateanything-3b) | nvidia/LocateAnything-3B |  | `qwen2.5` | 576,772 | replaying the set |
| 2026-03-01 | [areal-sea-235b-a22b](https://github.com/smg-project/bellwether/tree/main/fixtures/areal-sea-235b-a22b) | inclusionAI/AReaL-SEA-235B-A22B | AReaL-tau2-merge-sft-235B | `qwen3` | 554,276 | replaying the set |
| 2026-02-28 | [qwen3.5-2b](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3.5-2b) | Qwen/Qwen3.5-2B | ATH-MaaS/OvisOCR2, Qwen3.5-0.8B | `qwen3`, tagged calls | 461,722 | replaying the set |
| 2026-02-27 | [qwen3.5-9b](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3.5-9b) | Qwen/Qwen3.5-9B | microsoft/FrogNano-4B-2609, microsoft/UserRepGen-4B, Qwen3.5-4B | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-02-24 | [lfm2-24b-a2b](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2-24b-a2b) | LiquidAI/LFM2-24B-A2B |  | `lfm2.5` | 589,662 | replaying the set |
| 2026-02-24 | [qwen3.5-27b](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3.5-27b) | Qwen/Qwen3.5-27B |  | `qwen3`, tagged calls | 54,179 | ready |
| 2026-02-24 | [qwen3.5-35b-a3b](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3.5-35b-a3b) | Qwen/Qwen3.5-35B-A3B | Qwen3.5-122B-A10B, Qwen3.5-397B-A17B, xlangai/Qwen-CUA, xlangai/RoboFine-VLM-397B-A17B | `qwen3`, tagged calls | 474,543 | replaying the set |
| 2026-02-20 | [olmo-hybrid-instruct-dpo-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/olmo-hybrid-instruct-dpo-7b) | allenai/Olmo-Hybrid-Instruct-DPO-7B |  | `olmo3` | 570,199 | replaying the set |
| 2026-02-19 | [olmo-hybrid-instruct-sft-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/olmo-hybrid-instruct-sft-7b) | allenai/Olmo-Hybrid-Instruct-SFT-7B |  | `olmo3` | 570,199 | replaying the set |
| 2026-02-13 | [webworld-32b](https://github.com/smg-project/bellwether/tree/main/fixtures/webworld-32b) | Qwen/WebWorld-32B | WebWorld-8B, WebWorld-14B | `qwen3` | 583,086 | replaying the set |
| 2026-02-12 | [minimax-m2.5](https://github.com/smg-project/bellwether/tree/main/fixtures/minimax-m2.5) | MiniMaxAI/MiniMax-M2.5 |  | `minimax_m2` | 12,821 | replaying the set |
| 2026-02-12 | [zwz-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/zwz-4b) | inclusionAI/ZwZ-4B | ZwZ-2B, ZwZ-8B | `qwen3` | 576,772 | replaying the set |
| 2026-02-11 | [glm-5](https://github.com/smg-project/bellwether/tree/main/fixtures/glm-5) | zai-org/GLM-5 |  | `glm` | 1,949 | replaying the set |
| 2026-02-10 | [nanbeige4.1-3b](https://github.com/smg-project/bellwether/tree/main/fixtures/nanbeige4.1-3b) | Nanbeige/Nanbeige4.1-3B |  | `qwen3` | 583,086 | replaying the set |
| 2026-02-09 | [astabrief-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/astabrief-8b) | allenai/AstaBrief_8B | AstaBrief_8B_SFT | `qwen3` | 583,086 | replaying the set |
| 2026-02-09 | [ui-venus-1.5-2b](https://github.com/smg-project/bellwether/tree/main/fixtures/ui-venus-1.5-2b) | inclusionAI/UI-Venus-1.5-2B | UI-Venus-1.5-8B | `qwen3` | 576,772 | replaying the set |
| 2026-02-04 | [himed-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/himed-8b) | FreedomIntelligence/HiMed-8B |  | `json` | 458,185 | replaying the set |
| 2026-02-03 | [x-reasoner-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/x-reasoner-7b) | microsoft/X-Reasoner-7B |  | `qwen2.5` | 576,772 | replaying the set |
| 2026-02-02 | [if-critic-14b](https://github.com/smg-project/bellwether/tree/main/fixtures/if-critic-14b) | thu-coai/IF-CRITIC-14B | IF-CRITIC-Checklist-Generator-14B, xlangai/AgentTrek-1.0-32B | `qwen2.5` | 576,772 | replaying the set |
| 2026-02-01 | [step-3.5-flash](https://github.com/smg-project/bellwether/tree/main/fixtures/step-3.5-flash) | stepfun-ai/Step-3.5-Flash |  | `qwen3`, tagged calls | 54,165 | replaying the set |
| 2026-01-30 | [qwen3-coder-next](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-coder-next) | Qwen/Qwen3-Coder-Next | Qwen3-Coder-Next-Base | `qwen3`, tagged calls | 490,469 | replaying the set |
| 2026-01-27 | [sera-32b](https://github.com/smg-project/bellwether/tree/main/fixtures/sera-32b) | allenai/SERA-32B | SERA-32B-GA | `qwen3` | 583,086 | replaying the set |
| 2026-01-27 | [sera-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/sera-8b) | allenai/SERA-8B | SERA-14B, SERA-8B-GA | `qwen3` | 583,086 | replaying the set |
| 2026-01-27 | [trinity-large-preview](https://github.com/smg-project/bellwether/tree/main/fixtures/trinity-large-preview) | arcee-ai/Trinity-Large-Preview |  | `qwen2.5` | 576,774 | replaying the set |
| 2026-01-23 | [mistral-small-4-119b-2603](https://github.com/smg-project/bellwether/tree/main/fixtures/mistral-small-4-119b-2603) | mistralai/Mistral-Small-4-119B-2603 |  | `mistral_v13` | 583,079 | replaying the set |
| 2026-01-21 | [fun-asr-nano-2512-vllm](https://github.com/smg-project/bellwether/tree/main/fixtures/fun-asr-nano-2512-vllm) | allendou/Fun-ASR-Nano-2512-vllm |  | `qwen3` | 583,086 | replaying the set |
| 2026-01-19 | [agentcpm-report](https://github.com/smg-project/bellwether/tree/main/fixtures/agentcpm-report) | openbmb/AgentCPM-Report |  | — | 328,660 | pending |
| 2026-01-19 | [glm-4.7-flash](https://github.com/smg-project/bellwether/tree/main/fixtures/glm-4.7-flash) | zai-org/GLM-4.7-Flash |  | `glm` | 1,958 | replaying the set |
| 2026-01-15 | [tiny-qwen3-moe-2.8b-0.7b](https://github.com/smg-project/bellwether/tree/main/fixtures/tiny-qwen3-moe-2.8b-0.7b) | imdatta0/tiny_qwen3_moe_2.8B_0.7B |  | `qwen2.5` | 576,772 | replaying the set |
| 2026-01-14 | [kanana-2-30b-a3b-instruct-2601](https://github.com/smg-project/bellwether/tree/main/fixtures/kanana-2-30b-a3b-instruct-2601) | kakaocorp/kanana-2-30b-a3b-instruct-2601 |  | `qwen3` | 589,657 | replaying the set |
| 2026-01-14 | [kanana-2-30b-a3b-thinking-2601](https://github.com/smg-project/bellwether/tree/main/fixtures/kanana-2-30b-a3b-thinking-2601) | kakaocorp/kanana-2-30b-a3b-thinking-2601 | kanana-2-30b-a3b-thinking | `qwen3` | 12,885 | replaying the set |
| 2026-01-14 | [nemotron-research-goosereason-4b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/nemotron-research-goosereason-4b-instruct) | nvidia/Nemotron-Research-GooseReason-4B-Instruct | OpenMOSS-Team/SciJudge-4B, OpenMOSS-Team/SciJudge-4B-2605 | `qwen2.5` | 576,772 | replaying the set |
| 2026-01-14 | [qwen3-8b-abc](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-8b-abc) | OpenMOSS-Team/Qwen3-8B-ABC |  | `qwen3` | 583,086 | replaying the set |
| 2026-01-13 | [baichuan-m3-235b](https://github.com/smg-project/bellwether/tree/main/fixtures/baichuan-m3-235b) | baichuan-inc/Baichuan-M3-235B |  | `qwen3` | 554,276 | replaying the set |
| 2026-01-12 | [falcon-h1-tiny-90m-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/falcon-h1-tiny-90m-instruct) | tiiuae/Falcon-H1-Tiny-90M-Instruct | Falcon-H1-Tiny-90M-Instruct-Curriculum | `qwen2.5` | 429,360 | replaying the set |
| 2026-01-12 | [falcon-h1-tiny-multilingual-100m-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/falcon-h1-tiny-multilingual-100m-instruct) | tiiuae/Falcon-H1-Tiny-Multilingual-100M-Instruct |  | — | 328,662 | pending |
| 2026-01-12 | [falcon-h1-tiny-r-0.6b](https://github.com/smg-project/bellwether/tree/main/fixtures/falcon-h1-tiny-r-0.6b) | tiiuae/Falcon-H1-Tiny-R-0.6B |  | — | 328,662 | pending |
| 2026-01-12 | [falcon-h1-tiny-r-90m](https://github.com/smg-project/bellwether/tree/main/fixtures/falcon-h1-tiny-r-90m) | tiiuae/Falcon-H1-Tiny-R-90M |  | — | 328,662 | pending |
| 2026-01-11 | [agentcpm-explore](https://github.com/smg-project/bellwether/tree/main/fixtures/agentcpm-explore) | openbmb/AgentCPM-Explore |  | `qwen3` | 583,086 | replaying the set |
| 2026-01-07 | [tcandon-router](https://github.com/smg-project/bellwether/tree/main/fixtures/tcandon-router) | tencent/TCAndon-Router |  | `qwen2.5` | 576,772 | replaying the set |
| 2026-01-06 | [ai21-jamba2-3b](https://github.com/smg-project/bellwether/tree/main/fixtures/ai21-jamba2-3b) | ai21labs/AI21-Jamba2-3B | AI21-Jamba2-Mini | `qwen2.5` | 576,772 | replaying the set |
| 2026-01-06 | [lfm2.5-1.2b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2.5-1.2b-instruct) | LiquidAI/LFM2.5-1.2B-Instruct | LFM2.5-1.2B-Thinking | `lfm2.5` | 589,669 | replaying the set |
| 2026-01-05 | [lfm2.5-1.2b-base](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2.5-1.2b-base) | LiquidAI/LFM2.5-1.2B-Base | LFM2-2.6B-Transcript | `lfm2.5` | 328,662 | replaying the set |
| 2026-01-05 | [lfm2.5-vl-1.6b](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2.5-vl-1.6b) | LiquidAI/LFM2.5-VL-1.6B |  | `lfm2.5` | 328,662 | replaying the set |
| 2026-01-04 | [lfm2.5-1.2b-jp](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2.5-1.2b-jp) | LiquidAI/LFM2.5-1.2B-JP |  | `lfm2.5` | 328,662 | replaying the set |
| 2026-01-01 | [kimi-k2.5](https://github.com/smg-project/bellwether/tree/main/fixtures/kimi-k2.5) | moonshotai/Kimi-K2.5 |  | `kimi_k2` | 23 | replaying the set |
| 2025-12-29 | [moirai-agent](https://github.com/smg-project/bellwether/tree/main/fixtures/moirai-agent) | Salesforce/moirai-agent |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-12-26 | [k-exaone-236b-a23b](https://github.com/smg-project/bellwether/tree/main/fixtures/k-exaone-236b-a23b) | LGAI-EXAONE/K-EXAONE-236B-A23B |  | `qwen3` | 503,646 | replaying the set |
| 2025-12-25 | [lfm2-2.6b-exp](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2-2.6b-exp) | LiquidAI/LFM2-2.6B-Exp |  | `lfm2.5` | 576,772 | replaying the set |
| 2025-12-24 | [caprl-qwen3vl-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/caprl-qwen3vl-4b) | internlm/CapRL-Qwen3VL-4B | CapRL-Qwen3VL-2B | `qwen3` | 576,772 | replaying the set |
| 2025-12-23 | [finetuned-reworded-qwen3-4b-public](https://github.com/smg-project/bellwether/tree/main/fixtures/finetuned-reworded-qwen3-4b-public) | EleutherAI/finetuned-reworded-Qwen3-4B-public |  | `qwen3` | 583,086 | replaying the set |
| 2025-12-23 | [fun-audio-chat-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/fun-audio-chat-8b) | FunAudioLLM/Fun-Audio-Chat-8B |  | `qwen3` | 583,086 | replaying the set |
| 2025-12-22 | [glm-4.7](https://github.com/smg-project/bellwether/tree/main/fixtures/glm-4.7) | zai-org/GLM-4.7 |  | `glm` | 1,949 | replaying the set |
| 2025-12-20 | [minimax-m2.1](https://github.com/smg-project/bellwether/tree/main/fixtures/minimax-m2.1) | MiniMaxAI/MiniMax-M2.1 |  | `minimax_m2` | 12,821 | replaying the set |
| 2025-12-18 | [kanana-2-30b-a3b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/kanana-2-30b-a3b-instruct) | kakaocorp/kanana-2-30b-a3b-instruct |  | `qwen3` | 589,657 | replaying the set |
| 2025-12-10 | [isaac-0.2-1b](https://github.com/smg-project/bellwether/tree/main/fixtures/isaac-0.2-1b) | PerceptronAI/Isaac-0.2-1B |  | `qwen3` | 583,086 | replaying the set |
| 2025-12-10 | [olmo-3.1-32b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/olmo-3.1-32b-instruct) | allenai/Olmo-3.1-32B-Instruct |  | `olmo3` | 570,199 | replaying the set |
| 2025-12-09 | [autoglm-phone-9b-multilingual](https://github.com/smg-project/bellwether/tree/main/fixtures/autoglm-phone-9b-multilingual) | zai-org/AutoGLM-Phone-9B-Multilingual |  | — | 328,661 | pending |
| 2025-12-09 | [pacore-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/pacore-8b) | stepfun-ai/PaCoRe-8B |  | `qwen3` | 339,548 | replaying the set |
| 2025-12-08 | [autoglm-phone-9b](https://github.com/smg-project/bellwether/tree/main/fixtures/autoglm-phone-9b) | zai-org/AutoGLM-Phone-9B |  | — | 328,661 | pending |
| 2025-12-08 | [nemotron-cascade-14b-thinking](https://github.com/smg-project/bellwether/tree/main/fixtures/nemotron-cascade-14b-thinking) | nvidia/Nemotron-Cascade-14B-Thinking | Nemotron-Cascade-8B, Nemotron-Cascade-8B-Thinking | `qwen3` | 583,086 | replaying the set |
| 2025-12-07 | [glm-4.6v](https://github.com/smg-project/bellwether/tree/main/fixtures/glm-4.6v) | zai-org/GLM-4.6V |  | `glm4` | 492,389 | replaying the set |
| 2025-12-07 | [glm-4.6v-flash](https://github.com/smg-project/bellwether/tree/main/fixtures/glm-4.6v-flash) | zai-org/GLM-4.6V-Flash |  | `glm4` | 492,389 | replaying the set |
| 2025-12-04 | [nvidia-nemotron-3-nano-30b-a3b-bf16](https://github.com/smg-project/bellwether/tree/main/fixtures/nvidia-nemotron-3-nano-30b-a3b-bf16) | nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 |  | `qwen3`, tagged calls | 12,829 | replaying the set |
| 2025-12-04 | [rnj-1-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/rnj-1-instruct) | EssentialAI/rnj-1-instruct | rnj-1 | `qwen2.5` | 576,772 | replaying the set |
| 2025-12-03 | [qwen3-nemotron-235b-a22b-genrm](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-nemotron-235b-a22b-genrm) | nvidia/Qwen3-Nemotron-235B-A22B-GenRM |  | `qwen3` | 437,023 | replaying the set |
| 2025-12-02 | [ultravox-v0-7-glm-4-6](https://github.com/smg-project/bellwether/tree/main/fixtures/ultravox-v0-7-glm-4-6) | fixie-ai/ultravox-v0_7-glm-4_6 | ultravox-v0_5-glm-4_5-355b | `glm4` | 492,389 | replaying the set |
| 2025-12-01 | [deepseek-v3.2](https://github.com/smg-project/bellwether/tree/main/fixtures/deepseek-v3.2) | deepseek-ai/DeepSeek-V3.2 | DeepSeek-V3.2-Speciale | `deepseek_v3.2` | 19 | replaying the set |
| 2025-12-01 | [trinity-mini](https://github.com/smg-project/bellwether/tree/main/fixtures/trinity-mini) | arcee-ai/Trinity-Mini |  | — | — | pending |
| 2025-12-01 | [trinity-nano-preview](https://github.com/smg-project/bellwether/tree/main/fixtures/trinity-nano-preview) | arcee-ai/Trinity-Nano-Preview |  | `qwen2.5` | 576,774 | replaying the set |
| 2025-11-28 | [devstral-2-123b-instruct-2512](https://github.com/smg-project/bellwether/tree/main/fixtures/devstral-2-123b-instruct-2512) | mistralai/Devstral-2-123B-Instruct-2512 |  | `mistral_v13` | 570,202 | replaying the set |
| 2025-11-28 | [gelab-zero-4b-preview](https://github.com/smg-project/bellwether/tree/main/fixtures/gelab-zero-4b-preview) | stepfun-ai/GELab-Zero-4B-preview |  | `qwen3` | 576,772 | replaying the set |
| 2025-11-25 | [nemotron-orchestrator-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/nemotron-orchestrator-8b) | nvidia/Nemotron-Orchestrator-8B | IQuestLab/Fleming-R1-32B | `qwen3` | 583,086 | replaying the set |
| 2025-11-23 | [sage-mm-qwen3-vl-4b-sft-rl](https://github.com/smg-project/bellwether/tree/main/fixtures/sage-mm-qwen3-vl-4b-sft-rl) | allenai/SAGE-MM-Qwen3-VL-4B-SFT_RL | SAGE-MM-Qwen3-VL-8B-SFT_RL | `qwen3` | 576,772 | replaying the set |
| 2025-11-23 | [sage-mm-qwen3-vl-8b-sft](https://github.com/smg-project/bellwether/tree/main/fixtures/sage-mm-qwen3-vl-8b-sft) | allenai/SAGE-MM-Qwen3-VL-8B-SFT | SAGE-MM-Qwen3-VL-4B-SFT | `qwen3` | 576,772 | replaying the set |
| 2025-11-21 | [spatial-ssrl-qwen3vl-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/spatial-ssrl-qwen3vl-4b) | internlm/Spatial-SSRL-Qwen3VL-4B |  | `qwen3` | 576,772 | replaying the set |
| 2025-11-19 | [mimo-embodied-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/mimo-embodied-7b) | XiaomiMiMo/MiMo-Embodied-7B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-11-19 | [olmo-3-7b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/olmo-3-7b-instruct) | allenai/Olmo-3-7B-Instruct |  | `olmo3` | 570,209 | replaying the set |
| 2025-11-19 | [olmo-3-7b-instruct-dpo](https://github.com/smg-project/bellwether/tree/main/fixtures/olmo-3-7b-instruct-dpo) | allenai/Olmo-3-7B-Instruct-DPO | Olmo-3.1-32B-Instruct-DPO, Olmo-3.1-32B-Instruct-SFT | `olmo3` | 570,199 | replaying the set |
| 2025-11-17 | [hermes-4.3-36b](https://github.com/smg-project/bellwether/tree/main/fixtures/hermes-4.3-36b) | NousResearch/Hermes-4.3-36B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-11-17 | [olmo-3-7b-instruct-sft](https://github.com/smg-project/bellwether/tree/main/fixtures/olmo-3-7b-instruct-sft) | allenai/Olmo-3-7B-Instruct-SFT |  | `olmo3` | 570,199 | replaying the set |
| 2025-11-04 | [kimi-k2-thinking](https://github.com/smg-project/bellwether/tree/main/fixtures/kimi-k2-thinking) | moonshotai/Kimi-K2-Thinking |  | `kimi_k2` | 23 | replaying the set |
| 2025-10-31 | [dots.ocr.base](https://github.com/smg-project/bellwether/tree/main/fixtures/dots.ocr.base) | dots-studio/dots.ocr.base |  | `plain` | 328,662 | replaying the set |
| 2025-10-31 | [ministral-3-14b-instruct-2512-bf16](https://github.com/smg-project/bellwether/tree/main/fixtures/ministral-3-14b-instruct-2512-bf16) | mistralai/Ministral-3-14B-Instruct-2512-BF16 |  | `mistral_v13` | 570,202 | replaying the set |
| 2025-10-31 | [ministral-3-14b-reasoning-2512](https://github.com/smg-project/bellwether/tree/main/fixtures/ministral-3-14b-reasoning-2512) | mistralai/Ministral-3-14B-Reasoning-2512 | Ministral-3-3B-Reasoning-2512, Ministral-3-8B-Reasoning-2512 | `mistral_v13` | 583,079 | replaying the set |
| 2025-10-31 | [ministral-3-3b-instruct-2512](https://github.com/smg-project/bellwether/tree/main/fixtures/ministral-3-3b-instruct-2512) | mistralai/Ministral-3-3B-Instruct-2512 |  | `mistral_v13` | 570,194 | replaying the set |
| 2025-10-31 | [ministral-3-3b-instruct-2512-bf16](https://github.com/smg-project/bellwether/tree/main/fixtures/ministral-3-3b-instruct-2512-bf16) | mistralai/Ministral-3-3B-Instruct-2512-BF16 |  | `mistral_v13` | 570,194 | replaying the set |
| 2025-10-31 | [ministral-3-8b-instruct-2512-bf16](https://github.com/smg-project/bellwether/tree/main/fixtures/ministral-3-8b-instruct-2512-bf16) | mistralai/Ministral-3-8B-Instruct-2512-BF16 |  | `mistral_v13` | 570,194 | replaying the set |
| 2025-10-31 | [preferred-medrect-32b](https://github.com/smg-project/bellwether/tree/main/fixtures/preferred-medrect-32b) | pfnet/Preferred-MedRECT-32B |  | `qwen3` | 583,086 | replaying the set |
| 2025-10-30 | [xrouter](https://github.com/smg-project/bellwether/tree/main/fixtures/xrouter) | Salesforce/xRouter | JetLM/PI-Mem-7B, OpenMOSS-Team/Embodied_Planner-R1-Alfworld, OpenMOSS-Team/Embodied_R1-ScienceWorld, tencent/DRIVE-RL | `qwen2.5` | 576,772 | replaying the set |
| 2025-10-29 | [falcon-h1r-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/falcon-h1r-7b) | tiiuae/Falcon-H1R-7B |  | `qwen3` | 442,119 | replaying the set |
| 2025-10-28 | [fleming-vl-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/fleming-vl-8b) | IQuestLab/Fleming-VL-8B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-10-28 | [hermes-4.3-36b-centralized](https://github.com/smg-project/bellwether/tree/main/fixtures/hermes-4.3-36b-centralized) | NousResearch/Hermes-4.3-36B-centralized |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-10-28 | [qwen2.5-vl-7b-surg-cholect50](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen2.5-vl-7b-surg-cholect50) | nvidia/Qwen2.5-VL-7B-Surg-CholecT50 |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-10-27 | [januscoder-14b](https://github.com/smg-project/bellwether/tree/main/fixtures/januscoder-14b) | internlm/JanusCoder-14B | JanusCoder-8B | `qwen3` | 583,086 | replaying the set |
| 2025-10-25 | [glyph](https://github.com/smg-project/bellwether/tree/main/fixtures/glyph) | zai-org/Glyph |  | `glm4` | 492,389 | replaying the set |
| 2025-10-24 | [audio-flamingo-3-hf](https://github.com/smg-project/bellwether/tree/main/fixtures/audio-flamingo-3-hf) | nvidia/audio-flamingo-3-hf |  | `plain` | 328,662 | replaying the set |
| 2025-10-22 | [cosineverifier-tool-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/cosineverifier-tool-4b) | Nanbeige/CoSineVerifier-Tool-4B |  | `qwen3` | 565,691 | replaying the set |
| 2025-10-22 | [lfm2-vl-3b](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2-vl-3b) | LiquidAI/LFM2-VL-3B |  | `lfm2.5` | 328,662 | replaying the set |
| 2025-10-22 | [minimax-m2](https://github.com/smg-project/bellwether/tree/main/fixtures/minimax-m2) | MiniMaxAI/MiniMax-M2 |  | `minimax_m2` | 12,825 | replaying the set |
| 2025-10-21 | [fare-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/fare-8b) | Salesforce/FARE-8B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-10-21 | [qwen3-nemotron-8b-brrm](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-nemotron-8b-brrm) | nvidia/Qwen3-Nemotron-8B-BRRM | Qwen3-Nemotron-14B-BRRM | `qwen3` | 583,086 | replaying the set |
| 2025-10-16 | [caprl-internvl3.5-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/caprl-internvl3.5-8b) | internlm/CapRL-InternVL3.5-8B |  | `plain` | 328,662 | replaying the set |
| 2025-10-13 | [deep-ignorance-unfiltered-instruct-test](https://github.com/smg-project/bellwether/tree/main/fixtures/deep-ignorance-unfiltered-instruct-test) | EleutherAI/deep-ignorance-unfiltered-instruct-test | deep-ignorance-e2e-strong-filter-instruct-test, deep-ignorance-e2e-strong-filter-instruct-test-v2, deep-ignorance-strong-filter-pt-weak-filter-anneal-instruct-test, deep-ignorance-strong-filter-pt-weak-filter-anneal-instruct-test-v2 | `plain` | 273,678 | replaying the set |
| 2025-10-12 | [llama-3.3-nemotron-70b-reward-principle](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-3.3-nemotron-70b-reward-principle) | nvidia/Llama-3.3-Nemotron-70B-Reward-Principle | Llama-3.3-Nemotron-70B-Edit, Llama-3.3-Nemotron-70B-Feedback | `json` | 458,185 | replaying the set |
| 2025-10-12 | [qwen3-nemotron-32b-genrm-principle](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-nemotron-32b-genrm-principle) | nvidia/Qwen3-Nemotron-32B-GenRM-Principle |  | `qwen3` | 583,086 | replaying the set |
| 2025-10-12 | [qwen3-nemotron-32b-rlbff](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-nemotron-32b-rlbff) | nvidia/Qwen3-Nemotron-32B-RLBFF |  | `qwen3` | 583,086 | replaying the set |
| 2025-10-11 | [qwen3-vl-8b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-vl-8b-instruct) | Qwen/Qwen3-VL-8B-Instruct | BAAI/RoboBrain2.5-4B, internlm/Visual-ERM, lightonai/OriOn-Qwen, lightonai/OriOn-Qwen-SR1, microsoft/AesCode-32B, microsoft/AesCode-8B, nvidia/Cosmos-Reason2-32B, Qwen3-VL-2B-Instruct, Qwen3-VL-32B-Instruct, Qwen3-VL-4B-Instruct, tencent/WeVisDoc-2B, tencent/WeVisDoc-4B | `qwen3` | 576,772 | replaying the set |
| 2025-10-11 | [qwen3-vl-8b-thinking](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-vl-8b-thinking) | Qwen/Qwen3-VL-8B-Thinking | Qwen3-VL-2B-Thinking, Qwen3-VL-32B-Thinking, Qwen3-VL-4B-Thinking | `qwen3` | 554,276 | replaying the set |
| 2025-10-11 | [vebrain](https://github.com/smg-project/bellwether/tree/main/fixtures/vebrain) | OpenGVLab/VeBrain |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-10-08 | [functiongemma-270m-it](https://github.com/smg-project/bellwether/tree/main/fixtures/functiongemma-270m-it) | google/functiongemma-270m-it |  | `function_gemma` | 246,750 | replaying the set |
| 2025-10-07 | [granite-4.0-h-1b](https://github.com/smg-project/bellwether/tree/main/fixtures/granite-4.0-h-1b) | ibm-granite/granite-4.0-h-1b |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-10-07 | [lfm2-8b-a1b](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2-8b-a1b) | LiquidAI/LFM2-8B-A1B |  | `lfm2.5` | 576,772 | replaying the set |
| 2025-10-06 | [olmocr-2-7b-1025](https://github.com/smg-project/bellwether/tree/main/fixtures/olmocr-2-7b-1025) | allenai/olmOCR-2-7B-1025 |  | `qwen2.5` | 328,662 | replaying the set |
| 2025-10-05 | [ai21-jamba-reasoning-3b](https://github.com/smg-project/bellwether/tree/main/fixtures/ai21-jamba-reasoning-3b) | ai21labs/AI21-Jamba-Reasoning-3B |  | `qwen3` | 12,885 | replaying the set |
| 2025-10-02 | [evisrag-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/evisrag-7b) | openbmb/EVisRAG-7B |  | `qwen2.5` | 328,662 | replaying the set |
| 2025-10-02 | [ling-1t](https://github.com/smg-project/bellwether/tree/main/fixtures/ling-1t) | inclusionAI/Ling-1T |  | `qwen3` | 589,657 | replaying the set |
| 2025-10-01 | [llama-3.1-nemotron-nano-vl-8b-v1-fp4-qad](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-3.1-nemotron-nano-vl-8b-v1-fp4-qad) | nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1-FP4-QAD |  | — | 328,662 | pending |
| 2025-09-30 | [lfm2-350m-pii-extract-jp](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2-350m-pii-extract-jp) | LiquidAI/LFM2-350M-PII-Extract-JP |  | `lfm2.5` | 328,662 | replaying the set |
| 2025-09-30 | [qwen3-4b-saferl](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-4b-saferl) | Qwen/Qwen3-4B-SafeRL |  | `qwen3` | 54,418 | ready |
| 2025-09-30 | [qwen3-vl-30b-a3b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-vl-30b-a3b-instruct) | Qwen/Qwen3-VL-30B-A3B-Instruct | Qwen3-VL-235B-A22B-Instruct | `qwen3` | 576,772 | replaying the set |
| 2025-09-29 | [deepseek-v3.2-exp](https://github.com/smg-project/bellwether/tree/main/fixtures/deepseek-v3.2-exp) | deepseek-ai/DeepSeek-V3.2-Exp | DeepSeek-V3.2-Exp-Base | `deepseek_v3.2` | 576,854 | replaying the set |
| 2025-09-29 | [glm-4.6](https://github.com/smg-project/bellwether/tree/main/fixtures/glm-4.6) | zai-org/GLM-4.6 | GLM-4.5, GLM-4.5-Air | `glm4` | 492,404 | replaying the set |
| 2025-09-25 | [caprl-eval-3b](https://github.com/smg-project/bellwether/tree/main/fixtures/caprl-eval-3b) | internlm/CapRL-Eval-3B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-09-24 | [caprl-3b](https://github.com/smg-project/bellwether/tree/main/fixtures/caprl-3b) | internlm/CapRL-3B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-09-23 | [qwen3guard-gen-0.6b](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3guard-gen-0.6b) | Qwen/Qwen3Guard-Gen-0.6B | Qwen3Guard-Gen-4B, Qwen3Guard-Gen-8B | — | — | pending |
| 2025-09-22 | [lfm2-2.6b](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2-2.6b) | LiquidAI/LFM2-2.6B |  | `lfm2.5` | 576,772 | replaying the set |
| 2025-09-22 | [qwen3-vl-235b-a22b-thinking](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-vl-235b-a22b-thinking) | Qwen/Qwen3-VL-235B-A22B-Thinking | Qwen3-VL-30B-A3B-Thinking | `qwen3` | 554,276 | replaying the set |
| 2025-09-20 | [qwen3-omni-30b-a3b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-omni-30b-a3b-instruct) | Qwen/Qwen3-Omni-30B-A3B-Instruct |  | `qwen3` | 54,418 | ready |
| 2025-09-17 | [ling-flash-2.0](https://github.com/smg-project/bellwether/tree/main/fixtures/ling-flash-2.0) | inclusionAI/Ling-flash-2.0 |  | `qwen3` | 589,657 | replaying the set |
| 2025-09-16 | [granite-4.0-h-tiny](https://github.com/smg-project/bellwether/tree/main/fixtures/granite-4.0-h-tiny) | ibm-granite/granite-4.0-h-tiny |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-09-16 | [scalecua-32b](https://github.com/smg-project/bellwether/tree/main/fixtures/scalecua-32b) | OpenGVLab/ScaleCUA-32B |  | `qwen2.5` | 328,662 | replaying the set |
| 2025-09-16 | [scalecua-3b](https://github.com/smg-project/bellwether/tree/main/fixtures/scalecua-3b) | OpenGVLab/ScaleCUA-3B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-09-16 | [scalecua-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/scalecua-7b) | OpenGVLab/ScaleCUA-7B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-09-15 | [qwen3-omni-30b-a3b-thinking](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-omni-30b-a3b-thinking) | Qwen/Qwen3-Omni-30B-A3B-Thinking |  | `qwen3` | 54,418 | ready |
| 2025-09-12 | [qwen3-next-moe](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-next-moe) | tiny-random/qwen3-next-moe |  | `qwen3` | 583,086 | replaying the set |
| 2025-09-10 | [bytedance-seed-oss-36b-alternate-tokenizer](https://github.com/smg-project/bellwether/tree/main/fixtures/bytedance-seed-oss-36b-alternate-tokenizer) | NousResearch/ByteDance-Seed-OSS-36B-Alternate-Tokenizer |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-09-09 | [qwen3-next-80b-a3b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-next-80b-a3b-instruct) | Qwen/Qwen3-Next-80B-A3B-Instruct |  | `qwen3` | 576,772 | replaying the set |
| 2025-09-09 | [qwen3-next-80b-a3b-thinking](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-next-80b-a3b-thinking) | Qwen/Qwen3-Next-80B-A3B-Thinking |  | `qwen3` | 554,276 | replaying the set |
| 2025-09-08 | [ernie-4.5-21b-a3b-thinking](https://github.com/smg-project/bellwether/tree/main/fixtures/ernie-4.5-21b-a3b-thinking) | baidu/ERNIE-4.5-21B-A3B-Thinking |  | — | — | pending |
| 2025-09-03 | [kimi-k2-instruct-0905](https://github.com/smg-project/bellwether/tree/main/fixtures/kimi-k2-instruct-0905) | moonshotai/Kimi-K2-Instruct-0905 |  | `kimi_k2` | 19 | replaying the set |
| 2025-09-03 | [lfm2-1.2b-rag](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2-1.2b-rag) | LiquidAI/LFM2-1.2B-RAG |  | `lfm2.5` | 328,665 | replaying the set |
| 2025-09-03 | [lfm2-350m-extract](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2-350m-extract) | LiquidAI/LFM2-350M-Extract | LFM2-1.2B-Extract, LFM2-1.2B-Tool, LFM2-350M-ENJP-MT | `lfm2.5` | 328,662 | replaying the set |
| 2025-09-01 | [apertus-70b-instruct-2509](https://github.com/smg-project/bellwether/tree/main/fixtures/apertus-70b-instruct-2509) | swiss-ai/Apertus-70B-Instruct-2509 |  | — | 137,178 | pending |
| 2025-08-30 | [hermes-4-14b](https://github.com/smg-project/bellwether/tree/main/fixtures/hermes-4-14b) | NousResearch/Hermes-4-14B |  | `qwen2.5` | 576,780 | replaying the set |
| 2025-08-29 | [internvl3-5-8b-hf](https://github.com/smg-project/bellwether/tree/main/fixtures/internvl3-5-8b-hf) | OpenGVLab/InternVL3_5-8B-HF |  | `plain` | 328,662 | replaying the set |
| 2025-08-29 | [qwen3-32b-aworld](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-32b-aworld) | inclusionAI/Qwen3-32B-AWorld |  | `qwen3` | 583,086 | replaying the set |
| 2025-08-28 | [llava-critic-r1-7b-llama32v](https://github.com/smg-project/bellwether/tree/main/fixtures/llava-critic-r1-7b-llama32v) | lmms-lab/LLaVA-Critic-R1-7B-LLaMA32v |  | `json` | 458,205 | replaying the set |
| 2025-08-25 | [internvl3-5-30b-a3b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/internvl3-5-30b-a3b-instruct) | OpenGVLab/InternVL3_5-30B-A3B-Instruct | InternVL3_5-241B-A28B-Instruct, InternVL3_5-241B-A28B-Pretrained, InternVL3_5-30B-A3B-Pretrained | `qwen3` | 583,086 | replaying the set |
| 2025-08-25 | [internvl3-5-8b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/internvl3-5-8b-instruct) | OpenGVLab/InternVL3_5-8B-Instruct | InternVL3_5-14B-Instruct, InternVL3_5-14B-Pretrained, InternVL3_5-1B-Instruct, InternVL3_5-1B-Pretrained, InternVL3_5-2B-Instruct, InternVL3_5-2B-Pretrained, InternVL3_5-38B-Instruct, InternVL3_5-38B-Pretrained, InternVL3_5-4B-Instruct, InternVL3_5-4B-Pretrained, InternVL3_5-8B-Pretrained | `qwen3` | 583,086 | replaying the set |
| 2025-08-25 | [lfm2-350m-math](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2-350m-math) | LiquidAI/LFM2-350M-Math |  | `lfm2.5` | 328,662 | replaying the set |
| 2025-08-21 | [deepseek-v3.1](https://github.com/smg-project/bellwether/tree/main/fixtures/deepseek-v3.1) | deepseek-ai/DeepSeek-V3.1 | DeepSeek-V3.1-Base, tencent/DeepSeek-V3.1-Terminus-W4AFP8 | `deepseek_v3.1` | 19,304 | replaying the set |
| 2025-08-20 | [llama-3.1-nemotron-safety-guard-8b-v3](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-3.1-nemotron-safety-guard-8b-v3) | nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3 |  | `json` | 458,185 | replaying the set |
| 2025-08-20 | [seed-oss-36b-base](https://github.com/smg-project/bellwether/tree/main/fixtures/seed-oss-36b-base) | ByteDance-Seed/Seed-OSS-36B-Base |  | `seed_oss` | 495,977 | replaying the set |
| 2025-08-20 | [seed-oss-36b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/seed-oss-36b-instruct) | ByteDance-Seed/Seed-OSS-36B-Instruct | Seed-OSS-36B-Base-woSyn | `seed_oss` | 495,995 | replaying the set |
| 2025-08-18 | [hermes-4-70b](https://github.com/smg-project/bellwether/tree/main/fixtures/hermes-4-70b) | NousResearch/Hermes-4-70B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-08-18 | [rubicon-preview](https://github.com/smg-project/bellwether/tree/main/fixtures/rubicon-preview) | inclusionAI/Rubicon-Preview |  | `qwen3` | 583,086 | replaying the set |
| 2025-08-16 | [ui-venus-ground-72b](https://github.com/smg-project/bellwether/tree/main/fixtures/ui-venus-ground-72b) | inclusionAI/UI-Venus-Ground-72B |  | `qwen2.5` | 328,662 | replaying the set |
| 2025-08-16 | [ui-venus-navi-72b](https://github.com/smg-project/bellwether/tree/main/fixtures/ui-venus-navi-72b) | inclusionAI/UI-Venus-Navi-72B |  | `qwen2.5` | 328,662 | replaying the set |
| 2025-08-15 | [points-reader](https://github.com/smg-project/bellwether/tree/main/fixtures/points-reader) | tencent/POINTS-Reader |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-08-15 | [thyme-rl](https://github.com/smg-project/bellwether/tree/main/fixtures/thyme-rl) | Kwai-Keye/Thyme-RL |  | `qwen2.5` | 328,662 | replaying the set |
| 2025-08-15 | [ui-venus-ground-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/ui-venus-ground-7b) | inclusionAI/UI-Venus-Ground-7B | OpenGVLab/VideoChat-R1-thinking_7B, OpenGVLab/VideoChat-R1_5-7B, OpenGVLab/VideoChat-R1_7B, GUI-G2-7B, UI-Venus-Navi-7B | `qwen2.5` | 576,772 | replaying the set |
| 2025-08-13 | [apertus-8b-instruct-2509](https://github.com/smg-project/bellwether/tree/main/fixtures/apertus-8b-instruct-2509) | swiss-ai/Apertus-8B-Instruct-2509 |  | — | 137,178 | pending |
| 2025-08-12 | [command-a-reasoning-08-2025](https://github.com/smg-project/bellwether/tree/main/fixtures/command-a-reasoning-08-2025) | CohereLabs/command-a-reasoning-08-2025 |  | `command` | 9 | replaying the set |
| 2025-08-12 | [lfm2-vl-1.6b](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2-vl-1.6b) | LiquidAI/LFM2-VL-1.6B | LFM2-VL-450M | `lfm2.5` | 328,662 | replaying the set |
| 2025-08-11 | [dler-llama-nemotron-8b-merge-research](https://github.com/smg-project/bellwether/tree/main/fixtures/dler-llama-nemotron-8b-merge-research) | nvidia/DLER-Llama-Nemotron-8B-Merge-Research |  | `llama_nemotron` | 416,856 | replaying the set |
| 2025-08-11 | [dler-r1-1.5b-research](https://github.com/smg-project/bellwether/tree/main/fixtures/dler-r1-1.5b-research) | nvidia/DLER-R1-1.5B-Research | DLER-R1-7B-Research | — | 94,830 | pending |
| 2025-08-11 | [sdar-30b-a3b-chat](https://github.com/smg-project/bellwether/tree/main/fixtures/sdar-30b-a3b-chat) | JetLM/SDAR-30B-A3B-Chat | SDAR-30B-A3B-Chat-b16, SDAR-30B-A3B-Chat-b32, SDAR-30B-A3B-Chat-b64, SDAR-30B-A3B-Chat-b8 | `qwen3` | 583,086 | replaying the set |
| 2025-08-10 | [baichuan-m2-32b](https://github.com/smg-project/bellwether/tree/main/fixtures/baichuan-m2-32b) | baichuan-inc/Baichuan-M2-32B |  | `qwen3` | 583,086 | replaying the set |
| 2025-08-10 | [glm-4.5v](https://github.com/smg-project/bellwether/tree/main/fixtures/glm-4.5v) | zai-org/GLM-4.5V |  | `glm4` | 492,389 | replaying the set |
| 2025-08-07 | [mimo-vl-7b-rl-2508](https://github.com/smg-project/bellwether/tree/main/fixtures/mimo-vl-7b-rl-2508) | XiaomiMiMo/MiMo-VL-7B-RL-2508 | MiMo-VL-7B-RL, MiMo-VL-7B-SFT, MiMo-VL-7B-SFT-2508 | `qwen2.5` | 576,772 | replaying the set |
| 2025-08-07 | [mmsearch-r1-7b-0807](https://github.com/smg-project/bellwether/tree/main/fixtures/mmsearch-r1-7b-0807) | lmms-lab/MMSearch-R1-7B-0807 |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-08-06 | [dogr](https://github.com/smg-project/bellwether/tree/main/fixtures/dogr) | tencent/DOGR |  | `plain` | 328,662 | replaying the set |
| 2025-08-06 | [hermes-4-405b](https://github.com/smg-project/bellwether/tree/main/fixtures/hermes-4-405b) | NousResearch/Hermes-4-405B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-08-05 | [qwen3-4b-instruct-2507](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-4b-instruct-2507) | Qwen/Qwen3-4B-Instruct-2507 |  | `qwen3` | 41,533 | ready |
| 2025-08-05 | [qwen3-4b-thinking-2507](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-4b-thinking-2507) | Qwen/Qwen3-4B-Thinking-2507 |  | `qwen3` | 54,418 | ready |
| 2025-08-01 | [mindlink-32b-0801](https://github.com/smg-project/bellwether/tree/main/fixtures/mindlink-32b-0801) | Skywork/MindLink-32B-0801 |  | `qwen3` | 576,772 | replaying the set |
| 2025-08-01 | [mindlink-72b-0801](https://github.com/smg-project/bellwether/tree/main/fixtures/mindlink-72b-0801) | Skywork/MindLink-72B-0801 |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-07-31 | [qwen3-coder-30b-a3b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-coder-30b-a3b-instruct) | Qwen/Qwen3-Coder-30B-A3B-Instruct | Qwen3-Coder-480B-A35B-Instruct | `qwen3`, tagged calls | 490,451 | replaying the set |
| 2025-07-29 | [afm-4.5b](https://github.com/smg-project/bellwether/tree/main/fixtures/afm-4.5b) | arcee-ai/AFM-4.5B |  | — | 328,662 | pending |
| 2025-07-29 | [qwen3-30b-a3b-thinking-2507](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-30b-a3b-thinking-2507) | Qwen/Qwen3-30B-A3B-Thinking-2507 | NousResearch/nomos-1, Qwen3-235B-A22B-Thinking-2507 | `qwen3` | 54,418 | ready |
| 2025-07-28 | [qwen3-30b-a3b-instruct-2507](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-30b-a3b-instruct-2507) | Qwen/Qwen3-30B-A3B-Instruct-2507 | Qwen3-235B-A22B-Instruct-2507 | `qwen3` | 41,533 | ready |
| 2025-07-28 | [step3](https://github.com/smg-project/bellwether/tree/main/fixtures/step3) | stepfun-ai/step3 |  | `steptml` | — | awaiting fixtures |
| 2025-07-25 | [llama-3-3-nemotron-super-49b-v1-5](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-3-3-nemotron-super-49b-v1-5) | nvidia/Llama-3_3-Nemotron-Super-49B-v1_5 |  | `llama_nemotron` | 576,774 | replaying the set |
| 2025-07-23 | [a.x-3.1](https://github.com/smg-project/bellwether/tree/main/fixtures/a.x-3.1) | skt/A.X-3.1 |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-07-19 | [shieldvlm-7b-qwen](https://github.com/smg-project/bellwether/tree/main/fixtures/shieldvlm-7b-qwen) | thu-coai/ShieldVLM-7B-qwen |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-07-15 | [openreasoning-nemotron-1.5b](https://github.com/smg-project/bellwether/tree/main/fixtures/openreasoning-nemotron-1.5b) | nvidia/OpenReasoning-Nemotron-1.5B | OpenReasoning-Nemotron-32B, OpenReasoning-Nemotron-7B | — | 328,662 | pending |
| 2025-07-15 | [openreasoning-nemotron-14b](https://github.com/smg-project/bellwether/tree/main/fixtures/openreasoning-nemotron-14b) | nvidia/OpenReasoning-Nemotron-14B |  | — | 328,662 | pending |
| 2025-07-11 | [exaone-4.0-32b](https://github.com/smg-project/bellwether/tree/main/fixtures/exaone-4.0-32b) | LGAI-EXAONE/EXAONE-4.0-32B | EXAONE-4.0-1.2B, EXAONE-4.0.1-32B | `qwen3` | 576,772 | replaying the set |
| 2025-07-11 | [kimi-k2-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/kimi-k2-instruct) | moonshotai/Kimi-K2-Instruct |  | `kimi_k2` | 19 | replaying the set |
| 2025-07-11 | [video-xl-2-stage3](https://github.com/smg-project/bellwether/tree/main/fixtures/video-xl-2-stage3) | BAAI/Video-XL-2-Stage3 |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-07-10 | [a.x-3.1-light](https://github.com/smg-project/bellwether/tree/main/fixtures/a.x-3.1-light) | skt/A.X-3.1-Light |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-07-10 | [lfm2-1.2b](https://github.com/smg-project/bellwether/tree/main/fixtures/lfm2-1.2b) | LiquidAI/LFM2-1.2B | LFM2-350M, LFM2-700M | `lfm2.5` | 576,776 | replaying the set |
| 2025-07-02 | [a.x-4.0](https://github.com/smg-project/bellwether/tree/main/fixtures/a.x-4.0) | skt/A.X-4.0 |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-07-02 | [a.x-4.0-light](https://github.com/smg-project/bellwether/tree/main/fixtures/a.x-4.0-light) | skt/A.X-4.0-Light |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-07-02 | [tar-1.5b](https://github.com/smg-project/bellwether/tree/main/fixtures/tar-1.5b) | ByteDance-Seed/Tar-1.5B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-07-02 | [tar-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/tar-7b) | ByteDance-Seed/Tar-7B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-06-25 | [hunyuan-a13b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/hunyuan-a13b-instruct) | tencent/Hunyuan-A13B-Instruct |  | — | 328,662 | pending |
| 2025-06-24 | [swerankllm-large](https://github.com/smg-project/bellwether/tree/main/fixtures/swerankllm-large) | Salesforce/SweRankLLM-Large |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-06-24 | [swerankllm-small](https://github.com/smg-project/bellwether/tree/main/fixtures/swerankllm-small) | Salesforce/SweRankLLM-Small |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-06-22 | [rlpr-llama3.1-8b-inst](https://github.com/smg-project/bellwether/tree/main/fixtures/rlpr-llama3.1-8b-inst) | openbmb/RLPR-Llama3.1-8B-Inst |  | `json` | 458,185 | replaying the set |
| 2025-06-20 | [ultravox-v0-6-qwen-3-32b](https://github.com/smg-project/bellwether/tree/main/fixtures/ultravox-v0-6-qwen-3-32b) | fixie-ai/ultravox-v0_6-qwen-3-32b |  | `qwen3` | 583,086 | replaying the set |
| 2025-06-16 | [kimi-dev-72b](https://github.com/smg-project/bellwether/tree/main/fixtures/kimi-dev-72b) | moonshotai/Kimi-Dev-72B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-06-11 | [skywork-swe-32b](https://github.com/smg-project/bellwether/tree/main/fixtures/skywork-swe-32b) | Skywork/Skywork-SWE-32B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-06-10 | [arcee-supernova-v1](https://github.com/smg-project/bellwether/tree/main/fixtures/arcee-supernova-v1) | arcee-ai/Arcee-SuperNova-v1 |  | `json` | 458,185 | replaying the set |
| 2025-06-09 | [caller](https://github.com/smg-project/bellwether/tree/main/fixtures/caller) | arcee-ai/Caller |  | `qwen2.5` | 324,160 | replaying the set |
| 2025-06-09 | [virtuoso-large](https://github.com/smg-project/bellwether/tree/main/fixtures/virtuoso-large) | arcee-ai/Virtuoso-Large |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-06-06 | [minicpm4-8b-marlin-vllm](https://github.com/smg-project/bellwether/tree/main/fixtures/minicpm4-8b-marlin-vllm) | openbmb/MiniCPM4-8B-marlin-vLLM |  | `plain` | 328,662 | replaying the set |
| 2025-06-05 | [minicpm4-8b-eagle-frspec-qat-cpmcu](https://github.com/smg-project/bellwether/tree/main/fixtures/minicpm4-8b-eagle-frspec-qat-cpmcu) | openbmb/MiniCPM4-8B-Eagle-FRSpec-QAT-cpmcu |  | `plain` | 328,662 | replaying the set |
| 2025-06-03 | [areal-boba-2-14b](https://github.com/smg-project/bellwether/tree/main/fixtures/areal-boba-2-14b) | inclusionAI/AReaL-boba-2-14B |  | `qwen3` | 583,086 | replaying the set |
| 2025-06-03 | [areal-boba-2-32b](https://github.com/smg-project/bellwether/tree/main/fixtures/areal-boba-2-32b) | inclusionAI/AReaL-boba-2-32B |  | `qwen3` | 583,086 | replaying the set |
| 2025-06-03 | [areal-boba-2-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/areal-boba-2-8b) | inclusionAI/AReaL-boba-2-8B | AReaL-boba-2-14B-Open, AReaL-boba-2-8B-Open | `qwen3` | 583,086 | replaying the set |
| 2025-06-03 | [granite-vision-3.3-2b](https://github.com/smg-project/bellwether/tree/main/fixtures/granite-vision-3.3-2b) | ibm-granite/granite-vision-3.3-2b |  | — | 328,662 | pending |
| 2025-06-01 | [vilasr](https://github.com/smg-project/bellwether/tree/main/fixtures/vilasr) | inclusionAI/ViLaSR |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-05-30 | [video-xl-2](https://github.com/smg-project/bellwether/tree/main/fixtures/video-xl-2) | BAAI/Video-XL-2 |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-05-29 | [deepseek-r1-0528-qwen3-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/deepseek-r1-0528-qwen3-8b) | deepseek-ai/DeepSeek-R1-0528-Qwen3-8B |  | `deepseek_v3` | 3,110 | replaying the set |
| 2025-05-28 | [deepseek-r1-0528](https://github.com/smg-project/bellwether/tree/main/fixtures/deepseek-r1-0528) | deepseek-ai/DeepSeek-R1-0528 |  | `deepseek_v3` | 3,110 | replaying the set |
| 2025-05-28 | [zerogui-osworld-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/zerogui-osworld-7b) | OpenGVLab/ZeroGUI-OSWorld-7B |  | `qwen2.5` | 328,662 | replaying the set |
| 2025-05-27 | [game-rl-internvl3-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/game-rl-internvl3-8b) | OpenMOSS-Team/Game-RL-InternVL3-8B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-05-27 | [game-rl-qwen2.5-vl-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/game-rl-qwen2.5-vl-7b) | OpenMOSS-Team/Game-RL-Qwen2.5-VL-7B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-05-27 | [ultravox-v0-6-llama-3-3-70b](https://github.com/smg-project/bellwether/tree/main/fixtures/ultravox-v0-6-llama-3-3-70b) | fixie-ai/ultravox-v0_6-llama-3_3-70b |  | `json` | 458,185 | replaying the set |
| 2025-05-22 | [acereason-nemotron-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/acereason-nemotron-7b) | nvidia/AceReason-Nemotron-7B | AceMath-RL-Nemotron-7B, AceReason-Nemotron-14B, Nemotron-Research-Reasoning-Qwen-1.5B | — | 94,830 | pending |
| 2025-05-19 | [bagel-7b-mot](https://github.com/smg-project/bellwether/tree/main/fixtures/bagel-7b-mot) | ByteDance-Seed/BAGEL-7B-MoT |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-05-19 | [e1-code-14b](https://github.com/smg-project/bellwether/tree/main/fixtures/e1-code-14b) | Salesforce/E1-Code-14B |  | — | 94,830 | pending |
| 2025-05-09 | [qwen2.5-32b-dialoguereason](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen2.5-32b-dialoguereason) | stepfun-ai/Qwen2.5-32B-DialogueReason |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-05-03 | [llama-3.1-nemotron-nano-4b-v1.1](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-3.1-nemotron-nano-4b-v1.1) | nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1 |  | — | 576,772 | pending |
| 2025-05-03 | [nextcoder-14b](https://github.com/smg-project/bellwether/tree/main/fixtures/nextcoder-14b) | microsoft/NextCoder-14B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-05-03 | [nextcoder-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/nextcoder-7b) | microsoft/NextCoder-7B | NextCoder-32B | `qwen2.5` | 576,772 | replaying the set |
| 2025-04-30 | [llamathought-eurus-matheval](https://github.com/smg-project/bellwether/tree/main/fixtures/llamathought-eurus-matheval) | imdatta0/llamathought_eurus_matheval |  | `json` | 458,185 | replaying the set |
| 2025-04-29 | [mimo-7b-sft](https://github.com/smg-project/bellwether/tree/main/fixtures/mimo-7b-sft) | XiaomiMiMo/MiMo-7B-SFT |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-04-28 | [deephermes-financial-fundamentals-prediction-specialist-atropos](https://github.com/smg-project/bellwether/tree/main/fixtures/deephermes-financial-fundamentals-prediction-specialist-atropos) | NousResearch/DeepHermes-Financial-Fundamentals-Prediction-Specialist-Atropos | DeepHermes-AscensionMaze-RLAIF-8b-Atropos, DeepHermes-Egregore-v1-RLAIF-8b-Atropos, DeepHermes-Egregore-v2-RLAIF-8b-Atropos, DeepHermes-ToolCalling-Specialist-Atropos | — | 137,178 | pending |
| 2025-04-28 | [jedi-3b-1080p](https://github.com/smg-project/bellwether/tree/main/fixtures/jedi-3b-1080p) | xlangai/Jedi-3B-1080p |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-04-28 | [jedi-7b-1080p](https://github.com/smg-project/bellwether/tree/main/fixtures/jedi-7b-1080p) | xlangai/Jedi-7B-1080p |  | `qwen2.5` | 328,662 | replaying the set |
| 2025-04-27 | [qwen3-30b-a3b](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-30b-a3b) | Qwen/Qwen3-30B-A3B | Qwen3-235B-A22B | `qwen3` | 583,098 | replaying the set |
| 2025-04-27 | [qwen3-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen3-8b) | Qwen/Qwen3-8B | NousResearch/NousCoder-14B, Qwen3-0.6B, Qwen3-1.7B, Qwen3-14B, Qwen3-32B, Qwen3-4B | `qwen3` | 54,430 | ready |
| 2025-04-24 | [crispers-7b-v1](https://github.com/smg-project/bellwether/tree/main/fixtures/crispers-7b-v1) | thu-coai/Crispers-7B-v1 | Crispers-14B-v1 | `qwen2.5` | 576,772 | replaying the set |
| 2025-04-22 | [openmath-nemotron-14b](https://github.com/smg-project/bellwether/tree/main/fixtures/openmath-nemotron-14b) | nvidia/OpenMath-Nemotron-14B | OpenMath-Nemotron-1.5B, OpenMath-Nemotron-32B, OpenMath-Nemotron-7B | — | 328,662 | pending |
| 2025-04-22 | [openmath-nemotron-14b-kaggle](https://github.com/smg-project/bellwether/tree/main/fixtures/openmath-nemotron-14b-kaggle) | nvidia/OpenMath-Nemotron-14B-Kaggle |  | — | 328,662 | pending |
| 2025-04-22 | [videochat-r1-7b-caption](https://github.com/smg-project/bellwether/tree/main/fixtures/videochat-r1-7b-caption) | OpenGVLab/VideoChat-R1_7B_caption |  | `qwen2.5` | 328,662 | replaying the set |
| 2025-04-18 | [cosmos-reason1-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/cosmos-reason1-7b) | nvidia/Cosmos-Reason1-7B |  | `qwen2.5` | 328,662 | replaying the set |
| 2025-04-18 | [skycaptioner-v1](https://github.com/smg-project/bellwether/tree/main/fixtures/skycaptioner-v1) | Skywork/SkyCaptioner-V1 | xlangai/VideoAgentTrek-CUA-7B, xlangai/VideoAgentTrek-IDM-s1-7B, xlangai/VideoAgentTrek-IDM-s2-7B | `qwen2.5` | 576,772 | replaying the set |
| 2025-04-16 | [ui-tars-1.5-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/ui-tars-1.5-7b) | ByteDance-Seed/UI-TARS-1.5-7B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-04-15 | [opencodereasoning-nemotron-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/opencodereasoning-nemotron-7b) | nvidia/OpenCodeReasoning-Nemotron-7B | OpenCodeReasoning-Nemotron-1.1-14B, OpenCodeReasoning-Nemotron-1.1-32B, OpenCodeReasoning-Nemotron-1.1-7B, OpenCodeReasoning-Nemotron-14B, OpenCodeReasoning-Nemotron-32B, OpenCodeReasoning-Nemotron-32B-IOI | `qwen2.5` | 576,772 | replaying the set |
| 2025-04-09 | [academic-ds-9b](https://github.com/smg-project/bellwether/tree/main/fixtures/academic-ds-9b) | ByteDance-Seed/academic-ds-9B |  | — | 3,114 | pending |
| 2025-04-08 | [gemma-3-12b-it-qat-q4-0-unquantized](https://github.com/smg-project/bellwether/tree/main/fixtures/gemma-3-12b-it-qat-q4-0-unquantized) | google/gemma-3-12b-it-qat-q4_0-unquantized | gemma-3-27b-it-qat-q4_0-unquantized, gemma-3-4b-it-qat-q4_0-unquantized | — | 184,969 | pending |
| 2025-04-08 | [llama-3-1-nemotron-ultra-253b-cpt-v1](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-3-1-nemotron-ultra-253b-cpt-v1) | nvidia/Llama-3_1-Nemotron-Ultra-253B-CPT-v1 |  | `json` | 458,185 | replaying the set |
| 2025-04-07 | [baichuanmed-ocr-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/baichuanmed-ocr-7b) | baichuan-inc/BaichuanMed-OCR-7B | BaichuanMed-OCR-72B | `qwen2.5` | 576,772 | replaying the set |
| 2025-04-07 | [llama-3-1-nemotron-ultra-253b-v1](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-3-1-nemotron-ultra-253b-v1) | nvidia/Llama-3_1-Nemotron-Ultra-253B-v1 |  | `llama_nemotron` | 328,646 | replaying the set |
| 2025-04-06 | [swe-dev-32b](https://github.com/smg-project/bellwether/tree/main/fixtures/swe-dev-32b) | zai-org/SWE-Dev-32B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-04-06 | [swe-dev-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/swe-dev-7b) | zai-org/SWE-Dev-7B |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-04-02 | [llama-4-scout-17b-16e](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-4-scout-17b-16e) | meta-llama/Llama-4-Scout-17B-16E |  | — | 576,758 | pending |
| 2025-04-02 | [llama-4-scout-17b-16e-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-4-scout-17b-16e-instruct) | meta-llama/Llama-4-Scout-17B-16E-Instruct |  | `llama4` | 576,438 | replaying the set |
| 2025-04-01 | [llama-4-maverick-17b-128e-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-4-maverick-17b-128e-instruct) | meta-llama/Llama-4-Maverick-17B-128E-Instruct | Llama-4-Maverick-17B-128E-Instruct-FP8 | `llama4` | 576,438 | replaying the set |
| 2025-03-27 | [llama-xlam-2-8b-fc-r](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-xlam-2-8b-fc-r) | Salesforce/Llama-xLAM-2-8b-fc-r |  | `xlam` | 483,073 | replaying the set |
| 2025-03-27 | [xlam-2-1b-fc-r](https://github.com/smg-project/bellwether/tree/main/fixtures/xlam-2-1b-fc-r) | Salesforce/xLAM-2-1b-fc-r | xLAM-2-32b-fc-r, xLAM-2-3b-fc-r | `xlam` | 483,066 | replaying the set |
| 2025-03-26 | [granite-speech-3.2-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/granite-speech-3.2-8b) | ibm-granite/granite-speech-3.2-8b |  | — | 328,662 | pending |
| 2025-03-25 | [llama-xlam-2-70b-fc-r](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-xlam-2-70b-fc-r) | Salesforce/Llama-xLAM-2-70b-fc-r |  | `xlam` | 483,062 | replaying the set |
| 2025-03-24 | [deepseek-v3-0324](https://github.com/smg-project/bellwether/tree/main/fixtures/deepseek-v3-0324) | deepseek-ai/DeepSeek-V3-0324 | DeepSeek-Prover-V2-671B | `deepseek_v3` | 19,299 | replaying the set |
| 2025-03-24 | [deepseek-v3-0324-bf16](https://github.com/smg-project/bellwether/tree/main/fixtures/deepseek-v3-0324-bf16) | arcee-ai/DeepSeek-V3-0324-bf16 |  | `deepseek_v3` | 3,110 | replaying the set |
| 2025-03-22 | [qwen2.5-omni-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen2.5-omni-7b) | Qwen/Qwen2.5-Omni-7B | Qwen2.5-Omni-3B | `qwen2.5` | 328,662 | replaying the set |
| 2025-03-21 | [qwen2.5-vl-32b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen2.5-vl-32b-instruct) | Qwen/Qwen2.5-VL-32B-Instruct |  | `qwen2.5` | 328,662 | replaying the set |
| 2025-03-16 | [llama-3-3-nemotron-super-49b-v1](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-3-3-nemotron-super-49b-v1) | nvidia/Llama-3_3-Nemotron-Super-49B-v1 |  | `llama_nemotron` | — | awaiting fixtures |
| 2025-03-16 | [llama-3.1-nemotron-nano-8b-v1](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-3.1-nemotron-nano-8b-v1) | nvidia/Llama-3.1-Nemotron-Nano-8B-v1 |  | `llama_nemotron` | 416,859 | replaying the set |
| 2025-03-10 | [gemma-3-1b-it](https://github.com/smg-project/bellwether/tree/main/fixtures/gemma-3-1b-it) | google/gemma-3-1b-it |  | — | 184,969 | pending |
| 2025-03-08 | [stage2-internvideo2-1b-qwen2-5-7b-tome16-mlp](https://github.com/smg-project/bellwether/tree/main/fixtures/stage2-internvideo2-1b-qwen2-5-7b-tome16-mlp) | OpenGVLab/stage2-InternVideo2-1B-Qwen2_5-7B-tome16_mlp | stage2-UMT-Qwen2_5_1.5B-tome16_mlp | `qwen2.5` | 576,772 | replaying the set |
| 2025-03-08 | [stage2-umt-qwen2-5-7b-1m-tome16-mlp](https://github.com/smg-project/bellwether/tree/main/fixtures/stage2-umt-qwen2-5-7b-1m-tome16-mlp) | OpenGVLab/stage2-UMT-Qwen2_5_7B_1m-tome16_mlp |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-03-05 | [qwq-32b](https://github.com/smg-project/bellwether/tree/main/fixtures/qwq-32b) | Qwen/QwQ-32B |  | — | — | pending |
| 2025-03-04 | [llama-3.1-nemotron-8b-ultralong-1m-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-3.1-nemotron-8b-ultralong-1m-instruct) | nvidia/Llama-3.1-Nemotron-8B-UltraLong-1M-Instruct |  | `json` | 458,185 | replaying the set |
| 2025-03-04 | [llama-3.1-nemotron-8b-ultralong-2m-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-3.1-nemotron-8b-ultralong-2m-instruct) | nvidia/Llama-3.1-Nemotron-8B-UltraLong-2M-Instruct |  | `json` | 458,185 | replaying the set |
| 2025-03-04 | [llama-3.1-nemotron-8b-ultralong-4m-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-3.1-nemotron-8b-ultralong-4m-instruct) | nvidia/Llama-3.1-Nemotron-8B-UltraLong-4M-Instruct |  | `json` | 458,185 | replaying the set |
| 2025-02-24 | [phi-4-multimodal-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/phi-4-multimodal-instruct) | microsoft/Phi-4-multimodal-instruct |  | `plain` | 328,662 | replaying the set |
| 2025-02-21 | [arcee-blitz-caller-beta](https://github.com/smg-project/bellwether/tree/main/fixtures/arcee-blitz-caller-beta) | arcee-ai/arcee-blitz-caller-beta |  | `qwen2.5` | 324,160 | replaying the set |
| 2025-02-20 | [gemma-3-4b-it](https://github.com/smg-project/bellwether/tree/main/fixtures/gemma-3-4b-it) | google/gemma-3-4b-it | gemma-3-12b-it, gemma-3-27b-it | — | 184,969 | pending |
| 2025-02-20 | [shieldagent](https://github.com/smg-project/bellwether/tree/main/fixtures/shieldagent) | thu-coai/ShieldAgent |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-02-19 | [phi-4-mini-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/phi-4-mini-instruct) | microsoft/Phi-4-mini-instruct |  | `plain` | 328,664 | replaying the set |
| 2025-02-17 | [cogalign-internvl2-5-mpo-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/cogalign-internvl2-5-mpo-4b) | Salesforce/cogalign-internvl2_5-mpo-4b | cogalign-internvl2_5-mpo-1b | `qwen2.5` | 576,772 | replaying the set |
| 2025-02-17 | [cogalign-llava-ov-0-5b](https://github.com/smg-project/bellwether/tree/main/fixtures/cogalign-llava-ov-0-5b) | Salesforce/cogalign-llava-ov-0_5b |  | `plain` | 328,662 | replaying the set |
| 2025-02-17 | [granite-vision-3.2-2b](https://github.com/smg-project/bellwether/tree/main/fixtures/granite-vision-3.2-2b) | ibm-granite/granite-vision-3.2-2b |  | — | 328,662 | pending |
| 2025-02-10 | [oreal-32b-sft](https://github.com/smg-project/bellwether/tree/main/fixtures/oreal-32b-sft) | internlm/OREAL-32B-SFT |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-02-10 | [oreal-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/oreal-7b) | internlm/OREAL-7B | OREAL-32B | `qwen2.5` | 576,772 | replaying the set |
| 2025-02-10 | [oreal-7b-sft](https://github.com/smg-project/bellwether/tree/main/fixtures/oreal-7b-sft) | internlm/OREAL-7B-SFT |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-02-10 | [ovis2-4b](https://github.com/smg-project/bellwether/tree/main/fixtures/ovis2-4b) | ATH-MaaS/Ovis2-4B | Ovis2-16B, Ovis2-2B, Ovis2-34B, Ovis2-8B | `qwen2.5` | 576,772 | replaying the set |
| 2025-02-05 | [ultravox-v0-5-llama-3-1-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/ultravox-v0-5-llama-3-1-8b) | fixie-ai/ultravox-v0_5-llama-3_1-8b | ultravox-v0_5-llama-3_3-70b | `json` | 458,185 | replaying the set |
| 2025-01-30 | [virtuoso-small-v2](https://github.com/smg-project/bellwether/tree/main/fixtures/virtuoso-small-v2) | arcee-ai/Virtuoso-Small-v2 |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-01-28 | [mistral-small-24b-instruct-2501](https://github.com/smg-project/bellwether/tree/main/fixtures/mistral-small-24b-instruct-2501) | mistralai/Mistral-Small-24B-Instruct-2501 | Mistral-Small-3.1-24B-Instruct-2503, Devstral-Small-2505 | `mistral` | 184,975 | replaying the set |
| 2025-01-27 | [granite-vision-3.1-2b-preview](https://github.com/smg-project/bellwether/tree/main/fixtures/granite-vision-3.1-2b-preview) | ibm-granite/granite-vision-3.1-2b-preview |  | — | 328,662 | pending |
| 2025-01-27 | [virtuoso-medium-v2](https://github.com/smg-project/bellwether/tree/main/fixtures/virtuoso-medium-v2) | arcee-ai/Virtuoso-Medium-v2 |  | `qwen2.5` | 576,772 | replaying the set |
| 2025-01-26 | [qwen2.5-vl-7b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen2.5-vl-7b-instruct) | Qwen/Qwen2.5-VL-7B-Instruct | allenai/olmOCR-7B-0725, allenai/olmOCR-7B-0825, Qwen2.5-VL-3B-Instruct, Qwen2.5-VL-72B-Instruct | `qwen2.5` | 328,662 | replaying the set |
| 2025-01-23 | [qwen2.5-7b-instruct-1m](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen2.5-7b-instruct-1m) | Qwen/Qwen2.5-7B-Instruct-1M | Qwen2.5-14B-Instruct-1M | `qwen2.5` | 576,780 | replaying the set |
| 2025-01-20 | [deepseek-r1](https://github.com/smg-project/bellwether/tree/main/fixtures/deepseek-r1) | deepseek-ai/DeepSeek-R1 | DeepSeek-R1-Zero | `deepseek_v3` | — | awaiting fixtures |
| 2025-01-20 | [deepseek-r1-bf16](https://github.com/smg-project/bellwether/tree/main/fixtures/deepseek-r1-bf16) | arcee-ai/DeepSeek-R1-bf16 |  | `deepseek_v3` | 3,110 | replaying the set |
| 2025-01-20 | [deepseek-r1-distill-llama-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/deepseek-r1-distill-llama-8b) | deepseek-ai/DeepSeek-R1-Distill-Llama-8B | DeepSeek-R1-Distill-Llama-70B | `deepseek_v3` | 94,830 | replaying the set |
| 2025-01-20 | [deepseek-r1-distill-qwen-1.5b](https://github.com/smg-project/bellwether/tree/main/fixtures/deepseek-r1-distill-qwen-1.5b) | deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B | DeepSeek-R1-Distill-Qwen-7B, DeepSeek-R1-Distill-Qwen-14B, DeepSeek-R1-Distill-Qwen-32B | `deepseek_v3` | 94,830 | replaying the set |
| 2025-01-20 | [ui-tars-2b-sft](https://github.com/smg-project/bellwether/tree/main/fixtures/ui-tars-2b-sft) | ByteDance-Seed/UI-TARS-2B-SFT |  | `qwen2.5` | 328,662 | replaying the set |
| 2025-01-10 | [eagle2-2b](https://github.com/smg-project/bellwether/tree/main/fixtures/eagle2-2b) | nvidia/Eagle2-2B | Eagle2-1B | `qwen2.5` | 576,772 | replaying the set |
| 2025-01-09 | [swe-fixer-retriever-7b](https://github.com/smg-project/bellwether/tree/main/fixtures/swe-fixer-retriever-7b) | internlm/SWE-Fixer-Retriever-7B | SWE-Fixer-Editor-72B | `qwen2.5` | 576,772 | replaying the set |
| 2024-11-26 | [llama-3.3-70b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-3.3-70b-instruct) | meta-llama/Llama-3.3-70B-Instruct |  | `json` | 14 | replaying the set |
| 2024-09-26 | [llama-3.2-1b-instruct-fp8](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-3.2-1b-instruct-fp8) | RedHatAI/Llama-3.2-1B-Instruct-FP8 |  | `json` | 458,185 | replaying the set |
| 2024-09-18 | [llama-3.2-11b-vision-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-3.2-11b-vision-instruct) | meta-llama/Llama-3.2-11B-Vision-Instruct | Llama-3.2-90B-Vision-Instruct | `json` | 458,203 | replaying the set |
| 2024-09-18 | [llama-3.2-1b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-3.2-1b-instruct) | meta-llama/Llama-3.2-1B-Instruct | Llama-3.2-3B-Instruct | `json` | 458,185 | replaying the set |
| 2024-09-16 | [qwen2.5-0.5b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/qwen2.5-0.5b-instruct) | Qwen/Qwen2.5-0.5B-Instruct | EssentialAI/eai-distill-0.5b, Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct, Qwen2.5-7B-Instruct, Qwen2.5-14B-Instruct, Qwen2.5-32B-Instruct, Qwen2.5-72B-Instruct, Qwen2.5-Coder-0.5B-Instruct, Qwen2.5-Coder-1.5B-Instruct, Qwen2.5-Coder-3B-Instruct, Qwen2.5-Coder-7B-Instruct, Qwen2.5-Coder-14B-Instruct, Qwen2.5-Coder-32B-Instruct | `qwen2.5` | 576,772 | replaying the set |
| 2024-07-28 | [hermes-3-llama-3.1-8b](https://github.com/smg-project/bellwether/tree/main/fixtures/hermes-3-llama-3.1-8b) | NousResearch/Hermes-3-Llama-3.1-8B |  | `qwen2.5` | 324,160 | replaying the set |
| 2024-07-23 | [meta-llama-3.1-8b-instruct-fp8](https://github.com/smg-project/bellwether/tree/main/fixtures/meta-llama-3.1-8b-instruct-fp8) | RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8 |  | `json` | 458,188 | replaying the set |
| 2024-07-18 | [llama-3.1-8b-instruct](https://github.com/smg-project/bellwether/tree/main/fixtures/llama-3.1-8b-instruct) | meta-llama/Llama-3.1-8B-Instruct | fixie-ai/turntaking-pretraining-it-multilingual-3c, Llama-3.1-70B-Instruct, Llama-3.1-405B-Instruct, Meta-Llama-3.1-8B-Instruct, Meta-Llama-3.1-70B-Instruct, Meta-Llama-3.1-405B-Instruct | `json` | 458,185 | replaying the set |
| 2024-05-22 | [mistral-7b-instruct-v0.3](https://github.com/smg-project/bellwether/tree/main/fixtures/mistral-7b-instruct-v0.3) | mistralai/Mistral-7B-Instruct-v0.3 |  | `mistral` | 2 | replaying the set |
| 2024-03-11 | [c4ai-command-r-v01](https://github.com/smg-project/bellwether/tree/main/fixtures/c4ai-command-r-v01) | CohereLabs/c4ai-command-r-v01 |  | `command` | 2 | replaying the set |
| 2023-12-30 | [tinyllama-1.1b-chat-v1.0](https://github.com/smg-project/bellwether/tree/main/fixtures/tinyllama-1.1b-chat-v1.0) | TinyLlama/TinyLlama-1.1B-Chat-v1.0 |  | `plain` | 328,664 | replaying the set |
| 2023-12-05 | [llava-1.5-7b-hf](https://github.com/smg-project/bellwether/tree/main/fixtures/llava-1.5-7b-hf) | llava-hf/llava-1.5-7b-hf |  | — | — | pending |
<!-- models: end -->

Why the crate has a name: the community has spent years on many parser implementations, and none
of them is right the way we want it, SMG's own two crates included. Not right as working code;
right as a made thing. This crate is the attempt to write the one that is. Code here is a craft,
and "this can be better" is always a good enough reason for a change.

Rules this crate works under:

- It changes nothing outside `crates/symphony/`. It depends on other crates but never edits them;
  wiring it into the gateway is a separate step taken once recorded fixtures show parity.
- Formats are data. A format definition yields both the parser and the guided-decoding grammar;
  hand-written parsers are the exception and say why.
- Every format ships with fixtures recorded from the vendor's reference and the engines, replayed
  at many chunkings, and five property tests: conservation of bytes, prefix-stable arguments,
  chunking invariance, committed output stays committed, and token identity for markers.
- Every commit carries `Co-authored-by: Chang Su`, whose design this is.
