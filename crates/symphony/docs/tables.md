# Notes on the tables

Each table under `src/formats/` reads one family's output; its module doc says what the table reads,
names the recorded group and shows one turn. The notes here are the rest: what the family's template
writes around the markers, what the table decides beyond the others, what it leaves open, and the
bellwether issues those decisions wait on. A table whose module doc says everything has no section.

## Qwen3 (`qwen3`)

The definition is the table below; the `Engine` runs it, and decides everything the module doc of
`engine` lists. Two things are Qwen3's own:

- `calls + call_open = calls`: a new `<tool_call>` before the previous block closed ends the
  call that was open and starts the next.
- No row leaves reasoning on a call marker: Qwen3 closes its thought with `</think>` before a
  call, so a `<tool_call>` inside the thought is reasoning text.
- The turn opener is ChatML's `<|im_start|>assistant`.
- Under the tagged syntax with the value between the tags directly (`qwen3_tagged_direct`), MiMo
  V2.5's template writes a newline after `<tool_call>` and after `<function=…>` and the V2.6 line
  (Flash-RL, Pro-RL, Flash-MOPD, Pro-MOPD, Distill-Qwen-9B) writes none; the newline is the tags'
  framing either way, and a value's own bytes stay as written. Both lines' templates write the
  thought alike: every earlier turn opens with `<think>`, closed at once when it has no thought,
  and the generation prompt leaves the model to write `<think>` (`<think></think>` with thinking
  off): the same rows read both, as the recorded sets of the four groups show.
- The table carries its template's two newlines after the thought's close (`</think>\n\n` before
  the content or the first call) as its thought layout, so a forced call written where the close
  left the engine begins with them and not with `<tool_call>` (`grammar`); a prompt with thinking
  switched off has written them itself (`</think>\n\n` at its end), and the tag owes none. MiMo's
  template writes what follows right after the close, and `qwen3_tagged_direct` carries none. The
  NVIDIA Nemotron 3 groups (Nemotron 3, 3.5 Lightning, Labs 3, Cascade 2, Cosmos3 Edge) and Step
  3.5 Flash read with `qwen3_tagged` but write one newline there (`</think>\n<tool_call>`): their
  entries in `groups.json` carry the one newline as the group's `after`, which replaces the
  table's, the close kept (`registry`). The Nemotron 3 groups' thinking-off prompt ends with the
  bare `<think></think>`, so the newline stays the tag's; Step 3.5 Flash's prompt always opens the
  thought.
- Between two calls the Qwen3 and Qwen 3.5 templates write one newline
  (`</tool_call>\n<tool_call>`), which the table's layout carries too (`between_calls`): the tag
  of a required turn that may hold several calls takes the calls, that newline after each once,
  twice or not at all, and no other text (`grammar`). A group's `after` does not replace it. The
  NVIDIA Nemotron 3 groups' templates write the same one newline; the LFM3 templates and d1-2B's
  write two (`</tool_call>\n\n<tool_call>`), and Step 3.5 Flash's and Step 5 Preview's write
  nothing (`</tool_call><tool_call>`): the tag takes both, since the newline may stand twice or
  be left out. The fixture test
  `every_recorded_models_text_between_two_calls_is_one_its_tag_takes` reads every recorded
  group's rendering against this and names the groups that write nothing or two newlines; it
  reads the same of every table whose layout says such a text and whose calls each stand in a
  tag of their own built from the table's markers (a tag written from the layout begins a call
  with its lead, which holds the call's name).
- The other tables whose calls each stand in a tag of their own say that text too, as their
  recorded turns write it. One newline: `qwen2.5`, `glm4`, `ling`, `longcat`, `seed_oss`, `dots3`
  and `minicpm5`. Nothing: the direct placement (`qwen3_tagged_direct`), `glm`, `gemma4`,
  `function_gemma`, `iquest` and `mistral_v13` (which has no close of its own, so the fixture
  test cannot read it). `inkling` and `inkling2` say none and keep the tag that opens in free
  text: between two calls of their recorded turns stands a message's opener and the next call's
  name, which is no fixed text. A table whose calls stand in one block writes that text inside
  the block (`docs/grammar.md`).

The tests here are the engine's as much as this format's: they were written against the hand-written
parser this table replaced, and hold the table to the same events.

## Ripple (`ripple`)

The markers are Qwen3's under the JSON syntax: an optional thought between `<think>` and
`</think>` that the model opens itself, each tool call between `<tool_call>` and `</tool_call>`
as one JSON object with `name` and `arguments`, everything else content. The turn opens with
`<|im_start|>assistant`.

What sets the table apart from `qwen3` is how the family reads a marker out of its place:

- A call's marker inside a thought the model did not close ends the thought and opens the call.
  `qwen3` reads the whole call as thought text, so the call is lost.
- A second `<think>` inside the thought is dropped where it stands. `qwen3` shows it as thought
  text.

Everything else reads as under `qwen3`: a `</think>` in the content stays content, a call with no
`arguments` member takes an empty object, and a turn with no thought is content.
The structural tags write a turn as under `qwen3` too: the table carries the layout `qwen3` gives
the checkpoint.

## Step 5 (`step5`)

The markers are Qwen 3.5's under the tagged syntax: a thought between `<think>` and `</think>`
(opened by the generation prompt), each tool call between `<tool_call>` and `</tool_call>` as
`<function=NAME>` with `<parameter=KEY>` values on their own lines, everything else content. The
turn opens with `<|im_start|>assistant`.

What sets the table apart from `qwen3` under the tagged syntax:

- The template writes nothing (`""`) between `</think>` and the content or the first call, so the
  table carries that empty `after` in its own layout and forced-call / JSON-answer structural tags
  never inject `\n\n` after `</think>`.
- A `<tool_call>` inside a thought the model did not close ends the thought and opens the call
  (matching SGLang's `Step5Detector`), rather than swallowing the call as thought text.

Everything else reads as under `qwen3` with tagged calls: a `</think>` in the content stays
content, a call with no parameters takes an empty object, and a turn with no thought is content.

## DeepSeek V4.1 (`deepseek_v4_1`)

What this table says beyond the Qwen ones:

- **Two states for the calls.** `calls` is the template's wrapping between invokes (a newline,
  dropped; anything else malformed), and `invoke` is one call's arguments, read by the
  attributed assembler with DSML's tags (`tagged::attributed`,
  `Tags::DSML`), the `string` attribute typing each value. A block with several invokes gives
  several calls, each with its own index, through the same two rows.
- **The invoke tag's opening is the terminal** that enters the arguments state, so the
  assembler starts inside the function's name; the closing tag is the terminal that leaves it,
  and the call's end carries its bytes. A second invoke before the first closed ends the first
  and starts the second (`invoke + invoke_open = invoke`), and the block's close ends an invoke
  still open (`invoke + calls_close = content`), so the call closes into an object and the
  prose after the block stays prose.
- **A calls block ends the thought** (`reasoning + calls_open = calls`), as the design's table
  and SMG's V4.1 reasoning parser have it; the recorded outputs close the thought first.
- **The prompt opens the thought.** The template ends the generation prompt with `<think>`, and
  an empty thought writes `</think>` at once, so most recorded outputs start with
  `</think>\n\n`; the engine's prompt replay puts the output inside the thought first. The
  turn opener is `<｜Assistant｜>`, so a marker quoted in an earlier turn moves nothing. A tool
  result renders as a user turn, and the model's turn after it opens with `<｜Assistant｜>` and
  the thought opened or closed (thinking mode, chat mode), so the output always starts in a stay
  of its own.
- **An invoke written outside a block is the call** (`content + invoke_open = invoke`), as under
  V4's table (its section): the serving engines' parsers for this spelling read it so as well, and
  the gateway's older `deepseek_v41` parser did already.
- **An invoke's arguments may be one JSON object** (`Tags::DSML.json_arguments`), as under V4's
  table (its section), which says why.
- **The block's opener is the blank line and the tag.** The template writes two newlines between
  a message's content and its calls block, and the family's reference parser (the checkpoint's
  `encoding` module) looks for the block as `\n\n<｜DSML｜ calls`, reading the content up to
  there and otherwise as written: a blank line inside the content, a third newline or a space
  before the block's blank line, and whitespace at the turn's end stay. The table spells the
  opener the same way, as a second terminal beside the bare tag, so the blank line leaves with
  the tag wherever the block opens (after a text preamble, after the thought's close, at a chat
  turn's start, after a tool result), whole and streamed alike: the scanner takes the longer
  marker where the blank line stands and holds a newline that may begin it. The bare tag still
  opens a block written without the blank line, as it did; what precedes it is content. The V4
  and V3.2 tables spell their openers the same way (their sections); the legacy `deepseek_v41`
  parser strips exactly this blank line too.

## DeepSeek V4 (`deepseek_v4`)

The DSML spelling before V4.1's: no space after the sentinel (`<｜DSML｜invoke name="…">`,
`<｜DSML｜parameter name="…" string="…">`) and `tool_calls` for the block's name. The table is V4.1's
with those terminals and `Tags::DSML_V4`; the V4.1 spelling is content under it, as this one is under
V4.1's, and the registry reads each checkpoint with its own. Beyond that:

- **A calls block ends the thought** (`reasoning + calls_open = calls`), as V4.1's table has it, and
  as the forced-call tag this table writes allows when the prompt leaves the thought open: the free
  text before the block may close the thought or not, so the engine may write the block before
  `</think>`, and the table reads the call it forced. The family's reference encoder renders the close
  first and its parser refuses a block inside the thought; the gateway's legacy reasoning parser for
  this checkpoint ends the thought on `</think>` alone, so a block inside it stays in the thought
  there; this table reads the call.
- **The block's opener is the blank line and the tag.** The template writes two newlines before
  the block (what this table's forced-call tag writes too, `Tags::DSML_V4.before_block`), and the
  family's reference parser (the model repository's `encoding` module) looks for the block as
  `\n\n<｜DSML｜tool_calls`, reading the content up to there and otherwise as written: a blank
  line inside the content, a third newline or a space before the block's blank line, and
  whitespace at the turn's end stay. The table spells the opener the same way, as a second
  terminal beside the bare tag, so the blank line leaves with the tag wherever the block opens
  (after a text preamble, after the thought's close, at a chat turn's start, after a tool result,
  in a turn the prompt leaves unopened), whole and streamed alike: the scanner takes the longer
  marker where the blank line stands and holds a newline that may begin it. The bare tag still
  opens a block written without the blank line, as it did; what precedes it is content (the
  legacy parser trims those newlines too). The prompt ends with `<think>` in thinking mode and
  with `</think>` right after `<｜Assistant｜>` in chat mode, so the replay starts the output inside
  the thought or in the content. bellwether records the group's hand-written sets through the
  engine's copy of the encoder (V4-Pro shares the group and replays its sets under its own row):
  28 parse cases, sixteen common and twelve turns, which the corpus harness
  (`tests/bellwether_parse_fixtures.rs`) replayed from bellwether's record tree every one bitwise
  but the listed reasoning probe (bellwether #16). The fixture pin holds that record (V4-Flash's 28
  cases and V4.1-Flash's 28, where it held sixteen earlier common cases of V4.1-Flash and no set
  of V4-Flash), and the pinned harness replays it.
- **An invoke written outside a block is the call** (`content + invoke_open = invoke`), as the
  serving engines' own parsers for the family read it: their state machines start a call at the
  invoke's opener from the content as from the block, and their detectors accept a bare invoke
  where no block opened. The family's reference encoder refuses such a completion outright (its
  parser reads the content up to the block's opener and then asserts that no DSML token stands in
  the content), so it reads neither a call nor content there. Before this row the table kept the
  invoke as content, its two tags counted as markers out of place: the one reading no reference
  gives, and the call was lost. Seen live once in several hundred answers to one prompt, an invoke
  written after `:tool` in place of the block's opener, which streamed as 37 content deltas of
  markup before the model wrote the call again inside a block; with the row, that output is the
  model's text (`\n\n:tool\n`) and two calls, which is what the engines' own servers deliver for
  it. The invoke's close leads into the block's wrapping state, as a block's invoke does: a second
  bare invoke is the next call, a block opener met there is wrapping (`calls + calls_open = calls`,
  the blank-line spelling too), as it is to the engines' machines, whitespace after the call is the
  template's, prose after it is text between calls (`Malformed { TextBetweenCalls }`, shown as
  content by the chat adapter where the engines drop it), and the model's end of output there
  closes nothing. The structural tag is unchanged: the grammar takes the block from a row into the
  invoke from the wrapping state alone, so a forced call is still written as the block.
- **An invoke's arguments may be one JSON object** in place of the parameter tags
  (`Tags::DSML_V4.json_arguments`; `docs/assemblers.md`, the attributed assembler), as one serving
  engine's own parser for the family reads it: that parser takes the object as the call's
  arguments, as written, and the structural tag the engine builds for a call writes the object
  between the invoke tag and its close, so an engine that constrains a call that way gets the
  shape back. The family's reference encoder writes parameter tags alone and its parser refuses
  the shape (`Tool name format error`), so it reads no call there. Before, the table read the call
  with no arguments (`arguments: ""`), where the gateway's legacy `deepseek_dsml` parser passed the
  object on. The structural tag this table writes is unchanged: a forced call is still written
  with parameter tags.
- **A turn the prompt leaves unopened starts inside the thought.** The template writes
  `<｜Assistant｜>` and the thought's opener after a user message, and after a system message that
  ends the conversation or that an assistant turn follows (a coding agent's environment notes and
  its notes after tool results take the opener); a system message a latest reminder follows stays
  bare, and the checkpoint's own encoder file opens the turn after user and developer turns only,
  so a prompt can still have no opener for the model's turn, and the model, which thinks unless
  told not to, writes its thought and `</think>` as it would after `<｜Assistant｜><think>`. The table
  names the thought as the state an unopened turn starts in, with `<｜end▁of▁sentence｜>` as the end of
  a turn the model wrote: a prompt with no opener, or whose last opener's turn ended, starts the
  output in the thought, and nothing of it is replayed (an earlier turn's markers and a `</think>`
  quoted in a tool result move nothing). Where such a prompt ends with `<｜end▁of▁sentence｜>` itself,
  the engine keeps and reads that marker alone, under every variant of the table a request reads
  with. A prompt that is the thought's markers with no opener
  before them is such a prompt too: the corpus replay feeds the turn opener before the template's
  tail for this reason (the tail alone read a thinking-off turn's text as reasoning; the gateway
  replays the whole prompt and never meets it). The legacy reasoning parser for this checkpoint starts
  inside the thought whenever the request leaves thinking on, whatever the prompt; the two agree
  on this shape. The V4.1 template opens the turn after a mid-conversation system message too, so
  its table meets no unopened turn. The table is pinned against the turns the
  family's reference encoder (the model repository's `encoding` module) renders for a tool-calling
  conversation, each read as the encoder's own parser reads it: every kind of value, two invokes in
  one block, a call after content, and an invoke with no parameters, which the encoder writes with
  an empty line inside and the table reads as `{}`.

## DeepSeek V3.2 (`deepseek_v3.2`)

DSML as V4 spells it, with `function_calls` for the block's name: the table is V4's with the block's
two terminals changed and the same `Tags::DSML_V4` for the invoke and parameter tags, so what the
V4 section says of the format holds here (a calls block ends the thought; an invoke written outside
a block is the call; an invoke's arguments may be one JSON object; the blank line before
the block is the opener's, `\n\n<｜DSML｜function_calls>` beside the bare tag, as the encoder's
parser reads it; the prompt ends with `<think>` or `</think>` right after `<｜Assistant｜>`), with two
exceptions at the turn's start. The table has no unopened row, and must not take V4's: the encoder
writes `<think>` or `</think>` after every user message and after every tool result, so the turn
is never left unopened, and after a tool result `<｜end▁of▁sentence｜>` follows the last
`<｜Assistant｜>`, which V4's row would read as an unopened turn and start in the thought (in chat
mode the answer would then read as reasoning; the `chat_after_result` assertion of
`the_prompt_decides_where_the_output_starts` guards it). And the table names no turn opener but
the four tails the encoder writes before the model's turn, as turn anchors (`<｜Assistant｜>` and
`</function_results>` with two newlines, each followed by `<think>` or `</think>`): the replay
starts after the last of them, in the state it names, so the turn's earlier block and the tool
result's text are not walked (a DSML marker quoted in a result moves nothing), and the blank line
the model writes before a block after a tool result leaves with the block's opener, as at the
turn's start and after a preamble, as the encoder's parser reads it.
Beyond that:

- **The checkpoint ships an encoder, not a chat template.** The repository's `encoding` module
  renders the prompt and reads a completion, and the gateway's own renderer for the family is a
  port of it. After a tool result the encoder writes `<function_results>` blocks inside the same
  assistant turn and opens the thought again (`</function_results>`, two newlines, `<think>`; or
  `</think>` in chat mode), the tails the table anchors the turn at, so the output starts inside
  the thought, or in the content, as the tail says.
- **Each DSML checkpoint reads with its own table.** The V4.1 spaced tags are content under this
  table and this block is content under V4.1's. The V4 spelling shares this table's invoke and
  parameter tags and differs in the block's name alone, so a block in that spelling here, or this
  block under V4's table, is the foreign opener as content, its invokes as calls (invokes met
  outside a block the table knows) and the foreign close as text between calls, as the serving
  engines' own parsers for either spelling read it. The registry reads V3.2,
  V3.2-Speciale and V3.2-Exp here (the Exp checkpoint's own template writes the earlier V3.1
  spelling, but the engine renders its architecture through the V3.2 encoder, and bellwether
  records it so), the V4 checkpoints with theirs, and the `deepseek32` alias takes a deployment
  that names the older parser to this table.
- **A string value that holds a closing tag is two parameters.** DSML writes a string raw, so a
  value holding `</｜DSML｜parameter>` and another parameter's opening tag reads as two parameters,
  to the encoder's own parser (it splits at the first closing tag) and to this table alike; the
  format has no escape for it.
- **The forced-call tag writes this block**: the V4 tag with `function_calls` in the block's two
  terminals, byte for byte otherwise.

The module's tests pin the turns the encoder renders where this table reads them its own way,
each read as the encoder's own parser reads it: one call with a string and a number value, at
every cut, and once each a thought and an answer, a calls block inside the thought, a closing tag
inside a string value, and the turn after a tool result in thinking and in chat mode. The other
shapes of a tool-calling conversation (two calls in one block, a call after content, a call with
no parameters, every kind of value, non-ASCII text) are hand-written cases of bellwether's sets,
which its recorder renders through the engine's copy of the encoder (V3.2 and V3.2-Speciale as one
group, V3.2-Exp as its own): 19 parse cases a group, eleven common and eight turns, which the
corpus harness (`tests/bellwether_parse_fixtures.rs`) replayed from bellwether's record tree every
one bitwise. The fixture pin holds that record (19 cases each for V3.2 and V3.2-Exp, where it held
three earlier cases of V3.2-Exp and no set of V3.2), and the pinned harness replays it. The nine
cases whose message carries a thought are not
recorded: the encoder's chat-mode
default renders none for a request that leaves the thinking switch alone, and the recorder
refuses a reference the rendered turn does not carry. What the table leaves open: the live
reading against the engine's own server.

## DeepSeek V3.1 (`deepseek_v3.1`)

What the table says beyond the DSML ones:

- **The same four rows around the block, another call syntax.** `calls` is the template's wrapping
  between `<｜tool▁call▁end｜>` and the next `<｜tool▁call▁begin｜>` (the template writes nothing
  there; whitespace dropped, anything else malformed), and `call` is one call read by the named
  arguments assembler (`json::named_arguments`): the tool's name up to `<｜tool▁sep｜>`, taken as
  written, then the arguments object alone. The call's close is its own terminal, so the object's
  bytes end at the object and `<｜tool▁call▁end｜>` is wrapping; a new `<｜tool▁call▁begin｜>` before
  the close ends the call that was open and starts the next, and the block's close ends a call
  still open, as the DSML tables have it.
- **A calls block ends the thought** (`reasoning + calls_open = calls`), as the V4 table reads it;
  the template closes the thought before the block.
- **The prompt opens or closes the thought.** The template ends the generation prompt with
  `<｜Assistant｜><think>` when the request thinks and `<｜Assistant｜></think>` when it does not,
  and writes no generation prompt after a tool result: the output then starts where the previous
  turn's `<｜Assistant｜>` leads, which is content once its block has closed. The turn opener is
  `<｜Assistant｜>`, so a marker quoted in an earlier turn moves nothing.
- **The recorded set holds no call.** The template concatenates a call's arguments as a string,
  and bellwether's corpus holds them as an object, so the recorder refused every call case of
  `deepseek-v3.1`: the content sets replay; the calls stand on the turns the template renders
  with string arguments, held in the module's tests at every cut, as the V4 table stands on its
  encoder's turns.

- **A forced call's tag is the block around the calls the table reads.** `Format::grammar` writes
  the block's ways in (`<｜tool▁calls▁begin｜>` from the turn's own state, or `</think>` first from
  the thought; the first alone behind a lead that writes that close itself; where blocks stand
  back to back, that close once, before the first block alone; `docs/grammar.md`)
  around one or more calls, each `<｜tool▁call▁begin｜>`, the tool's name,
  `<｜tool▁sep｜>`, the arguments the tool's schema accepts and `<｜tool▁call▁end｜>`, with nothing
  between the calls, and the block's close: the same rows the table reads a call by, written from
  the named-arguments syntax as the tagged syntaxes' calls are (`docs/grammar.md`). On an engine
  whose grammar starts after its reasoning parser has seen `</think>`, a thinking answer keeps its
  thought and the forced call follows it in the model's own syntax; a prompt with the thought
  closed takes the block at once. Before the builder saw through the block, the gateway handed a
  forced or required request to its older path, whose JSON-schema constraint made the model write
  the bare arguments (or the list of calls) and whose parsers read the answer; the module tests
  pin how the table reads those bytes (a thought and JSON content, no call) beside the tag's
  shape.

What the table leaves open: the recorded set's calls (the recorder refused them, above) and the
live reading of a conversation on an engine beyond the forced call, owed with the family's weights.

## DeepSeek V3 (`deepseek_v3`)

The spelling before V3.1's, the gateway's older `deepseek` parser's: no thought in the template
(the table reads one all the same, below), the call's opener
is `<｜tool▁call▁begin｜>function<｜tool▁sep｜>` (the call's type before the separator, which the
template writes from the message and every message writes as `function`), the name runs to the
`json` fence the template opens on the next line, and the fence's close with `<｜tool▁call▁end｜>`
is the terminal that leaves the call. Beyond that:

- **The newline before the fence's close is wrapping**, dropped as whitespace after the object, and
  so is the newline the template writes before every call after the first. A fence closed without
  `<｜tool▁call▁end｜>` right after it is not a terminal: the bytes stay in the call as malformed
  text until the next opener or the block's close, as the older parser's pattern would not have
  read them either.
- **A thought the template never writes.** V3's template has no thinking switch, yet the table
  keeps the thought rows (`<think>` opens it, `</think>` closes it, a calls block ends it) because
  the checkpoints that share the call spelling and write a thought read with it: the DeepSeek R1
  line, by id, and the gateway's older pairing `deepseek` + `deepseek_r1` under the `deepseek`
  alias. The thought must never land in the content. The cost is a V3-0324 output that spells
  `<think>` itself, which the reference keeps as content and the table reads as a thought; the
  recorded sets hold none.
- **The R1 line is this table by id.** The templates of DeepSeek-R1, R1-Zero, the six distills,
  R1-0528 and R1-0528-Qwen3-8B, and the bf16 mirror of R1, render V3's calls block from the history
  (`function<｜tool▁sep｜>`, the name, the `json` fence) and declare no tool, and keep an assistant
  message from its `</think>` on. They differ in the generation prompt alone: R1's, R1-Zero's and the
  distills' end in `<think>` and a newline after `<｜Assistant｜>`, so the output starts inside the
  thought and the prompt's replay puts it there; R1-0528's, R1-0528-Qwen3-8B's and the bf16
  mirror's end at the header, and the model writes `<think>` itself. The recorded sets (R1-0528, R1-0528-Qwen3-8B, the bf16
  mirror, Distill-Qwen-1.5B, Distill-Llama-8B) hold content alone, as the templates render a
  message, and replay bitwise; the thought's two openings are held by the module's tests. Under
  `--parser symphony` the ids select this table, so a deployment that named only the
  `deepseek_r1` reasoning parser reads with the table by its model id; the reasoning parser's
  name alone selects no table (it reads only a thought, and a table that reads V3's calls under
  that name would be a wider reading than the name says), which an operator serving an R1 under an
  opaque name settles by naming the table on both flags.
- **The recorded set holds no call**, for the reason given under V3.1; the calls stand on the turns
  the template renders, held in the module's tests at every cut.
- **A forced call's tag writes the block**, from the same rows as V3.1's: each call is
  `<｜tool▁call▁begin｜>function<｜tool▁sep｜>`, the tool's name and the fence the template opens,
  the arguments the tool's schema accepts, then the fence's close with `<｜tool▁call▁end｜>` right
  after the object (the template puts a newline between them, which the table drops as wrapping
  either way), between the block's ways in and its close, with the template's newline before
  every call after the first (`CallSyntax::NamedArguments::between_calls`). Where blocks stand
  back to back, `</think>` stands once, before the first block alone. The fence is ordinary
  text, so the free text before the calls (a thought the prompt opened) may still hold a fenced
  draft of the arguments: only the table's terminals are kept out of it. Not yet read live on an
  engine.
- **The tool outputs are a state of their own.** The template writes the turn opener after a
  user message only, so after a tool result the prompt's replay walks the call turn, and the R1
  distills' template writes `<｜tool▁calls▁end｜><｜end▁of▁sentence｜>` after the second call and
  later only, so a turn with one call ends with neither: without a row for the outputs the walk
  stayed in the block and the next turn read as wrapper text. `<｜tool▁outputs▁begin｜>` and
  `<｜tool▁outputs▁end｜>` are terminals, and the outputs between them a state entered from the
  block or from content and left for content, with no other row; the inner `<｜tool▁output▁begin｜>`
  enters it from content, and from the thought, as well, since R1's, R1-Zero's, the bf16 mirror's
  and the distills' templates write the outer opener, like `<｜Assistant｜>`, for the conversation's
  first tool turn only (R1-0528's and R1-0528-Qwen3-8B's reset them every tool turn, as V3-0324's
  does), so a later turn's text is walked from that first opener in content, where an unbalanced
  `<think>` quoted in a user's question or a call's arguments opens the thought. Nothing quoted inside a tool's
  output moves the walk (a `<think>` or a calls opener in a result's text stays there), and the
  close starts the answer with nothing begun, for every template that ends its block as much as
  for the distills' one-call turn, so whitespace alone ahead of its thought or call is held, not
  shown, and the model's own `<think>`, or one the client prefilled (`continue_final_message`),
  opens the thought from content as it does after `<｜Assistant｜>`. Bellwether's R1-line sets hold
  content alone, so the module test pins the one-call history as that template renders it, the
  quoted markers, the held lead, and the prefilled thought.

## GLM 4.5 and 4.6 (`glm4`)

The template writes a newline before the thought, before the content and before every call, and
strips the content's edges, so those newlines are the model's to write and reach the content stream;
whose they are is bellwether #17's question, as for Qwen3.

The table carries its template's newline after the thought's close (`</think>\n` before the content
or the first call) as its thought layout, so a forced call written where the close left the engine
begins with it and not with `<tool_call>` (`grammar`); a prompt with thinking switched off ends with
the bare `<think></think>`, so the newline stays the tag's to write. A `<tool_call>` inside the
thought stays thought text, as for Qwen3.

## MiniMax M2 (`minimax_m2`)

The prompt opens the thought (`]~b]ai\n<think>\n`, whatever the request says: the template has no
thinking switch), and a turn opens with `]~b]ai`, so the prompt's replay starts there. The template
writes the thought as `<think>\n`, the reasoning, `\n</think>\n\n`, then the content, then
`\n<minimax:tool_call>\n`, each invoke as `<invoke name="NAME">\n`, each parameter on its own line,
`</invoke>\n`, and the block's close; the newlines around the thought and before the block are the
model's to write and reach the reasoning and content streams (bellwether #17's question, as for
Qwen3), the ones inside the block are its wrapping.

A deployment whose model the registry does not list names this table by its own name: the
gateway reads the family's name, `minimax`, with the M3 table there. A model of this line the
registry lists keeps this table behind the family's name alone.

## MiniMax M3 (`minimax_m3`)

What this table says beyond the DSML one:

- **An ignored terminal.** The template writes `]<]minimax[>[` before `<tool_call>`, before
  every tag inside an invoke and before `</tool_call>`; it is one token, and it never stands
  inside prose. The table ignores it: the engine drops it in every state and moves nowhere,
  and inside an invoke its bytes keep their place among the invoke's.
- **The model writes the thought, or closes an empty one.** The template renders an assistant
  turn as `<mm:think>…</mm:think>` when it has reasoning and as `</mm:think>` alone when it has
  none, and its generation prompt adds nothing in its default mode (`thinking_mode` unset or
  `adaptive`), so an output starts with one or the other. The table starts in a `start` state
  whose text is content: `<mm:think>` there opens the thought and `</mm:think>` there closes
  the empty one, both dropped; later in the content both are text. With `thinking_mode` set,
  the generation prompt ends with `<mm:think>` (`enabled`) or `</mm:think>` (`disabled`) after
  the turn opener `]~b]ai\n`, and the replay puts the output inside the thought or in content.
- **MiniMax-M3.1-Flash reads with the table.** The same tokenizer, special tokens, think tags,
  separator and XML call tree. Its template writes an effort tag in the system block and has
  no `thinking_mode` branch, so its generation prompt adds nothing and the output starts in
  `start`, as in the primary's adaptive default.
- **A calls block ends the thought** (`reasoning + calls_open = calls`), as the design's table
  has it; the recorded outputs close the thought first.
- **A forced call admits the thought first, and the separator.** The structural tag for a forced
  or required call opens with the thought, or the bare `</mm:think>` of an empty one, or nothing,
  then the separator the template writes before `<tool_call>`, optional, then the block; the
  block without the separator, which the grammar forced until now, stays valid. With the thought
  left open by the prompt, free text comes first instead, the thought's close behind it, once or
  not at all, where the request owes the call (`docs/grammar.md`).
  A JSON answer's tag (`response_format`) is led the same way. That shape serves the adaptive
  default, whose generation prompt has no marker. Under `thinking_mode: disabled` the
  generation prompt ends with `</mm:think>`: the template closed the thought in the model's
  place (`Format::thought_closed`), and a forced or required call is written at once, the block
  alone, with no thought and no second close before it. The `auto` tag admits the thought, or a
  second close, in both, and an answer that writes one with thinking off reads back as content,
  as the legacy parser's tag has it. A JSON answer's grammar takes no closed reading
  (`Format::answer_grammar_for`): asked as on a prompt with no marker it admits them too, and
  a thought written there comes back as content that no longer parses as the JSON the request
  asked for (a second close alone the reader drops). A caller that read the
  prompt closed asks the answer as after the thought (`reasoning_open` with
  `GrammarStart::AfterReasoning`) and gets the schema alone, as the gateway does.
- **Two states for the calls, as for DSML:** `calls` is the template's wrapping (a newline after
  `<tool_call>` and after `</invoke>`), `invoke` one call's arguments, read by the XML assembler
  (`tagged::xml`); a second invoke before the first closed ends the first,
  and the block's close ends an invoke still open.
- **A block's closer behind the separator, outside a block, is dropped.** `</invoke>` or
  `</tool_call>` with the separator right before it, in the content before, between or after
  blocks, is the template's markup the model left there: dropped with the separator, the text
  around it kept (`Hello ]<]minimax[>[</invoke>world` reads `Hello world`), and nothing counted.
  Without the separator right before it the closer is the answer's text, a marker out of place,
  and inside the thought it is the thought's text. A request that shows call markup (no tools,
  `tool_choice: none`) keeps the closer as the model wrote it. The other markers out of place
  keep that rule, `</mm:think>` after text among them.

## Step 3 (`steptml`)

The prompt opens the thought (`<|BOT|>assistant\n<think>\n`, whatever the request says: the template
reads no thinking switch), and a turn opens with `<|BOT|>assistant\n`, so the prompt's replay starts
there. The template's system text spells the calls to the model as `<｜tool_calls_begin｜>\n`, each
call as `<｜tool_call_begin｜>\nfunction<｜tool_sep｜>`, one `<steptml:invoke name="NAME">` with each
parameter as `<steptml:parameter name="KEY">`, the value and `</steptml:parameter>` on the same line,
`</steptml:invoke><｜tool_call_end｜>\n`, and the block's close. The table reads a call's opener as
one terminal up to the quote of the name, in the template's spelling and with `function` right
behind `<｜tool_call_begin｜>`, as the tests of the older `step3` parser write it; white space between
the tags and between the calls is the block's wrapping. A value is typed by what the request's tool
declares, as MiniMax M2's is: the older parser typed a value by its look, so a declared string
`75001` came out as a number.

What it leaves open: bellwether records the group's renders and no output of the model, so the
table stands on the template and on the older parser's tests, not on a recorded turn. The template
renders an earlier call's opener as `<｜tool_call_begin>｜>`, a spelling the table does not read. The
structural tag derived from the table writes no newline after a `<｜tool_call_end｜>`, between the
calls or before `<｜tool_calls_end｜>`, where the template writes one after each.

## Kimi K3 (`kimi_k3`)

What this table says beyond the DeepSeek one:

- **The turn itself is a state.** Between the regions there is nothing: the template writes
  the regions back to back, and the end-of-turn tag after the last. `message` is that
  wrapping, so a byte there is `Dropped { Wrapper }` when it is whitespace and `Malformed`
  otherwise, and it is the state the turn opener leaves the engine in. Content is only what the
  `response` region holds, every byte of it; the recorded answers match it exactly.
- **Two states for the calls**, as for DSML: `tools` is the wrapping between calls, and `call`
  is one call's arguments, read by the attributed assembler with Kimi's tags (`tagged::attributed`,
  `Tags::XTML`).
  The call tag's opening is the terminal that enters `call`, so the assembler starts inside the
  function's name; the call's closing tag leaves it, and the call's end carries its bytes. A
  second call before the first closed ends the first (`call + call_open = call`), and the
  block's close ends a call still open (`call + tools_close = message`).
- **The end-of-turn tag ends whatever is open.** When its opening atom is an actual structural
  token, `<|close|>message<|sep|>` ends the region from any state and returns to `message`: a
  thought or an answer cut by it is closed, a call is closed into its object, and the tag
  itself is dropped as wrapping. The same holds for a region's opening inside the thought
  (`reasoning + response_open = content`, `reasoning + tools_open = tools`) and for a tools
  block opened inside the answer (`content + tools_open = tools`): the region ended, however
  the model left it. These recovery rows remain valid for real structural tokens.
- **Spelling is not token identity.** Ordinary token pieces can spell the same bytes inside
  reasoning examples or JSON strings. A tokenized caller can bind the declared
  `<|open|>` and `<|close|>` atoms to its vocabulary and supply their byte origins before
  feeding the text. Only those origins authorize these framing transitions and XTML argument
  delimiters; an ordinary-token lookalike stays in its current channel or argument value. No quote-state heuristic is used: a genuine
  structural token still frames a transition after unmatched quotes or prose. Text-only
  callers, and a caller without a complete vocabulary binding before output, retain the
  existing string-marker behavior. Once bound, missing counting spans cannot change modes.
- **The answer's closer ends a thought too.** On about 1 % of very long turns the model writes
  its reply straight into the prefilled thought and closes it with `<|close|>response<|sep|>`,
  never with the thought's closer or the answer's opener (`reasoning + response_close =
  message`, a row for the parser alone: the grammars derived from the table keep the
  thought's own close): the closer ends the thought as the end-of-turn tag would and is
  dropped as wrapping, so no marker reaches the client. The reply stays the thought's text, streamed and
  whole alike, since every byte is classified once, where it arrives; the engine's own parser
  reads the whole output as the answer and, streaming, sends the reply a second time as the
  answer after the thought. Before the row the closer was the thought's text.
- **The prompt opens the thought.** The template ends the generation prompt with
  `<|open|>message role="assistant"<|sep|><|open|>think<|sep|>`, so an empty thought writes
  `<|close|>think<|sep|>` at once, and the engine's prompt replay puts the output inside the
  thought first. The turn opener is the message tag with the assistant's role, so an earlier
  turn's regions move nothing.
- **`<|open|>` and `<|close|>` are structural tokens.** A genuine atomic prefix cut by
  `max_tokens` inside a tag (`<|close|>message` with no `<|sep|>` after it) remains framing and
  is dropped at the end. Under bound provenance, the same incomplete spelling made from
  ordinary tokens remains text. Text-only compatibility retains the earlier cut-tag rule.

## Inkling (`inkling`)

What the table says beyond the others:

- **Every message starts in the arguments state.** The call's name comes before the marker that
  says the message is a call, so the state after `<|message_model|>` reads with the named-JSON
  assembler (`json::named`): `<|content_thinking|>` or `<|content_text|>`
  there leaves it with nothing fed and no call started; the name and the marker are the
  template's framing, dropped, and the object is the call. The call's end is the object's close;
  `<|end_message|>` is the message's, dropped.
- **The turn's end token is ignored.** The template writes `<|content_model_end_sampling|>`
  after the turn; an engine that passes it through has it dropped wherever it stands, inside
  a message's header or its call included, where its bytes keep their place.
- **A JSON answer's tag leaves the way in to the engine.** The thought is a message of its own
  and the answer another, so an engine that starts a grammar after its reasoning parser hands
  over at `<|content_text|>`, not at the thought's `<|end_message|>`, which ends every message
  alike. `Format::answer_grammar` writes the thought the model may write first (its message,
  closed, and `<|message_model|>`) with `<|content_text|>` owed after it, or `<|content_text|>`
  alone as optional unless the engine says it starts at the first token, then the schema and
  `<|end_message|>`: an engine that consumed the
  model's own marker writes the JSON at once, one that starts before the thought writes the
  marker itself. Before this, the tag's `begin` wrote the marker again after the model's own on
  such an engine, and the answer came back as `<|content_text|>{...}`.
- **A kind said again inside a body is the kind.** The family's own parsers read the blocks as
  self-describing, in any order: `<|content_text|>` inside the answer starts its text over and
  inside the thought starts the answer, `<|content_thinking|>` inside the answer or the thought
  opens a thought, and none of the four is the body's text; the table has the same rows
  (`content` on `text` back to `content`, on `thinking` to `reasoning`; `reasoning` on
  `thinking` to itself, on `text` to `content`), so the markers are framing there, dropped, and
  the whitespace a stay held before one is the template's. The message closes where it did: the
  tag derivation tells a kind said again (a row from one body into another on the marker that
  opens that body from the message's header, `Format::is_kind_switch`) from a close of the
  thought (its row into the space between the messages), so the answer tag and a forced call's
  tag end the thought at `<|end_message|><|message_model|>` as before, and the thought's text
  under them writes no kind marker. Before the fourth row, `<|content_text|>` inside a thought
  was the thought's text: such an answer came back as reasoning, with empty content and nothing
  malformed (no recorded output holds the shape; a model held to a JSON answer could write it).
  The rows are what an engine that starts a JSON answer's grammar after its reasoning parser
  needs: the tag
  above cannot tell that engine's start from the first token, so at the gate, past the model's
  own `<|content_text|>`, its optional thought and marker are open to the model once more, and a
  model held to a JSON it had not planned writes one of the two before the JSON about two times
  in three. Read with the rows, such an answer is the bare JSON, the second thought reasoning
  after the first; read without them, it was `<|content_text|>{...}` or
  `<|content_thinking|>...{...}` in the content, each counted as a marker out of place. A
  `<|message_model|>` inside a body still has no row and is still counted so. The variant for a
  request that keeps the reasoning in the content keeps the four markers dropped
  (`Format::without_reasoning` leaves the message frame's terminals unshown; no variant but
  `Format::without_calls_as_written` shows them).
- **A forced call's tag is the gateway's.** `Format::grammar` writes the tag the gateway's old
  Inkling parser hand-writes: the call marker triggers it inside whatever message the model is
  writing, the first one included, then `{"name":"NAME","args":`, the schema, `}` and
  `<|end_message|>`; the tool's name before the marker, a thought and the template's empty
  answer are free text, so the recorded thinking turn stays writable. A marker outside a
  message's header is writable under the tag too and reads as that message's text: the
  grammar is wider than the table there, as the gateway's tag is.
- **The group is one template.** Inkling, Inkling-Small and Inkling-NVFP4 ship the same chat
  template byte for byte (one sha256 at the three checkpoints' recorded or current revisions), so
  the three read with the one table and the recorded `inkling` set stands for the group.
- **A request without tools reads the same framing.** The variant the gateway reads such a
  request with (`Format::without_calls`) turns the message header into content, as no syntax
  reads a call there, keeps the ended message a wrapper (the space between two messages, whose
  whitespace is the template's), and keeps every marker dropped: the header is the state the turn
  starts in and returns to, so its four markers frame the thought and the answer as much as a
  call, and are not a call's own; the variant without the thought made of it, for a request that
  keeps the reasoning in the content, drops them too, as that variant does with tools
  (`Format::without_calls_as_written`, for a reader that hands the rest of the text on to a
  reader of calls, shows those that open no thought). The
  thought and the answer read as with tools; a call the model writes anyway comes back as content
  between the dropped framing (`search<|content_invoke_tool_json|>{...}`), as the legacy path
  leaves it. Before this, the variant showed `<|end_message|><|message_model|><|content_text|>`
  and the answer's `<|end_message|>` as content on every request without tools.
- **A request with tools and `tool_choice: none` reads with the table itself.** The gateway
  renders such a request's tools as it renders them under `auto`, as the engine's own server does
  (its prompt keeps the definitions unless an operator excludes them; the choice reaches the
  template as a kwarg), so the model may write a call anyway. The table reads it whole, and the
  gateway's reader drops its events (`event::forbidden_calls`: every call's bytes become
  `Dropped { ForbiddenCall }`, the finish counts none and a `tool_calls` finish is `stop` again),
  counted per table as `smg_symphony_calls_forbidden_total`; the text around the call is content
  as under `auto`, and nothing of the call reaches the client as a call or as content, which is
  what the engine's own server delivers for it. A request with no tools anywhere still reads with
  the variant without calls, whatever its `tool_choice`.
- **A choice that narrows the tools returns only the calls it leaves callable.** Under a named
  function, an allowed list or `required`, the gateway's reader drops a call to any other
  function the same way, one the request did not declare among them, and counts it in the same
  counter; the calls beside it go out, numbered from zero, and with none left a `tool_calls`
  finish is `stop` again. Under `auto` every call goes out as before.

- **A JSON answer's quoted spellings are the answer's text under the engine's JSON-answer
  option.** A model held to a JSON answer may spell a marker in a key or a value, and the
  table alone reads the spelling as the marker: the answer's own marker inside a string starts
  its text over and drops the bytes, a quoted thinking marker opens a thought, a quoted close
  ends the message early, and a quoted close inside a call's arguments ends the call there. The
  family's own parsers keep such spellings under their JSON mode, in the answer and in a call's
  arguments alike, and the table reads the same under `Engine::reads_json_answer`, which the
  gateway sets from the request's response format (`docs/engine.md`): the quote state is read
  over the answer's text and over a call's arguments (a named-JSON call is one JSON value), a
  marker inside a string takes no row, and a frame outside the strings is a call as before, its
  arguments whole when they quote a spelling. The cases are the parsers' own, in the table's
  tests (`json_answer_tests`), and
  the recorded `json-string` set of the group replays through the corpus harness, whose
  engine takes the option from each case's `response_format`.

What the table leaves out, for want of fixtures: image and audio messages, which the template writes
for the user and never for the model; and the text-mode invocation, `<|content_invoke_tool_text|>`,
which the gateway's older Inkling parsers drop as protocol data. No recorded set holds one. The
table has no terminal for it, so such a message sits in the named-JSON header until
`<|end_message|>` and comes back whole as `Malformed` (a name without a call), no byte lost; a
recording of one decides what it is.

## Inkling 2 (`inkling2`)

What the table says beyond `inkling`, whose rows it shares:

- **The model opens its own turn.** Inkling 2's template writes the message headers and closes
  as tokens and no generation opener for the model: a prompt ends with the last message's close,
  `<|end_message|>`, whatever the request says, and the model writes `<|message_model|>` itself.
  The table's unopened row (`Format::unopened_turn_starts_in("ended", "<|end_message|>")`)
  starts such a turn between the messages, where `<|message_model|>` opens the header as it does
  after any message's close; a prompt whose last `<|message_model|>` is followed by
  `<|end_message|>` (an assistant message in the history) starts there too, and a prompt that
  continues an assistant message (`<|message_model|><|content_text|>Partial`, the template's
  continuation) replays from the opener as Inkling's does: the message's own, the first after the
  last close, since an opener said again inside the body the prompt left open opens nothing.
  Every recorded output of the group starts with the opener, and the corpus replay feeds the
  close alone before it, no opener. The engine keeps and reads that close alone as well: a
  prompt that ends with it opens no turn wherever its last opener stands, so nothing before it
  is searched or kept, whatever the prompt's length.
- **A JSON answer's tag writes the opener first.** The way into the answer from where the turn
  starts is `<|message_model|>` and then `<|content_text|>`: `Format::answer_grammar` leads the
  tag with the rows from the unopened state to the turn's own state, owed outright before the
  thought the model may write first where the engine starts the grammar at the first token, and
  inside the optional way in otherwise, as an engine that starts after its reasoning parser has
  consumed them with the kind's marker. Without the lead the derivation, which starts from the
  turn's own state, wrote Inkling's tag: from the first token it owed the thought's or the
  answer's marker where the model writes `<|message_model|>`, a marker with no row out of the
  state the turn starts in. A forced call's tag takes the opener too: owed before the call's
  marker where the engine starts at the first token, optional otherwise; a call the request does
  not owe keeps Inkling's tag, the opener written in its free text.
- **The opener said again inside a message is the opener.** A row on `<|message_model|>` from
  each body back into it, framing as a kind said again is, the kind marker after it the kind.
  The answer tag's optional way in admits the opener and the kind marker after an engine that
  has consumed them (a start other than the first token cannot say), and Inkling's rows read
  `<|message_model|>` out of `ended` alone, so without the rows a second opener was the answer's
  text in front of the JSON; with them every prefix the tag admits parses as framing, whichever
  way the engine started.
- **The JSON-answer option reads as for Inkling.** The group's native set holds a JSON answer
  with a quoted spelling; under `Engine::reads_json_answer` the spelling is the answer's text
  (`docs/engine.md`).
- **One table for the group.** Inkling-2-Small and its MXFP8 build ship one template and read
  with the one table; the recorded sets (16 common, 3 native and 12 multi-turn parse cases)
  replay through the corpus harness, which feeds no opener for the group.

What the table leaves out: the two contracts of a JSON answer (the reasoning kept apart from the
content; no continued message) are the renderer's, checked before any parse, so the table carries
no copy of them; image parts are the prompt's and never in the output; the text-mode invocation,
as for Inkling.

## Mistral v13 (`mistral_v13`)

What the table says beyond the others:

- **A call has no closing marker.** `[TOOL_CALLS]` opens the call state, and the state's own rows
  are the next `[TOOL_CALLS]` and the end of the turn: the arguments object's close ends the call
  (`json::named`, reading the arguments alone), the next opener or the turn's end ends the
  region. Text after a closed object and before the next opener is the template's wrapping:
  whitespace dropped, anything else malformed. The tool's name is the text between the opener and
  `[ARGS]`, taken as written; the object after `[ARGS]` is the arguments alone, so
  `ToolCallStart` carries the name and the marker as its source, and the fragments are the
  object's bytes.
- **The prompt ends at `[/INST]`, or after a tool result.** The template writes no assistant opener
  and no thought in the prompt, whatever the request says: the model writes `[THINK]` itself. After
  a tool result the prompt ends in `[/TOOL_RESULTS]`, and its last `[/INST]` stands before the
  previous turn's calls; the replay walks into the call state, which the prompt never enters, so
  the output starts in content, where the template puts it.
- **A forced call's tag has no end.** `Format::grammar` writes a tag per tool from `[TOOL_CALLS]`,
  the name and `[ARGS]` to the schema, and nothing after it, as the template writes nothing: the
  object the schema accepts ends the tag. The gateway's older `mistral` parser and its tag read
  Mistral 7B v0.3's `[TOOL_CALLS][{…}]` list, another syntax, which the `mistral` table reads;
  the names keep the two apart, `--tool-call-parser mistral` reads with that table under
  `--parser symphony`, and the registry picks this one for the v13 groups.

What the table leaves open: whether every engine takes a tag whose `end` is empty (xgrammar's
structural tag allows it; the Symphony e2e lane says so for the engines it runs).

## Mistral, the list (`mistral`)

The spelling of the Mistral tokenizers before v11, the gateway's older `mistral` parser's: the
calls as one JSON list after `[TOOL_CALLS]`, `[TOOL_CALLS] [{"name": "get_weather", "arguments":
{"city": "Paris"}, "id": "call00000"}]`, the content before it; no thought. Mistral 7B v0.3's
template writes it (a space after the marker, an `id` member of nine characters after each call's
arguments); Mistral Small 3 (2501) and the checkpoints that keep its tokenizer (Small 3.1,
Devstral Small 2505) write the same list through their own tokenizer, since their chat templates
render no tool call at all. What the table says beyond the others:

- **One marker, the list behind it.** `[TOOL_CALLS]` enters the arguments state, and the list
  assembler reads the region framed (`json::list::Assembler::framed`), as Llama Nemotron's does:
  whitespace before the `[` is the template's, each object a call, the brackets and commas
  wrapping, text in place of the list malformed. A second `[TOOL_CALLS]` opens another region
  (`calls + calls_open = calls`), as the v13 table has it. The region ends with the turn: the
  template writes no closing marker, and `</s>` is the stop the decoder hides.
- **The `id` member is the call object's, not an argument.** The template writes it after the
  arguments; the JSON assembler reads a member it does not name as part of the object, so the
  call's arguments are the `arguments` value alone and the `id` is the object's bytes.
- **The prompt ends at `[/INST]`, or after a tool result.** As the v13 table: no assistant
  opener, no thought; after `[/TOOL_RESULTS]` the last `[/INST]` stands before the previous turn's
  calls, the replay walks into the call state, which the prompt never enters, and the output
  starts in content.
- **The recorded set holds no call.** Mistral Small 3's template renders no tool call, so the
  recorder kept its content sets alone (184,972 cases), which replay; 7B v0.3's parse sets are
  not recorded. The calls stand on the turns 7B v0.3's template renders, held in the module's tests
  at every cut; bellwether's hand-written sets record them for the family once its recorder has a
  rule for call ids (the template requires one of nine letters or digits, and a corpus case's
  calls carry none).
- **A request with tools takes a template an operator supplies.** A checkpoint whose own chat
  template renders no tool call (Mistral Small 3 and 3.1, Devstral Small 2505) never shows the
  model the request's tools through it, so such a request is served through a template that
  renders them, handed to the gateway as `--chat-template`; the engine's own HTTP server has the
  same limit, and its example template for the family writes the list the table reads.
- **7B v0.3's template writes a space before the assistant's text** (`[/INST] Hello!</s>`), and
  none before `[TOOL_CALLS]`; the table reads the space as the model's bytes, as the v13 table
  reads what its template writes around the content, and the module tests expect it. Whether
  the family's own tokenizer shows that space to a client is for the live reading to say.
- **A forced call is the list behind the marker, its own `]` the end.** `Format::grammar` writes
  one tag: `[TOOL_CALLS]`, the list of the tools' calls as Llama Nemotron's tag holds it, and the
  list's closing `]` as the tag's end, since the template writes nothing after the list and the
  turn ends the region. The `]` is the end rather than the content's last byte because the
  engines' structural-tag parsers refuse a content that may grow without bound (the further
  calls) behind an empty end (`Grammar::check` holds every table's tag to that rule); the v13
  table's tags, one JSON object each, end with nothing. A list with no marker is content to this
  table, so the tag never writes one; the `id` the template writes after each call's arguments is
  left to the model.

What the table leaves open: the live reading on an engine (owed with the family's weights);
Magistral Small 2506, whose recommended system prompt has the model write its thought as plain
`<think>…</think>` text, which this table has no rows for, and which stays out of the group until
a table reads it (the gateway's older parsers serve it meanwhile); and the v11 tokenizer's
checkpoints (Mistral Small 3.2, Devstral Small 2507, Magistral Small 2509), whose templates write
`[TOOL_CALLS]name[ARGS]{…}`, the v13 table's spelling without `[CALL_ID]`, and are not in the
registry until a set records them.

## JSON (`json`)

What the table says beyond the others:

- **One state, an object, several, or a list.** As `xlam`, the output starts in the arguments
  state and the assembler decides at the first byte that is not whitespace; unlike `xlam`, a `{`
  there is one call alone (`json::list`, `Framing::ObjectOrList`), whose object reads as a
  list's object does, `arguments`, `parameters` or `args` naming the arguments. After the object
  another object is another call, behind a `;` or behind whitespace alone, the `;` and the
  whitespace the template's wrapping: Llama 3.1 writes its parallel calls as `{…}; {…}`, Llama
  3.2 Instruct as consecutive objects with a blank line between them, `{…}\n\n{…}`, and the
  engines' own readers of the family read every object of either sequence. Anything else after
  the object reads as what follows a list's `]`: whitespace that ends the output is the
  template's wrapping, dropped; text is malformed, with the whitespace before and between its
  words, since a model that explains its JSON in a sentence wrote that sentence and the
  reference keeps it; so is a `;` that no object follows.
- **The family's call token opens the output, or does not.** Llama 3.1's template renders a call
  as the bare object, but its models write the call behind `<|python_tag|>`, the token the
  template reserves for a tool call (`CallSyntax::JsonAlone` names it): at the output's start,
  after whitespace or not, the token is dropped as the template's wrapping and the first byte
  after it decides as the output's first did, so an output with the token and one without read
  the same. A delta that ends inside the token is held until the next byte decides. The token is
  read at the start only, as the family's own readers read it: after prose it is text, whole with
  the prose, and after the object it is text after the arguments. The gateway's older `llama`
  parser, whose name the table answers to, took the token anywhere in the text and the prose
  before it as content; that shape reads as content whole here, by the rule that no table scans
  for a marker, and a served Llama 3.1 Instruct checkpoint wrote the token first on every output
  that had it (248 of 248 in the recorded set). A request without tools reads with the table
  without its calls, and then the output is the text it was, token included.
- **Prose before the JSON is content, whole.** The gateway's older `json` parser searches the
  output for the first `{` or `[`; this table does not, as no other table scans for a marker.
- **A forced call is the list.** `Format::grammar` writes the `xlam` list, as the older parser's
  forced calls were written; the call token is not in the grammar, since the template never
  renders it.

What the table leaves open: eight recorded groups write the format (Nemotron Ultra 253B CPT, the
UltraLong 1M, 2M and 4M, Safety Guard 8B v3, the 70B Reward Principle, Llama 3.2 1B/3B Instruct
and 11B/90B Vision Instruct), as the templates render it: one call alone, `parameters` naming the
arguments, and never a list, content beside a call or a thought, since the templates refuse them;
the call token and the `;` between calls are what a served Llama 3.1 Instruct checkpoint writes,
held verbatim in the table's unit tests, and the list and the wrapping after an object rest on the
unit tests until a group writes them.
Llama 3.1 8B/70B/405B Instruct and Llama 3.3 70B Instruct write it under their own ids too: their
one template is, byte for byte, the one the Nemotron Ultra CPT, UltraLong 1M/2M/4M and Safety Guard
8B v3 checkpoints carry, so those five recorded groups replay it already; bellwether has recorded
none of the four, so their rows await fixtures.

## Llama 4 (`llama4`)

The template writes the turn as the content, if the message has one, then the calls as a Python
list, `[get_weather(city="Paris"), get_stock_price()]`, with nothing between the content and the
list and nothing after it; no thought. What the table says beyond the others:

- **One state, no markers, the list bare in the turn.** As `xlam` and `json`, the output starts in
  the arguments state; the pythonic assembler reads the turn bare (`pythonic::Assembler::bare`).
  A turn that starts, after whitespace alone, with a `[` that a name and its `(` follow is the
  list, read as it arrives, the whitespace its wrapping; after the list's `]` whitespace alone is
  dropped, and once text follows every byte after the `]` is the model's prose, whitespace
  included, reported malformed (the rule the `json` table's list reader states). A turn that
  starts with anything else is content, and a
  `[name(` after that content, the shape the template renders for a message that holds both
  (`Let me check.[get_weather(city="Paris")]`), is held until the `]` that closes it and read as
  its calls only when the whole is a well-formed list of calls with keyword arguments to tools
  the request declares: code holds `[name(` of its own (`lim(h→0)[f(a+h) - f(a)]/h`,
  `movies[Math.floor(…)]`, `[set(range(10)) for _ in range(3)]`, `[Authorize(Roles = "Manager")]`,
  `ingredients[exotic_ingredient.lower()]`: twenty-two of the 5,841 content cases a 1-in-100
  sample of the recorded sets holds), and a list opened there as it arrives took those brackets
  for calls; held, checked whole and held to the request's tools, every one of them is content,
  and the recorded messages with content and calls read as the reference has them. A `[` that no
  call follows (`[1]`, `[Note]`, a markdown link, a list of
  names) is content, and so is a list the stream's end cut before its `]`, since no call began.
  The engine's own reader for the family opens the list at the output's start alone; where the
  model writes content before its list, that reader gives content only and this table the calls.
- **Every value is a quoted string in the template, so the quotes carry no type.** The template
  writes each argument as `"%s"` of its value: `days="3"`, `detailed="True"`, a list or an object
  as Python's repr inside the quotes (`tags="['a', 'b']"`). The assembler reads a quoted value by
  the kind the request's tool declares for the parameter, as the tagged tables read a value's
  text (`Dialect::LLAMA4`, `Values::Quoted`): a declared string stays the string, digits or not;
  an integer, an array, an object come back as what the text spells; a parameter no tool
  declares reads by its text, a number or a word as what it is and anything else as the string.
  The text between the quotes is the value's characters as they are: the template decodes no
  escape, so a backslash and an `r` in a value stay those two characters (the recorded patches
  are full of them), and the table reads them so; a backslash before the closing quote is the
  value's last character, not an escape, so a value that ends in one (`command="dir C:\"`, as
  the recorded benchmark sets write it) closes at its quote, whole and at every cut. One
  reading is kept from the model's side: a `"` right after a backslash is the model's own
  escaped quote (`size="5\" screen"`, which the family's own readers decode) unless `,` or `)`
  follows it, whitespace aside, so such a value reads whole, the quote alone and its backslash
  as the model's escape (`5" screen`; every other backslash stays as written; a value meant to
  hold that backslash, the text `5\" screen` itself, cannot be told from the escape and loses
  it), and only a quote the value's end follows closes it. A value the
  model writes bare (`days=3`, `detailed=False`, `city='Paris'`), the spelling its model card and
  the family's parsers take, reads as Python's, a single-quoted string with its escapes. The
  structural tags write Python's values, the spelling the model is told to write.
- **A quote inside a quoted value is ambiguous.** The template does not escape a `"` inside a
  string it quotes, so the bytes it writes for such a value do not say where the value ends; a
  list or an object between the quotes is Python's repr, which quotes an element, or a key, that
  holds an apostrophe with `"`, so a nested apostrophe raises the same question. The table reads
  the value whole when the quotes inside it pair up and nothing between the two of a pair would
  end or reopen the value in the reader's eyes: no `,` or `)`, no `'` and no opening bracket (the
  recorded cases are written so: a word in quotes, a JSON object, a command line); it cannot
  otherwise, since the bytes alone do not say which reading the model meant. The recorded sets
  hold a few such cases (five in a hundred thousand of Scout's under the `"` form alone; the
  apostrophe form was not counted), the recorder refuses the class at record time, and the corpus
  replay counts the ones recorded before that apart, by the reference that holds the quote (a `"`
  at any depth, a `'` below the top level, the keys of a nested object included), rather than
  against the table. A string that holds a newline or a backslash reads as written.
- **`<|python_start|>` and `<|python_end|>` are wrapping wherever they stand.** The family's
  earlier template wrote a tool turn's content between them, and the model may write them around
  its code or its list; the table ignores both terminals, so the text between them reads as what
  it is, content or the list.
- **The prompt ends at the turn's opener.** `<|header_start|>assistant<|header_end|>` and two
  newlines; after a tool result the previous turn's list stands in the prompt, and the replay
  starts at the last opener, in content, where the template puts the answer.

What the table leaves open: a live reading on an engine (owed with the family's weights); the
base checkpoints' template (`llama-4-scout-17b-16e`), which writes JSON objects back to back behind
the python markers, another format no table reads yet; and the structural tag of a forced call,
which writes the bare list as the `xlam` table's does and is not yet proven on an engine.

## LFM2.5, the quoted values (`lfm2.5_quoted`)

The `lfm2.5` table (its markers, rows, turn opener and the bound on a JSON answer's whitespace)
for a template that writes a string argument between double quotes as it is, with no escape
(`[open(path="C:\tmp\", title="the "draft" copy")]`), and every other value as Python writes
it (`True`, `None`, `3`, `['a', 'b']`). Its calls read in `Dialect::LFM2_5_QUOTED`
(`Values::QuotedStrings`): the text between the double quotes reads as written and is always a
string, whatever the tool declares (`"None"` is that word, `"3"` those digits), a value that
ends in a backslash closes at its quote, a quote inside a value reads as the Llama 4 section
says, and a value written bare, a single-quoted string included, reads as Python's. The
structural tag of a forced call writes a string between double quotes as it is, `True`,
`False` and `None` as Python does, and a list as JSON (`["a", "b"]`, `[true, null]`) where the
template writes Python's repr (`['a', 'b']`, `[True, None]`); the reader takes both.

## LFM2.5, the single-quoted values (`lfm2.5_single_quoted`)

The `lfm2.5_quoted` table with the quotes the other way round, for a template that writes a
string argument between single quotes as it is, with no escape
(`[open(path='C:\tmp\', title='the 'draft' copy')]`), and every other value as Python writes it.
Its calls read in `Dialect::LFM2_5_SINGLE_QUOTED` (`Values::QuotedStrings` with the single
quote): the text between the single quotes reads as written and is always a string, whatever the
tool declares, a value that ends in a backslash closes at its quote, a single quote right after
a backslash is the model's own escaped quote unless the value's end follows it, and a value
written bare, a double-quoted string included, reads as Python's. The structural tag of a forced
call writes a string between single quotes as it is, an option that holds a single quote as a
Python string between double quotes, and every other value as the `lfm2.5_quoted` table's does.

## Sarashina (`sarashina`)

- **One state, no markers, a list of Python dicts.** As `xlam`, `json` and `llama4`, the output
  starts in the arguments state and the assembler decides at the first byte that is not
  whitespace: `[` with a `{` behind it opens the list, `{` is one call alone, anything else is
  content. The syntax is `CallSyntax::PythonDicts`, read by `pythonic::dicts`.
- **The call marker is read wherever the prose writes it.** The model writes `<|tool_calls|>`
  before the list and the decoder usually leaves the token out. Unlike the `json` table's
  marker, which is read at the output's start alone, this one may follow the turn's text: the
  text before it is content, as the gateway's older parser of the family read it.
- **Not in the registry yet.** No model name finds the table; `formats::sarashina()` builds it.

## The forced call (`forced`)

Not a table an operator names: the format of a request whose `tool_choice` names a function and
whose constraint is the JSON schema the older path builds for it (the function's `parameters`), so
the whole output is that function's arguments, with no marker and no name in it. The name comes
from the request (`Declared::forcing`), and `ToolCallStart` carries it
with no source byte of its own. The value streams through `json::Arguments` (`json::forced` drives
it): the whitespace before it is dropped, a fragment for every byte, a JSON prefix until a
`Malformed { InvalidArguments }` event of no bytes says where it stopped being one, and the call's
end where the value is whole or where the stream ends; the engine reports text after a whole value
as text after the object. A required call
under the same path is a list of `{"name": …, "parameters": …}` objects, read as the `json` table
reads a list with no marker (`CallSyntax::ForcedList`) but for the end of the stream. The engine
held the output to the list, so what an open list still held there (the separators after a call, an
object cut before its arguments began, what a started call's object held behind its arguments) is
refused and counted, never content. A call whose arguments began keeps the argument bytes that
arrived, and the bracket alone, with no object after it, reads as the `json` table reads it.

A model that thinks first writes its thought before the JSON, where the engine holds the output to
the schema only once the thought is over. `Format::with_forced_call` makes the variant of the
model's own table that reads such an output: the thought's states stay, with every row into, out
of and between them, and every other state is one arguments state, the first, which reads the JSON
as this format does (`ForcedCall::Arguments`) or as the required call's list above is read
(`ForcedCall::List`). A row out of that state is taken only before the JSON's first byte: the
thought's opener enters the thought, and any other marker with a row is the template's framing,
dropped. From the first byte on every marker is the call's text, as a JSON string may hold any:
the two assemblers close at no terminal once their value began (`CallAssembler::closes`), and a
marker the table ignores is the value's text inside it (`CallAssembler::markers_are_text`), the
template's wrapping before the value and after it, dropped as everywhere. With no thought written
the variant reads what this format reads, so the gateway reads every such request with the
variant of the model's table and the output counts under that table.

What the format leaves open: it derives no grammar, since its constraint is the request's own
schema; bellwether #19 records the constrained outputs, which replay here when they land, so the
format stands on its unit tests and on the gateway's reading of the same outputs until then.

## Llama Nemotron (`llama_nemotron`)

What the table says beyond the others:

- **The calls are one list between markers.** `<TOOLCALL>` opens the call state and `</TOOLCALL>`
  closes it; inside, the list assembler (`json::list`) reads `[{"name": …, "arguments": {…}},
  …]` as it reads xLAM's bare list: each object a call, the brackets and the commas the template's
  wrapping. Between markers prose has no place, so text where the list should be, a `[` that opens
  no list of calls included, is malformed where the bare list takes it for content; the engine
  picks that form for a table with a row into the arguments state. After the `]`, whitespace
  before the closing marker is dropped; text is malformed with the whitespace before and between
  its words, as for the bare list.
- **The thought is the Super template's, and the model's own.** Llama-3.3-Nemotron-Super-49B-v1.5's
  template renders an assistant message's content from its `</think>` on, so the model writes
  `<think>…</think>` itself; `/no_think` in the system prompt makes the template close the thought
  in the prompt (`<think>\n\n</think>\n\n`), and the request's `enable_thinking` changes nothing.
  The Nano 8B and DLER templates have no thought. Bellwether records no reasoning case for any of
  the five groups (their templates render no `reasoning_content`, and the Ultra v1's reasoning probe
  was refused at record time), so the thought's rows rest on the Super template and the model
  cards, not on a replay.
- **The tag is one tag around the list.** `Format::grammar` writes `<TOOLCALL>`, the tools' calls
  as the list, `</TOOLCALL>`, and the table's thought takes the prefix the JSON syntax takes. The
  gateway's older parsers have no tag for this syntax (`llama` reads Llama 3.2's pythonic calls,
  `json` the bare object), so nothing is pinned.
- **The v1 checkpoints bring their vendor's syntax, not their template's.** The chat templates of
  Llama-3_3-Nemotron-Super-49B-v1 and Llama-3_1-Nemotron-Ultra-253B-v1 are a Llama 3 header
  template that renders no tool and no call and keeps an assistant message from its `</think>` on:
  the thought is the model's own (`detailed thinking on` in the system prompt), and the calls are
  the `<TOOLCALL>` list the vendor's tool parser reads, written when the system prompt lists the
  tools. Both read with this table; the CPT checkpoint of the Ultra keeps Llama 3.1's own
  template and reads with `json`. The Ultra's recorded set holds content alone, as the template
  writes; the Super v1 has no recorded set.

What the table leaves open: the thought's rows against a recorded reasoning case; Nemotron Nano 4B
v1.1, whose template writes each call one `}` short (`{"name": …, "arguments": {…}]`), which
bellwether's reference heals and this table does not read; and the Ultra's CPT checkpoint
(`Llama-3_1-Nemotron-Ultra-253B-CPT-v1`), whose bare `{"name": …, "parameters": …}` object is
Llama 3.1's own syntax, which the `json` table reads.

## Command (`command`)

What the table says beyond the others:

- **Every part has its own pair of markers, and the answer's move nothing.** The thought and the
  list of calls are states their markers open and close, as Llama Nemotron's are. The answer is
  the content state the turn starts in: `<|START_RESPONSE|>` and `<|END_RESPONSE|>` are dropped
  where they stand, so an answer with no marker around it is content too, as Command R v01,
  whose template has none of the markers, writes its own.
- **A call is `tool_name` and `parameters`.** The outline reads those keys beside `name` and
  `arguments`; the `tool_call_id` the template counts from zero is another member, and the
  call's id is the engine's.
- **Between the action markers, one object alone is one call.** The template renders a list,
  one call a list of one; the gateway's older `cohere` parser also read a bare object there,
  and the table does (`CallSyntax::JsonAlone` between markers: an object, several, or the
  list), with text in place of the calls malformed as it is between Llama Nemotron's markers.
  `<|START_TEXT|>` and `<|END_TEXT|>` are dropped from the answer, as the answer's markers are
  and as that parser dropped them.

Where the table reads otherwise than the older `cohere` parser read a response taken whole (its
streaming reader is not compared). That parser looked for the action markers in all the text, a
thought and a string of a JSON answer included; it parsed each block as one JSON value and
dropped the block when the value did not parse; and it joined the text outside the blocks, then
removed the answer's and the text markers from it, then trimmed its two ends. The table reads
the output as it comes, a marker where its state has a row for it and a block object by object:

- **A call's arguments are the model's bytes**, where that parser wrote them again without the
  model's spacing. What a JSON parser refuses in them passes: a line feed or a tab written raw
  inside a string comes out as its escape and a number beyond a float's range as written, where
  that parser dropped the block.
- **The first key written counts.** Of `name` and `tool_name` the first names the call, where
  that parser took `tool_name`; of `arguments`, `parameters` and `args` the first holds the
  arguments, where that parser took `parameters`, then `arguments`, and never `args`; a key
  written twice counts the first time, where that parser took the last. A name that is no
  string names no call in either.
- **A call stands once its name and the start of its arguments have come, or its object has
  closed.** A block the end cuts behind that point is the call with what arrived, and what the
  cut leaves behind a closed arguments value is malformed text; an object that closed with no
  `<|END_ACTION|>` behind it is the call. That parser read no call from either and showed the
  block as content, its opener included. Cut before that point the block is no call, and what
  arrived is malformed text.
- **What stands behind a call does not take it back.** Two objects side by side, with
  whitespace, a `;` or nothing between them, are two calls; a list or text behind an object is
  malformed text behind the call; a comma before the object's close is passed over. That parser
  read no call from any of these blocks and showed nothing.
- **A block that holds no call is malformed text**, which a chat response shows as the model
  wrote it, where that parser showed nothing; an empty list is nothing in both. A list whose
  first value is no object is such a block whole, where that parser passed over the value and
  read the calls behind it. Inside a list that opened with an object, an object with no name is
  malformed text without the list's brackets, and the objects of a list inside the list are
  calls, where that parser read the list's own objects alone.
- **`<|END_ACTION|>` inside a string argument ends the block there**, where that parser read on
  to the next one. A reader that follows the strings of the JSON keeps the marker as the
  string's text, as that parser did: the forced variants, and the JSON-answer option
  (`Engine::reads_json_answer`) inside a call.
- **Whitespace.** Whitespace alone between one part's close and the next part's opener is the
  template's wrapping and is dropped, where that parser kept it inside the text it joined.
  Whitespace alone inside an action block is content, where that parser dropped the block. The
  answer keeps the whitespace at its two ends, which that parser trimmed.
- **A marker counts where its state has a row for it.** The text markers are dropped from the
  answer alone, and an action block is read in the answer alone: inside a thought both are the
  thought's text, also where the thought is shown as content (`Format::without_reasoning`), and
  under the JSON-answer option both are text inside a string of the answer. That parser removed
  the text markers from all the text it read, and read an action block wherever it stood.

The older parsers' names answer to this table: `cohere` for the calls, with the differences
above, and `cohere_cmd` for the thought. On that parser's own cases the thought reads the same;
what stands behind it does not: the table drops the answer's markers and the whitespace alone
before them, where the `cohere_cmd` parser left the text behind the thought as written
(`\n<|START_RESPONSE|>The answer is 42.<|END_RESPONSE|>`, which is `The answer is 42.` here).
Streamed, the `cohere` parser read a call from one object alone between the action markers and
gave the list the template renders back as text; the table gives the list's calls. Either name
selects the table for both channels, as every name a table answers to does: beside `cohere`
another reasoning parser's name no longer reads the thought (with `qwen3`, a `<think>` block
stays in the answer), and `cohere_cmd` alone, where no other name and no registry row selects a
reader, reads the calls as well, so a call in another family's form stays text. Under
`--parser legacy` each name reads with its own parser.

What it leaves open: the structural tag derived from the table spells a call `name` and
`arguments`, which the table reads and the template does not write. A checkpoint whose template
writes the answer between `<|START_TEXT|>` and `<|END_TEXT|>` has no recorded output and no row
here; the table drops the two markers from the answer. Command R v01's two recorded cases hold
content alone: a call it writes in another spelling than the action markers (its `tool_use`
template, which a request with tools selects, is not among the recorded sets) reads as content
here, as it does with the legacy parser.

## MiniCPM5 (`minicpm5`)

The template writes the turn as `<think>\n`, the reasoning, `\n</think>\n\n`, the content, a newline
when there is content, then the calls one after another with a newline between them, each `<function
name="NAME">`, its parameters with nothing between the tags, `</function>`. A value that holds `<`,
`&` or a newline is a CDATA section, `<![CDATA[…]]>`, which the assembler unwraps
(`tagged::attributed`); every other value is written as Python prints it (`True`, `['a', 'b']`),
which the typed reader takes. The thought is the model's to write: the generation prompt is
`<|im_start|>assistant\n` alone unless the request sets `enable_thinking`, when the template opens
the thought (`<think>\n`) or closes it empty (`<think>\n\n</think>\n\n`), as Qwen3's does; the
newlines around the thought and before the calls reach the reasoning and content streams (bellwether
#17's question). A turn opens with `<|im_start|>assistant`, so the prompt's replay starts there.

A forced call's structural tag is each call as a tag its opener triggers, the parameter tags with
nothing between them (`grammar`); where several calls are required, the calls repeat with the
newline between them, which the table's layout says, and no other text. The table carries its template's two newlines after the thought's
close (`</think>\n\n` before the content or the first call) as its thought layout, so a forced call
written where the close left the engine begins with them and not with `<function name="`; a prompt
with thinking switched off has written them itself, and the tag owes none. The table's row out of
the thought on a call's opener reads a call wherever it stands, inside the thought too.

## dots3 (`dots3`)

The template writes the turn as `<think>\n`, the reasoning, `\n</think>\n\n`, the content, then for
each call `\n<dots_function_call>\n<invoke name="NAME">`, for each argument `\n<parameter
name="KEY">\n`, the value, `\n</parameter>`, then `\n</invoke>\n</dots_function_call>`; a string
value as it is, every other value as JSON (`tojson`). The newlines the template writes after a
parameter tag and before its closing tag frame the value and are not part of it; the ones around the
thought and before a block are the model's to write and reach the reasoning and content streams
(bellwether #17's question, as for Qwen3). The thought is the model's to write: the generation
prompt is `<|assistant|>` alone, or with the thought closed empty (`<think>\n\n</think>\n\n`) when
the request turns thinking off, as Qwen3's does; a turn opens with `<|assistant|>`, so the prompt's
replay starts there.

The table carries its template's two newlines after the thought's close (`</think>\n\n` before the
content or the calls) as its thought layout, so a forced call written where the close left the
engine begins with them and not with `<dots_function_call>` (`grammar`); a prompt with thinking
switched off has written them itself, and the tag owes none. The newline the template
writes before every block is the call's own lead, which the tag does not write: a block written
after the two newlines reads as one written after three. The table's row out of the thought on the
block's opener reads a block wherever it stands, inside the thought too.

## Gemma 4 (`gemma4`)

The template writes the thought as `<|channel>thought\n`, the reasoning, `\n<channel|>`, then a
turn's calls one right after another with nothing between them, then the content; the newline before
`<channel|>` is the model's to write and reaches the reasoning stream (bellwether #17's question, as
for Qwen3). The thought is the model's to write: the generation prompt is `<|turn>model\n` alone
whatever the request says (the template opens the thought channel only after a tool response, and
`enable_thinking` is off unless the request sets it), so the output starts in content. A turn opens
with `<|turn>model`, so the prompt's replay starts there.

The template sorts a call's keys, so a call's arguments come back with the keys in that order
whatever order the request gave them: the replay counts such a case as respelled, not as a
difference (bellwether #110). `Format::grammar` writes a forced call's tag in this spelling, the
keys sorted the same way (the grammar's `gemma` module).

## FunctionGemma (`function_gemma`)

What the table says beyond the others:

- **Gemma's shape in the template's own tokens.** Each call stands between `<start_function_call>`
  and `<end_function_call>`, `call:NAME{key:value,…}` inside with the keys sorted as Gemma 4 sorts
  them; a string's text stands between `<escape>` tokens and a null is written `None`, while
  `true` and `false` keep JSON's words (`gemma::Spelling::FUNCTION_GEMMA`). The assembler and the
  grammar take the spelling from the table, so Gemma 4 and FunctionGemma share both. A bare
  `null`, which this template never writes, comes back as the string `"null"`, as any bare text
  the spelling does not know.
- **No thought, content before the calls.** The generation prompt is `<start_of_turn>model\n`
  whatever the request says, and the template renders no `reasoning_content`; the calls follow the
  content one after another with nothing between them, and the turn ends after the last.

What the table leaves open: the spellings come from the recorded common set, since the template is
gated on the Hub: `true`, `None`, integers and a decimal are seen there, `false` and an exponent
are not, so they follow Gemma 4's words and Python's print of a number until a set shows otherwise.

## K2-Horizon (`k2_horizon`)

What the table leaves out, for want of fixtures: the template picks the thought's tag by
`reasoning_effort` (`<ifm|think_fast>` and `<ifm|think_faster>` below the default), and it can write
the calls as JSON objects or with a typed tag per argument (`tool_call_format`); the recorded sets
hold the default thought and the default calls, read here. A thought under one of the other tags is
content until a set shows it.

## Hy V3 (`hy_v3`)

The template decides the thought by `reasoning_effort`, and the table reads the decision from the
prompt: `no_think` (the default, and any value the template does not know) writes `<think></think>`
after the turn opener, so the output starts in content; `low` and `high` write `<think>` alone, so it
starts inside the thought. `enable_thinking` moves nothing. The recorded sets hold the default alone
(bellwether refused every thought-bearing probe at record time), so the thought's shapes rest on the
table's rows, which are Hy4's under the plain markers.

What the table leaves out, for want of fixtures: the template can spell every marker with a suffix of
its own (`<think:…>`, `<tool_sep:…>`; Hy4's `:opensource` is that spelling), and its search mode renders
tool outputs under other markers; the recorded sets hold the plain spelling, read here. A turn under a
suffixed spelling is content until a set shows it.

## LongCat (`longcat`)

The template writes the thinking switch into the user turn, not the assistant header: `/think_on`
after the user's text when the request's `enable_thinking` is true, `/think_off` otherwise (the
default; `reasoning_effort` moves nothing). The assistant header follows the switch, and the table
reads the decision from the prompt's tail: `<longcat_think>` alone when thinking is on, so the
output starts inside the thought; `<longcat_think>\n\n</longcat_think>\n` otherwise, so it starts in
content. The recorded sets hold the default alone (bellwether refused every thought-bearing probe at
record time), so the thought's shapes rest on the table's rows, which are GLM 4.6's under the
prefixed markers.

The template writes each call right after the content's last byte and a newline after each call's
close, the last one before the turn's end: between two calls, and after the last, that newline is a
stay of whitespace alone, the template's spacing, dropped (`Dropped { Whitespace }`), as GLM 4.6's
between its calls; a newline the model writes before words stays content, as under every table
without a trim row (bellwether #17's question). The tools' declaration block
(`<longcat_tool_declare>`) and the observation turn that carries tool results
(`<longcat_observation>`, `<longcat_tool_response>`) are the prompt's, before the turn opener the
replay starts at; the model writes neither.

What the table leaves open, for want of fixtures: a thought under the opened header, which no
recorded case shows, read by the rows alone.

## Muse Spark (`muse_spark`)

The template opens the turn with `<|start|>assistant` and writes every message as
` to=RECIPIENT<|message|>`, its body, and `<|eom|>` when another message follows or `<|eot|>` when
the turn ends: the thought to `self`, the answer to `user`, an update before or between calls to
`commentary`, and each call to the tool it names, its body `<atem:function_calls>`, a newline,
`<atem:invoke name="NAME">`, each `<atem:parameter name="KEY">` tag on a line of its own, the
invoke's close, a newline and the block's close. The checkpoint's `tokenizer_config.json` declares
the same reading as a response template, and the table spells it the way a compiled one would.
What the table says:

- **The text between the messages is framing.** The turn's own state (`message`) holds the
  headers, the block around a call, `<|start|>assistant` between messages, and whatever the model
  writes outside a message; the template's reader drops all of it, and so does the table
  (`Format::framing`): dropped as wrapping, never malformed, never content. An output with no
  message at all is dropped whole, as the reader gives nothing for it.
- **A call is the invoke, wherever its message put it.** `<atem:invoke` opens a call given as data
  ([`CallSyntax::Shaped`]) from the turn's own state only: its header skips other attributes
  (`id="1"`) and names the tool, and an invoke without a name is framing. Inside the thought or an
  answer the same markup is text, so a call the model quotes to the user is prose, and only a
  message addressed to a tool makes a call. The parameters are tags found as the reader's
  `finditer` finds them, each value read as JSON where it is JSON and as text otherwise, then typed
  by the request's tools. `<|eom|>` or `<|eot|>` before the invoke's close ends the call with what
  arrived, and so does the model's stop (the stop row).
- **Both channels of the answer are content.** `user` and `commentary` open the content state, in
  the order the model writes them, so an update before a call and the answer after the tool's
  result both reach the client as content; the thought is the `self` message. The bodies are the
  model's bytes as written: the template puts nothing between `<|message|>` and the body, and the
  reader's `strip` of a field's edges is bellwether #17's question here as for Qwen3.
- **The prompt's replay starts after the last `<|start|>assistant`** (`Format::turn_anchor`), so
  an earlier turn's call, or a tool result that quotes a header, moves nothing; a prompt that
  continues an assistant message (`to=self<|message|>` or `to=user<|message|>` after the opener)
  leaves the output inside that message.
- **The tags write what the chat template renders** (`Format::with_layout`): a forced or required
  call is the message to the tool, ` to=NAME<|message|><atem:function_calls>`, the invoke, and the
  block's close; a second call is the next message. A JSON answer (`response_format`) is the
  message to `user` with the schema as its body, ended by the turn's stop. The thought is the
  model's to write before them, as gpt-oss's analysis channel is: the template renders a thought
  only when the message has one, so the tags do not require it.
- **A request that keeps the reasoning in the content gets the bodies alone.** The table says its
  turn is a run of addressed messages (`Format::addressed_messages`), so the variant keeps every
  header and message end dropped (`Format::without_reasoning`): the thought, an update and the
  answer come back in the order the model wrote them, and a plain answer comes back bare.

What the table leaves open: the Spark checkpoint's own recorded set, once bellwether has it (the
table replays Muse Glimmer 30B's set, whose template writes the same turn of messages, bitwise);
whether the model ever writes a message to a recipient the table has no row for (its text is
framing today); and whether `commentary` should reach the client as content or as a channel of its
own, which the API has no place for.

## gpt-oss (`gpt_oss`)

The Harmony format writes a turn as messages: a header closed by `<|message|>`, a body, and
`<|end|>`, `<|call|>` or `<|return|>`. The header names a channel after `<|channel|>` and, for a
call, the recipient `to=functions.NAME`, before the channel or after it, then an optional
`<|constrain|>json`. What the table says:

- **A recipient makes the call, not the channel.** `to=functions.` opens a call wherever the header
  holds it, on the commentary channel or the analysis channel, and the name runs to the next space
  or marker, so a name with a dash or a dot is read whole.
- **Everything between two messages is framing.** The headers, `<|start|>assistant` and a channel
  the table does not name are dropped; the body of an unnamed channel is content.
- **A preamble and the model's own tools are the thought.** A commentary message with no recipient,
  a message to `python`, `browser` or `container` on any channel, and an analysis or commentary
  message to any other recipient that is no function read as reasoning, as the gateway's former
  Harmony pipeline read them; every thought of a turn is kept, in order.
- **The stop closes the last call.** `<|call|>` and `<|return|>` are stop tokens the stop decoder
  hides; a `<|start|>` inside a call's body ends the call where it stands.
- **The tag keeps the exits of a call out of its JSON** (`Format::keeps_exits_out_of_json`): the
  reader ends a call at `<|call|>`, `<|end|>` and `<|start|>` wherever the JSON of its arguments
  stands, so the JSON node of the tag lists the three as `excludes`, and a backend that honours
  the list writes no string or key that spells one. The Lark spelling has no rule for such a
  list: it writes the node without it and says so in its notes. A turn written with no tag still
  ends the call at such a spelling, as the reader of `kimi_k2` does (its section records that
  cut, and its tag excludes nothing).
- **The tag of a forced call writes what the gateway's former Harmony pipeline held that call to**
  (`Format::with_layout`): the commentary message to the tool,
  `<|channel|>commentary to=functions.NAME<|constrain|>json<|message|>` and the arguments as one
  JSON value, closed by the turn's stop; a thought before it closes with `<|end|>` and the next
  message's `<|start|>assistant` follows. The thought is the model's to write: the tags do not
  require it. Where a request requires a call and names no function, the tag ends after its first
  call, where the pipeline's does not; the turn's stop ends the turn there either way.
- **The same layout moves two more tags of the table.** A request that owes no call gets a tag
  too, where the table gave none: a trigger on `to=functions.` that holds the rest of the header
  to `NAME<|constrain|>json<|message|>` and the arguments to the tool's schema, one call a turn.
  The pipeline sends no tag for such a request, so this tag is the table's own, and it is narrower
  than the reader: it shuts out a header with a space before `<|constrain|>`, one that names the
  recipient before the channel, and one with no constraint mark, each of which the table reads as
  a call; and its trigger is plain text, so a thought that holds those letters is held to a header
  the table then reads as part of the thought. A JSON answer's tag behind an open thought writes
  `<|start|>assistant` after the thought's close, before `<|channel|>final<|message|>`.
- **No prompt reads as a closed thought.** `<|end|>` ends every message of the conversation, a
  user's too, so every generation prompt ends `<|end|><|start|>assistant`: the close and the text
  the layout writes after it. The table says so, and `Format::thought_closed` answers `false` for
  every prompt of it, as before the layout: behind a thought the model wrote, a grammar that
  starts there is given `<|start|>assistant` and then the forced call.
- **A call is read whatever the request declares.** The model writes a call with no tool declared
  too. The table says so (`Format::reads_calls_without_tools`), and a caller that reads a
  response for calls only where the request declares a tool reads it beside the declaration: it
  keeps the table's calls there, where every other table goes without them
  (`Format::without_calls`).

What it leaves open: the forced header is the former pipeline's spelling, with no space before
`<|constrain|>`, where the turns the model writes hold one (`to=functions.NAME <|constrain|>json`,
as every recorded case of this crate has it); the table reads both, and whether the tags take the
written spelling is still open, with the tag of a request that owes no call.
A JSON answer has no layout of its own. The registry lists the table under no
repository name: its name selects it, and so does a model card whose architecture, model type or
id its row names (`formats::table_for_card`). The gateway reads the family with it on the chat,
Responses and Messages routes, under either `--parser` choice: no legacy parser reads the format.

## Kimi K2 (`kimi_k2`)

What this table says beyond the DeepSeek V3.1 one, whose rows it has (a thought, content, a
wrapper state for the block, an arguments state per call):

- **One table for the line, and the prompt decides where the output starts.** The six
  templates (Kimi K2 Instruct, Instruct-0905, K2 Thinking, K2.5, K2.6, K2.7-Code) write the same
  block of calls; they differ in the thought alone. K2 Instruct writes none; K2 Thinking's
  generation prompt ends at `<|im_assistant|>assistant<|im_middle|>` and the model writes its
  own `<think>`; K2.5's and K2.6's end with `<think>`, or with `<think></think>` when the request
  turns thinking off; K2.7-Code's end with `<think>`, with no switch. The prompt's replay puts
  the output inside the thought or in content accordingly. Under K2 Instruct a `<think>` the
  model never writes would be read as a thought, the choice the DeepSeek V3 table made for the
  same reason: one table serves the deployments that name the line's older parsers. One
  departure from the older `kimi_thinking` parser, which read everything before `</think>` as
  the thought whether or not `<think>` came first: K2 Thinking starts in content here, so an
  output that closes a thought it never opened is content as written, the marker included (the
  template always writes the opener; the module tests pin the reading).
- **The id is a call given as data.** `<|tool_call_begin|>` opens a call only where
  `functions.NAME:N<|tool_call_argument_begin|>` follows it (the shaped header: `functions.`,
  which the gateway's older `kimik2` parser also reads without, the name, `:`, the index, and
  the whitespace the vendor's reader allows around the id); the name is read from the id, and
  the call carries the id as the model wrote it (`Format::call_id(CallId::Header)`: the line's
  templates render a turn's ids back into the prompt and a tool result names its call by that
  id, so the gateway numbers no K2 call). An id the header does not match
  opens no call: the opener and the id are the block's text (`Malformed`, since the block is a
  wrapper state). The arguments are one JSON value, closed by `<|tool_call_end|>` with nothing
  between, so a closing marker inside a string argument ends the call there (bellwether #16; the
  marker is one token the model cannot write as text), and the block's close ends a call still
  open with what arrived. A second `<|tool_call_begin|>` inside an open call is the call's text:
  a shaped call's opener may open no call, and the engine cannot hand its text back to a state
  that holds calls, so the table has no row from `call` into `call`; the templates close every
  call before the next.
- **Every marker is one token.** `<|tool_calls_section_begin|>`, `<|tool_call_begin|>`,
  `<|tool_call_argument_begin|>`, `<|tool_call_end|>` and `<|tool_calls_section_end|>` are each
  a token of the vocabulary, so a `max_tokens` cut cannot split one; the table declares no
  structural token.
- **What the table stands on.** bellwether records each of the six groups' hand-written sets with
  the vendor's tokenizer class in its sandbox (the class is the checkpoint's own code, which the
  reference recorder runs nowhere else): the render set whole, 24 cases a group, and of the parse
  sets the content and reasoning cases, three to seven of the sixteen common cases and two or
  three of the twelve turns. The call cases are refused at record time: the templates write a
  call's id and its arguments and never its name (a served model puts the name inside the id,
  `functions.NAME:N`, and the hand-written cases carry no id), so renaming a call leaves the
  rendered turn as it was and the recorder refuses the case as lossy. The corpus harness
  (`tests/bellwether_parse_fixtures.rs`) replays what is recorded from the fixture pin, five to
  ten cases a group, each as the reference says but the listed reasoning probe (bellwether #16,
  K2.7-Code, whose template alone renders a thought for that request). So the call shapes stand
  on the module's tests, which hold a hand-picked set of the turns the templates render for the
  shapes a tool-calling conversation takes (an answer, a call, two calls, content before a call, a
  thought and a call, the turn after a tool result, a call with thinking off, arguments that nest
  and hold text outside ASCII, a brace inside a string value), read whole and at every cut, and on
  the id contract. Two things the templates taught: K2
  Thinking, K2.5 and K2.6 (without `preserve_thinking`) keep the thought of a message that calls
  and render an answer's as `<think></think>`, so the thought-and-answer turn is rendered where
  the template keeps it (K2.7-Code, K2.6 with `preserve_thinking`); and the two Instruct
  templates differ in a block's indentation alone and render the same turns.
- **The forced tag is written from the table's layout.** A shaped call's tag needs the one
  spelling the chat template renders, and the table carries it (`Format::with_layout`): the id as
  `functions.{name}:{index}<|tool_call_argument_begin|>` with the call's number as a place of its
  own (`Segment::Index`, written as a run of digits, since the model counts its calls and no
  request knows the count ahead), the arguments one JSON value (the tool's schema, no parameter
  and nothing around it), `<|tool_call_end|>` as the call's close, nothing between two calls, and
  the thought closed by `</think>` with nothing after it. The calls sit in the table's block, so
  the tag is the block's ways in (from the turn's own state, or `</think>` first) around one or
  more calls and the block's close, as the tagged syntaxes' tags are; where blocks stand back to
  back, `</think>` stands once, before the first block alone. On an engine whose grammar
  starts after its reasoning parser has seen `</think>`, a K2 Thinking answer keeps its thought
  and the forced call follows it in the model's own syntax; a prompt that opens the thought (K2.5,
  K2.6, K2.7-Code) takes the thought closed first from an engine that starts at the first token.
  Before the table had its layout, the gateway handed a forced or required request to its older
  path, whose JSON-schema constraint made the model write the bare arguments after the thought,
  and the older parsers read that back as raw text (the module tests pin how the table reads
  those bytes: a thought and JSON content, no call). What the table leaves open: the recorded
  sets, and the live reading against the engine's own server.
- **`kimi` is this table with a second pair of markers for the thought.** `kimi()` builds the same
  rows and adds `◁think▷` and `◁/think▷`, the pair of the gateway's older `kimi` reasoning parser,
  which the older parsers paired with this line's calls. A thought `◁think▷` opens is a state of
  its own, which `◁/think▷` alone leaves: all between the two is the thought, a `</think>` and the
  markers of a call among it, as the older parser read it. A `◁think▷` the prompt writes opens no
  thought: the table names two turn anchors where `kimi_k2` names a turn opener, the turn's opener
  and `◁think▷` alone, so the output starts in the content behind the last anchor the prompt
  holds, whatever stands before it, as the older parser, which read no prompt, had it.
  No prompt leaves that state open, then, and the structural tags, which close a thought the
  prompt left open with `</think>`, never meet it. Two limits come with the anchor: a thought
  between `<think>` and `</think>` that the prompt left open and that quotes `◁think▷` is read
  from the content, its `</think>` shown there; and a prompt without the line's opener is replayed
  from behind its last `◁think▷`, and not at all where it holds none. A call's id is minted, not
  the header's: the older parsers left the ids of this name to the gateway, which numbers them by
  the conversation for a model it knows as Kimi by its name, and still does. No group of the
  registry reads with it: an operator names it. Under the gateway the name read alone gives way:
  the registry's table reads a model it knows, and a table another source's names select reads the
  others, as before the table came; `kimi` reads where nothing else does. Two departures from the
  older `kimi` parser: text before `◁think▷` is content when the output is read whole, as the
  older parser's streamed reading had it (its whole reading put that text in the thought); and a
  thought between `<think>` and `</think>` is read as a thought, where the older parser left it in
  the content with its markers.

## Ergo (`ergo`)

The table reads a turn as the checkpoint's response template describes it, behind a prompt that
opens the thought and closes it where thinking is off: the thought and the content as written,
nothing stripped; content on either side of a call; a call that writes no `arguments` member as a
call with an empty object. The format has no call id: the parser gives each call an id of its own,
as for every table, and which result answers which call is the chat template's to write.

What the table leaves out, for want of fixtures: no recorded set stands for the family yet, so
its unit case holds these readings, and nothing holds a shape a served checkpoint may add to them.

The tag of a forced call writes the template's text inside the markers. A table under the JSON
syntax takes the JSON family's tag where it says nothing else: the opener, a newline,
`{"name": NAME, "arguments": `, the arguments, `}`, a newline, the closer, which is how the Qwen
templates write a call. This checkpoint's template writes the object compact and with no newline
(`<ctrl3>{"name":NAME,"arguments":{…}}<ctrl4>`), and the table's layout says so: its call writes
the header `{"name":NAME,"arguments":` and the trailer `}`, and the tag takes both. The table
reads both spellings the same; its unit tests hold the tag and a turn in the template's spelling.

## ZAYA1 (`zaya`)

The turn is Qwen 3.5's under the tagged syntax: a thought between `<think>` and `</think>`, and
each tool call in the tags `<function=NAME>` and `<parameter=KEY>`, each value on a line of its
own. Where Qwen writes `<tool_call>` and `</tool_call>` around a call, the family writes
`<zyphra_tool_call>` and `</zyphra_tool_call>`, and Qwen's own markers are text to it.

The table is `qwen3`'s under the tagged syntax with those two markers in place of Qwen's, built
by the same function, so everything else reads and writes as under `qwen3`. The checkpoints'
template ends the generation prompt inside an open thought, as Qwen 3.5's does.

## Beam (`beam`)

The turn is the message frame of gpt-oss: a thought on the `analysis` channel, the answer on
`final`, each message closed by `<|end|>`, the turn ended by `<|return|>` or, after a call,
`<|call|>`. A call is a message of its own addressed to the tool by its bare name, ` to=NAME`
before the channel where gpt-oss writes `to=functions.NAME`, on the `analysis` channel under
`<|constrain|>xml`; its arguments are one `<rfl:parameter name="KEY">` element a key, the value
on a line of its own. Parallel calls are consecutive messages, `<|end|><|start|>assistant`
between two of them.

The tag takes the newline the template writes after it and the end the one before
`</rfl:parameter>`, so neither is the value's. The table names no reader, so a value reads as the
tagged tables read theirs, not by the parser the template declares: a value read as text keeps
the rest of its whitespace. The layout writes a forced call as the template renders one. The template closes every message with
`<|end|>`, the system's and the developer's too, so every generation prompt ends with it and the
turn's opener.
