# Notes on the grammar

`src/grammar.rs` derives a structural tag from a table and the request's tools. These notes say how,
syntax by syntax, how the tag is wrapped when the prompt leaves the thought open, and which tags are
pinned to the ones the gateway's older parsers hand-wrote.

## The grammar

`Format::grammar` derives the tree from the table. A region of the table (a call, a block of calls,
the thought, the answer) is opened by the terminal of a row into its state and closed by the
terminal of a row back to a state it is entered from; the terminal every state has a row for is the
end of the turn, which ends whatever is open and closes no region of its own. So the call markers
are the rows into and out of the arguments state, the block markers the rows into and out of the
wrapper state the calls sit in, and the thought's close the row from the reasoning state back to
where the thought opened; the request's tools give each call its name and schema. What the syntax
inside the markers constrains comes from the call syntax: a JSON object around each tool's schema
for the JSON family; the engines' `glm_xml` style of a schema for keyed arguments in the compact
spelling, its values free of the markers that end a call as the other keyed values are, and the
table's own tags written one pair per property for Ling's newlines and Hy4's suffixed tags (the
`keyed` module); `<function=` and `<parameter=` tags, one per property, for Qwen 3.5's and
Seed-OSS's tagged syntax (the `tagged` module); a tag grammar per parameter for DSML,
one per property for a strict tool, with an optional blank line when an invoke may take none; for
Kimi K3's XTML, one argument tag per property of the schema (the `xtml` module); `<invoke name="…">`
blocks of `<parameter name="…">` tags for MiniMax M2 (the `attributed` module); Python calls, one
per line or as a list, each value in the template's spelling, for Olmo 3 and LFM2.5 (the `pythonic`
module); xLAM's bare list of JSON objects, written from the tools alone since its table has no
markers; for MiniMax M3, the XML tree of elements with the table's separator before every tag (the
`xml` module); Gemma's `call:NAME{key:value}` spelling, the keys sorted and each string between the
table's tokens, `<|"|>` for Gemma 4 and `<escape>` for FunctionGemma, which also writes a null as
`None` (the `gemma` module); for Inkling, the call marker and a JSON object whose `args` the
schema accepts, wherever the marker stands in a message. The forced call's format (`forced`) derives
no tag: its constraint is the request's own schema, which the gateway writes. The gateway's old
parsers wrote these tags
by hand, one function per parser; where one exists for a format Symphony has, the derived tag is
pinned to it in the tests, so the switch changes nothing an engine sees but the lead of a call the
request owes where the engine names no start and the thought is open, and a block's way in behind
that lead, both described below.

With the prompt's reasoning still open, the tag is wrapped in a prefix: free text that can write
none of the table's markers but the thought's own, nor the call syntax's inner tags, with nothing
owed at its end, so the forced call follows the reasoning instead of replacing it, as the gateway's
`wrap_in_reasoning_prefix` does, except before a call the request owes (below). The text is the
thought and its close where the engine applies the
grammar from the first token, and a newline or nothing where the engine runs a reasoning parser and
applies the grammar only after the model's own close; a prefix the thought's close ended would be
owed a second time there, and the model would fill the gap with a fabricated observation and answer.
Where the prompt opened no thought and the thinking switch alone holds it open, as the Qwen3
hybrid and GLM 4.5 templates do, that first-token text starts with the thought's opener
(`Format::grammar_opening_the_thought`, `Format::answer_grammar_opening_the_thought`). The reader
starts outside the thought, and only the opener puts the text in it.
Before a call the request owes (`tool_choice` `required`, a named function), the text cannot write
the thought's close: the close follows the text, once or not at all, and the calls follow at once.
Where the calls sit in a block with a way in that writes that close first, the way in gives it up
there and the block opens from its opener alone, so the close stands once. Where no lead writes
it and blocks stand back to back (several calls the request owes), the tag writes that close
once, before the first block alone: behind a block it would close nothing. On a prompt that opens
no thought, a call the request owes takes no way in through the close at all: no thought stands
open there, since the tag offers none or its lead writes the close itself.
So no prose stands between a close the model writes and the call, and an engine that applies the
grammar after the model's own close reads the text it read before. The Lark spelling keeps the
close writable in the text, since its lexer ends a text at one following word.
Where no call is owed, the tag of the `attributed` syntaxes and of a call given as data takes no
free-text prefix: an engine could end it inside the call's marker and write the rest as free text, a
call no tag constrains. Its own free text holds the thought.
A table without a thought has nothing to wrap, and the tag comes back as it is; a thought that
closes only into the block has no prefix, its close being its own way in, and the table gives `None`
rather than a tag the model could write inside its thought; a thought that closes into the text
after it, as MiniMax M3's does, takes the prefix with that close as its own. Kimi K3's tag takes no prefix: the block of calls can be
entered from the turn itself, from the thought or from the answer, and the tag has one way in per
state: from a region with a close of its own, that close and then the row into the block from where
the close returns; from any other state, its own row into the block. So the model closes whatever
the prompt left open on its way to the calls, whichever that was.

With the prompt's reasoning closed and the thought left to the model, which a table says with two
rows from the turn's own state, one opening the thought and one closing an empty one (MiniMax M3's;
its generation prompt adds no opener), the tag admits first what the model would write: the thought, its text free of the table's markers, and its close;
or the bare close the turn's start also has a row for, which the model writes for an empty
thought; or nothing. Then the calls. A forced call is written at once, so without this the tag
would take the thought away, and the model, held to the call from its first token, answers worse
than it reasons. Where the generation prompt itself ends with that close (a request with thinking
switched off: the template closed the thought in the model's place, `Format::thought_closed`), a
forced call starts at once: its tag holds no thought and no second close. The `auto` tag still
admits them. A JSON answer's grammar takes no closed reading (`Format::answer_grammar_for`): asked
as on a prompt with no marker it admits them too. A caller that read the prompt closed asks the
answer as after the thought (`reasoning_open` with `GrammarStart::AfterReasoning`) and gets the
schema alone, as the gateway does.

Inkling's named JSON takes the tag the gateway's old Inkling parser writes, the call marker its
trigger inside whatever message the model is writing. Mistral's named arguments take a tag per tool
from `[TOOL_CALLS]`, the name and `[ARGS]` to the tool's schema, with no end, as the template writes
nothing after the object; where the named-arguments call has a close of its own and sits in a block
(DeepSeek V3.1's `<｜tool▁call▁begin｜>NAME<｜tool▁sep｜>{…}<｜tool▁call▁end｜>`, V3's fenced call), the
calls go between the block's ways in and its close, each the call's opener, the name and the marker,
the tool's schema and the call's close, with what the table says the template writes between two
calls (V3's newline) before every call after the first, as the tagged syntaxes' calls do. The
marker itself stays writable in the free text before the calls: it opens no call without the
opener, and V3's is a code fence a thought may hold. Llama Nemotron's list takes one tag around it, `<TOOLCALL>`, the tools'
calls as a JSON list, `</TOOLCALL>`; xLAM's bare list is the same list with no tag, alone in the
turn. A table without calls gives `None`, and the gateway takes the JSON-schema path for it.

## What a table read from a response template adds

A table read from a response template has rows of its own (`Format::framing`,
`Format::stop_tokens`). A framing state, whose text the template drops, lies between the messages
as a wrapper state does: a way in passes through it, and it holds no answer. A stop token ends the
region it closes at the model's stop, and the stop decoder hides it, so no tag writes it: a
region's close is never one, no way in steps on one, and an answer a stop token may close ends with
nothing after its JSON. Such a table may also have a layout (`Format::with_layout`): its tags then
write the thought and the answer with the text the layout writes around them. For a call given as
data, the tag writes its tagged parameters as the table's layout says the model's chat template
writes them (the `shaped` module), or, where the arguments are one JSON value, the tool's schema
right after the header the layout spells (Kimi K2's `functions.NAME:N<|tool_call_argument_begin|>`,
the call's number a place of the layout's own written as a run of digits); where the calls sit in a
block of the table's, between the block's ways in and its close as the tagged syntaxes' calls are.
A registry table may carry a layout of its own for this (Kimi K2's), and a table without a layout
has no tag.

The thought's close a tag writes is the row from the reasoning state back to where the thought
opened, the one the table's layout names where the template closes the thought more than one way.
The rows a way in follows are a path through the template's framing, the shortest the table has:
one row for Kimi K3, and more where a template frames each message (the thought's close, the row
that starts the next message, the row into the block), so a state with no row of its own into the
block still has a way in when the framing leads there.

`Format::grammar_for` takes what the request asks as `Options`, one call among them: a named
function, or `parallel_tool_calls: false`. Every syntax's tag then stops after its first call
(`stop_after_first`), a region that holds calls (a block, a list, Python's calls) holds that one,
and the call's end carries the terminal that ends the turn wherever the model stands, where the
table has one (Kimi K3's message close), since nothing may follow; a turn a stop token ends has
nothing after the call.

Where a call is required and several are allowed, a table whose layout says what its template
writes between two calls (`Layout::between_calls`) takes one or more calls with that text after
each (once or twice in the tag built from the table's markers, between two calls and before the
turn ends). On the closed one-call-a-block tables, optional words that hold none of the triggers
(nor the turn's end) may follow the calls, so no call follows them and the turn's end comes last
where the table writes one. Block syntaxes (`block_of`), markerless `mistral_v13`, and tags written
from the layout (`beam`, `muse_spark`, where `layout.after_calls` follows the last) take no free
text after the calls. A table that says no such text keeps the tag that opens in free text, unless
it writes its calls as a JSON list, Python's calls or MiniMax M3's XML block: then it takes that
block once, the tag stops after it (`stop_after_first`), and several calls go inside it. In a block
syntax the text between two calls is written inside the block, and none stands between two blocks.

`Format::answer_grammar` is the tag for an answer that is JSON a schema accepts, the
`response_format` of a request, from the same table: the rows into the state the answer is written
in, the schema, and the answer's close with the end of the turn. Where the output starts in
content, as in ChatML's tables, it is the schema alone, and it takes no free-text prefix when the
prompt left the model inside its thought: the prefix leads a forced call because the call's markers
are excluded from it, so the marker the model writes can only open the tag, but an answer has no
marker, nothing in free text says where the schema begins, and the model would write a fence or a
note around its JSON with the end of the turn masked, once its text has left the schema, until a
whole JSON follows. So the schema stands alone where the engine runs a reasoning parser and applies
the grammar after the model's own close, and where the engine does not say where it starts, the
engine's own constraint applied where the engine starts; where it says it starts at the first
token, the thought as a tag closed by its own marker leads the schema, so the model thinks before
it answers and free text cannot run on after the close. A gateway derives the answer's tag for the
engine each attempt selects, so a pool whose engines start the grammar at different places (one at
the first token beside one that does not, during a rolling upgrade, say) gives each engine its own
shape; `GrammarStart::Either`, the start such a pool names, keeps the prefix for a forced call,
whose tag is built once for the pool (an answer grammar asked for it still takes the prefix,
loosely, as before, though the gateway no longer asks for one). A table may bound the runs of whitespace the answer's JSON holds between
its tokens (`Format::bounds_answer_whitespace`, written as xgrammar's `max_whitespace_cnt` on the
answer's schema node; an xgrammar before 0.2.7 ignores the key): a model held to its answer's JSON
after a long thought, by an engine that starts the grammar at the first token, may drift into tabs
and newlines the schema's grammar otherwise admits without end. LFM2.5's table and MiniMax M3's
bound them to thirty-two, which leaves four-space indentation seven levels deep; the calls'
values are never bounded.

`Format::answer_opened` says the prompt opened the answer itself: the table writes the answer in a
region of its own and the prompt's replay ends inside it, as where a template writes the region's
opener for a request with thinking switched off. The model then writes neither a thought nor the
way in, so the answer's grammar is `Format::opened_answer_grammar`: the schema, then the answer's
close and the end of the turn as `Format::answer_grammar` ends it, with no rows into the state and
no thought, from the first token whatever the engine's start. A table whose answer is the turn's
own state has no such region: no prompt opens it and it has no such grammar. A call the request
owes on such a prompt takes `Format::opened_call_grammar`, since the tag of `Format::grammar_for`
starts where the turn starts and the model stands inside the answer: the tag leads with the way
from the answer to the calls (XTML's block of calls: its way in from the answer for one call, and
for several the answer's close once and then the ways in that close nothing; another table whose
calls sit in a block has no such tag; else the answer's close and the
rows back to the turn's own state, or the turn's text where the close lands there, as a template
writes it between two messages), with no thought and no free text. A caller that also
asks whether the prompt leaves the model inside its thought (`Format::reasoning_open`) asks
`Format::left_inside`, which says both from one replay of the prompt.

Where the thought is a message of its own before an answer that is another (Inkling's: the
thought's close ends every message alike, and the next message's opener says what it is), and the
prompt opens no thought, the tag admits the thought first, closed and the next message opened, with
the way into the answer owed after it (the message needs its kind), and leaves the way in optional
on its own (`Format::thought_message`). An engine that starts the grammar after its reasoning
parser hands over at the answer's opener, not at the thought's close, and has consumed the way in
when the grammar starts; one that starts at the first token writes it. The engine's start
(`GrammarStart`) says where the grammar starts on a prompt that opens the thought; on one that
opens none it tells the two apart only when it names the first token, when the way in is written
outright: an engine that says it starts after its parser may gate on that parser whatever the
prompt (one engine) or only when the request asks for reasoning (another), and the tag fits both.
So at the gate, past the model's own opener, the tag's thought and the way in are open to the
model once more, and a model held to a JSON it had not planned writes one of them again about two
times in three; the table reads the kind said again inside a body as the kind, as the family's own
parsers do, and the answer is the bare JSON either way (the `inkling` notes in `tables.md`). A kind
said again inside a body is no close of the thought to the derivation (`Format::is_kind_switch`: a
row from one body into another on the marker that opens that body from the turn's own state, in a
table whose turn starts in the frame between its messages), so the thought's message keeps its
close in the tag; a thought that closes into the text after it, in a table whose turn starts in
that text (MiniMax M3's), keeps that close.
Before this, the tag wrote the way in as its `begin`, and an engine that had consumed the model's
own opener forced it again: the answer reached the client as `<|content_text|>{...}`; and the
way in was optional after the thought too, which admitted a message without a kind.

Whether a thought comes before the call or the answer is the table's, not the syntax's: a table
whose template writes the thought before every call and answer (`Format::thinks_first`) gets it
written first, its opener, its text and its close, where the prompt has not opened it; every other
table leaves the thought to the model, as gpt-oss's template leaves its analysis channel.

Where the calls' tag starts after the thought's close, it begins with what the template writes
there, the layout's `Message::after` of the thought: after the gate of an engine that holds the
grammar back until its reasoning parser has seen the close (`GrammarStart::AfterReasoning`), after
the thought the prompt closed, and after the thought a free-text prefix or a tag of the thought
wrote. A registry table may carry that part of its layout alone (Seed-OSS's newline before every
call, `"\n" + <seed:tool_call>` in its template; the two newlines of the Qwen3, MiniCPM5 and dots3
templates and the one of GLM 4.6's: `formats::thought_layout`), and a table without one (MiMo's
`qwen3_tagged_direct`, whose template writes what follows right after the close) writes the calls at
once, as before. Besides writing what the model was trained on, this keeps the call's marker from
being the grammar's first text: an engine that takes a call marker the model writes inside its
thought for the thought's end (Seed-OSS rehearses the call format while thinking) would otherwise
start the forced call there, and an engine that masks such a marker while the model reasons, when
the grammar cannot start with it, cannot do so when the tag begins with the newline. Where a
checkpoint's tokenizer joins the close to the line breaks after it (Ripple's `</think>\n\n` encodes
as `</`, `think`, `>\n\n`), an engine whose reasoning parser ends the thought on that token starts
the grammar behind the line breaks; for such a table (`Format::thought_close_joins_after`), that
text is optional on `AfterReasoning` and for owed calls on `Unknown` and `Either`, `auto` on
`Unknown` and `Either` drops the free-text prefix so a call opener cannot split across an empty
seam, and `FirstToken` stays required. Where the prompt leaves the thought closed and the engine
starts the grammar at the first token, or does not say where (the grammar may then start at the
turn's own start, where nothing stands after a close), such a table's tag is still the calls at
once (the thought is not admitted before them: the shape MiniMax M3's bare-close row gives is the
one that would), save Seed-OSS (`admits_thought_before_calls`): its template has no thinking toggle
and opens no thought in the prompt, so before a call the request owes its tag admits
`<seed:think>…</seed:think>` (holding call markers as thought text) and an optional newline ahead
of the calls. Where the prompt closed the thought itself
and wrote the template's text after it (a request with thinking switched off: Qwen3's
`<think>\n\n</think>\n\n`), the tag owes that text on no start, or it would write the newlines a
second time; the gateway reads it from the rendered prompt as it reads `reasoning_open`
(`Format::thought_closed`, `Options::thought_closed`), and a thought the model writes anyway carries
its own. GLM 4.6's thinking-off prompt ends with the bare `<think></think>`, so its newline stays the
tag's to write. An answer's tag keeps the schema alone after the close, the engine's own constraint,
which the registry's tables leave to it unless they bound the answer's whitespace: such a table
sends the schema alone as the tag of its node, where the bound is written.

A marker that is one token of the model's vocabulary (`Format::marker_tokens`: a terminal, a
structural token, one of the syntax's own tags (`CallSyntax::tag_texts`), or a token inside one) is
written as that token (`Grammar::Token`) wherever a tag writes it inside a tag or between tags, so
the model cannot spell it in ordinary tokens there; a tag's begin and end and its triggers stay
text, as the engines' `triggered_tags` takes them.

A tag can be spelled in the older structural-tag vocabulary (`Grammar::in_older_vocabulary`) for an
engine whose grammar compiler predates xgrammar 0.1.34 (0.1.33 added `optional`, `plus` and `star`,
and 0.1.34 is the first release that also accepts an unlimited element before a sequence's end):
they are spelled with the nodes every version reads: an optional
content as the choice with the empty text, a repetition as a `tags_with_separator` of the repeated
tags (or of a tag with an empty begin and end around the repeated item, which then carries the
enclosing tag's end among its texts' excluded strings, since that end stopped them before), a
separated list as one such list with its separator; a list that does not end its sequence takes the
constant text after it as the end of a tag around it, as the older analyzer asks, words that may
follow an unlimited element are left out, and a text that is
the last thing before its tag's end leaves out the excludes that end makes redundant (the older
matcher cannot build the text otherwise). On the newer xgrammar the spelling compiles to the same
token masks at every step (apart from words after an unlimited element); an engine whose grammar
compiler predates 0.1.34 no longer refuses the request at compile time. The gateway spells the tags
it sends so where a worker's engine needs it.

A grammar becomes the text a request carries in one place, `Grammar::spelled`, by the grammar
backend the worker's engine runs (`GrammarBackend`): for xgrammar the structural tag above, byte
for byte, in the vocabulary the compiler reads; a backend with no spelling of the tree refuses the
grammar by name there (`Unspelled`), before the request leaves, rather than sending a text the
engine's compiler would reject with its own words after the prompt ran. What the gateway does
with that refusal follows what the request asked and whose table reads the output: the response
template's table, which alone can write its forced call or answer, refuses by the backend's name, as
does the whole turn; under `auto` the grammar counts as a tag the table does not have, whatever the
table, and so does a registry table's forced call or answer, which the older registry decides as it
did before the table constrained it.

The llguidance backend takes the same tree as one Lark text (`Grammar::to_lark`), spelled for the
worker's vocabulary (`AddedTokens`: its added tokens by text, and its end-of-sequence token). That
backend reads every added token as a special token, which no byte literal and no text lexeme
matches, so the spelling names them: a fixed word the vocabulary has as a token is the token beside
its bytes, `(<tool_call> | "<tool_call>")`; free text is a text lexeme interleaved with the added
tokens it may hold (every added token except one equal to, holding or standing inside a word the
text may not hold), and a token that begins or ends such a word spelled across several tokens gets
one transition in every state of the text, after a text that may not end with the word's leading
bytes (nor, in the state of the token the word begins with, be the bytes between the two tokens) and
into a text that may not start with its remaining bytes (a later token of the word read as its
bytes); a token the text leaves out is read as bytes wherever a word holds it; the words a text may
not hold are the `& ~` operators of its lexeme's regex. A fixed word that follows free text is
folded into the text's head, since the lexer takes the longest match and a greedy lexeme would run
past the word: the text ends at the word's bytes through a lazy lexeme or at the word's leading
token by itself; a token node that follows the text is reached by the token alone, never by its
bytes, so a vocabulary without the token refuses the grammar. A JSON schema is `%json {...}`, its
whitespace bound the backend's `whitespace_pattern`; a
schema in an XML style, a schema that accepts nothing, an embedded EBNF grammar and a token the
vocabulary lacks have no Lark spelling and refuse the grammar by name (`Inexpressible`). The one
loosening is named in the text's notes (`Lark::notes`): a schema's excluded words are not held out
of its strings, which the backend's JSON cannot do.

The outlines backend builds a regular expression from one JSON schema and nothing wider, so its one
spelling is a JSON schema alone (`Spelling::JsonSchema`, `Grammar::json_schema_alone`): an answer
the engine starts at the schema, in the plain JSON style and with no excluded words, written as the
schema's text; its whitespace bound is not written, as an older xgrammar ignores it. A tag, a schema
the template's text leads or follows, a schema in an XML style or one with excluded words has no
outlines spelling and is refused by the backend's name (`Unspelled`).
