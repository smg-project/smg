# LinkedIn

Two versions: a post (about 1,750 characters, under LinkedIn's 3,000 limit) and a shorter one. Attach
a PNG export of `../charts/decode.svg` or `../charts/chat.svg`; put the link to the long post in the first comment.

---

## Post

Pushing tokenization to the frontier: what fifteen weeks and 451 commits bought us.

In August, SMG's tokenizer was a wrapper around Hugging Face tokenizers and tiktoken. Today it has its own encoders, decoders, streaming decoders and chat-template path, in Rust, with zero `unsafe` in our own code. We built it for one job: the request path of an LLM gateway.

How we know it is correct:
→ 875 models checked against recordings of each model's own tokenizer: 20,508 encodes, 7,598 streaming decodes, zero differences.
→ Where another tokenizer disagreed with ours on 3,489 adversarial strings per model, we asked Transformers. It sided with SMG every time (797 of 797).

How fast it is, against fastokens, gigatoken, HF tokenizers 0.23 and 1.0-rc, and tiktoken-rs, on 16 model vocabularies:
→ Decode: 6.7x faster than fastokens, 30x faster than HF tokenizers. Streaming decode: 4.8x and 9.2x.
→ Chat templates: messages to token ids in 14 µs for a one-turn chat. The usual Python path takes 231 µs.
→ Encode: lowest time of the six on 116 of 192 measurements.
→ Load: 4.3x faster than fastokens, with 3.5x less peak memory on a 1M-token prompt.

Where we lose: on short prompts it has never seen, for plain byte-level BPE models (Llama 3, Qwen, DeepSeek), fastokens encodes about 1.5x faster than we do. That path is next.

What made the pace possible was writing the test before the engine: reference fixtures first, then benchmark gates that block a merge, then the code.

The harness, corpus script, raw results and exact commands are in the repo. Rerun it and tell us what you get.

Numbers: 4-vCPU cloud VM, 2026-12-10, medians of seven rounds. [Replace after the bare-metal rerun.]

#LLM #Rust #Tokenizer #OpenSource #AIInfrastructure

---

## Shorter post

Fifteen weeks ago SMG's tokenizer was a wrapper. Now it is its own engine in Rust, with no `unsafe` in our own code.

It matches each model's reference tokenizer on all 875 models we check (28,106 cases, zero differences). It decodes 6.7x faster than fastokens, renders and encodes a chat template in 14 µs, and has the lowest encode time of six implementations on 116 of 192 measurements.

It is not the fastest everywhere: fastokens beats us by about 1.5x on short cold prompts for Llama- and Qwen-style vocabularies.

Method, raw data and every command are in the repo. Link in the comments.
