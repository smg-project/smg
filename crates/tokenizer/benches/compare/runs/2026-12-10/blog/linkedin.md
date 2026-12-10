# LinkedIn

Two versions: a post (about 1,400 characters, under LinkedIn's 3,000 limit) and a shorter one. Attach
`../charts/decode.png` or `../charts/chat.png`; put the link to the long post in the first comment.

---

## Post

We wrote our own tokenizer for SMG, then benchmarked it against five others. Here is what came out, including where we lose.

Six implementations (SMG, fastokens, gigatoken, Hugging Face tokenizers 0.23 and 1.0-rc, tiktoken-rs), 16 model vocabularies, prompts from 256 tokens to 1M, cold and warm, on one core:

→ Encode: SMG is the fastest of the six on 105 of 192 measurements. fastokens takes 60, gigatoken 22.
→ Decode: 6.5x faster than fastokens and 29x faster than HF tokenizers. Streaming decode: 4.7x and 8.9x.
→ Chat templates: messages to token ids in 15 µs for a one-turn chat. The usual Python path takes 232 µs.
→ Load: 4.3x faster than fastokens, with 3.5x less peak memory on a 1M-token prompt.
→ Zero `unsafe` in the crate's own code, enforced by a lint.

Where we lose: on short prompts it has never seen, for plain byte-level BPE models (Llama 3, Qwen, DeepSeek), fastokens encodes about 1.5x faster than we do. That path is next on our list.

A tokenizer in a gateway is on the request path twice: once for the prompt, once for every generated token. So we measured all of it, not just encode throughput.

The harness, corpus script, raw results and exact commands are in the repo. Rerun it and tell us what you get.

Numbers: 4-vCPU cloud VM, 2026-12-10, medians of three rounds. [Replace after the bare-metal rerun.]

#LLM #Rust #Tokenizer #OpenSource #AIInfrastructure

---

## Shorter post

We built SMG's tokenizer from scratch in Rust, with no `unsafe` in our own code, and benchmarked it against fastokens, gigatoken, Hugging Face tokenizers and tiktoken-rs on 16 model vocabularies.

It is the fastest of the six on 105 of 192 encode measurements, decodes 6.5x faster than fastokens, and renders plus encodes a chat template in 15 µs.

It is not the fastest everywhere: fastokens beats us by about 1.5x on short cold prompts for Llama- and Qwen-style vocabularies.

Method, raw data and every command are in the repo. Link in the comments.
