`chat_template.jinja` is the unmodified Xiaomi template from
https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92/chat_template.jinja
(MIT license). It is kept locally without network access to pin its digest and
verify named-macro inlining parity against unlowered MiniJinja rendering.

Run the focused tests with `cargo test -p llm-tokenizer --lib macro_inline`.
