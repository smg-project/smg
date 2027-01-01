`chat_template.jinja` is the unmodified Baidu template of
https://huggingface.co/baidu/ERNIE-4.5-21B-A3B-Thinking/blob/4341bb42644d5422859509fa25d41544c57181f8/chat_template.jinja
(Apache-2.0), the revision the bellwether render-parity suite pins, with the
final newline the repository's end-of-file hook adds. It writes `<think>` after
its message loop, outside any `add_generation_prompt` branch, so its generation
prompt opens the thought where the source walk sees none.

Run the focused test with `cargo test -p llm-tokenizer --lib a_prefill_the_rendered_bare_turn_opens_is_open`.
