"""The reference for tests/encode/grammar_vocabulary_parity.rs.

Prints, per `repo@revision`, the table row that test pins: the checkpoint's
vocabulary over the model's `vocab_size` as xgrammar's Hugging Face integration
(`TokenizerInfo.from_huggingface`) takes it from the checkpoint's own tokenizer,
as the BLAKE3 digest of every id's bytes, each prefixed by its length as a
little-endian u32. A fast (`tokenizer.json`) tokenizer's bytes are the token
spellings of `get_vocab()`, which that integration hands to the grammar
compiler with the vocabulary type; any other tokenizer's are the decoded bytes
it builds (`decoded_vocab`).

    pip install transformers xgrammar tiktoken blake3
    python grammar_vocabulary.py moonshotai/Kimi-K3@<commit> ...

The checkpoints' tokenizers are remote code: run it where that is acceptable.
"""

import json
import sys

from blake3 import blake3
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from xgrammar import TokenizerInfo

for checkpoint in sys.argv[1:]:
    repo, revision = checkpoint.split("@")
    with open(
        hf_hub_download(repo, "config.json", revision=revision), encoding="utf-8"
    ) as file:
        config = json.load(file)
    vocab_size = next(
        section["vocab_size"]
        for section in (config, config.get("text_config"), config.get("llm_config"))
        if section and section.get("vocab_size")
    )
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            repo, revision=revision, trust_remote_code=True
        )
    except AttributeError as error:
        # A model config this transformers release cannot validate: the
        # tokenizer.json loads without it.
        print(f"{repo}: tokenizer.json loaded directly ({error})", file=sys.stderr)
        tokenizer = PreTrainedTokenizerFast.from_pretrained(repo, revision=revision)
    if tokenizer.is_fast:
        vocabulary = [b""] * vocab_size
        for token, token_id in tokenizer.get_vocab().items():
            if token_id < vocab_size:
                vocabulary[token_id] = token.encode()
    else:
        assert len(tokenizer) == vocab_size, (len(tokenizer), vocab_size)
        vocabulary = TokenizerInfo.from_huggingface(
            tokenizer, vocab_size=vocab_size
        ).decoded_vocab
    digest = blake3()
    for token in vocabulary:
        digest.update(len(token).to_bytes(4, "little"))
        digest.update(token)
    print(f'    ("{repo}", "{revision}", {vocab_size}, "{digest.hexdigest()}"),')
