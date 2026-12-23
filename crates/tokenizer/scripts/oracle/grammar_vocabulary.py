"""The reference for tests/encode/grammar_vocabulary_parity.rs.

Prints, per `repo@revision`, the table row that test pins: the checkpoint's
vocabulary as a grammar compiler gets it from the checkpoint's own tokenizer
(`xgrammar.TokenizerInfo.from_huggingface` over the model's `vocab_size`),
as the BLAKE3 digest of every id's decoded bytes, each prefixed by its length
as a little-endian u32.

    pip install transformers xgrammar tiktoken blake3
    python grammar_vocabulary.py moonshotai/Kimi-K3@<commit> ...

The checkpoints' tokenizers are remote code: run it where that is acceptable.
"""

import json
import sys

from blake3 import blake3
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from xgrammar import TokenizerInfo

for checkpoint in sys.argv[1:]:
    repo, revision = checkpoint.split("@")
    with open(
        hf_hub_download(repo, "config.json", revision=revision), encoding="utf-8"
    ) as file:
        config = json.load(file)
    vocab_size = config.get("vocab_size") or config["text_config"]["vocab_size"]
    tokenizer = AutoTokenizer.from_pretrained(
        repo, revision=revision, trust_remote_code=True
    )
    assert len(tokenizer) == vocab_size, (len(tokenizer), vocab_size)
    digest = blake3()
    for token in TokenizerInfo.from_huggingface(
        tokenizer, vocab_size=vocab_size
    ).decoded_vocab:
        digest.update(len(token).to_bytes(4, "little"))
        digest.update(token)
    print(f'    ("{repo}", "{revision}", {vocab_size}, "{digest.hexdigest()}"),')
