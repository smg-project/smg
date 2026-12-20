"""CPU-only checks for the answers a test states with a logprob per token."""

import importlib
import json
import re
from types import SimpleNamespace

import httpx
import pytest
from fixtures.mock_answers import (
    MockAnswers,
    class_workers,
    clear_class_workers,
    set_class_workers,
)
from infra.constants import WorkerType
from infra.no_startup_profile import no_startup_profile  # noqa: F401
from infra.worker import Worker

# The module, not the fixture function fixtures.__init__ exports under the same name.
answers_module = importlib.import_module("fixtures.mock_answers")


def _model_dir(path, model, pre_tokenizer, decoder=None, added_tokens=None, normalizer=None):
    """A model directory holding ``tokenizer.json`` of ``model``,
    ``pre_tokenizer`` and ``decoder``, written as the file a model ships:
    every tokenizers release loads it, where the Python API to build one
    differs (1.x builds no byte-level or Metaspace pre-tokenizer)."""
    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": list(added_tokens or ()),
        "normalizer": normalizer,
        "pre_tokenizer": pre_tokenizer,
        "post_processor": None,
        "decoder": decoder,
        "model": model,
    }
    (path / "tokenizer.json").write_text(json.dumps(tokenizer))
    return str(path)


_BYTE_LEVEL = {
    "type": "ByteLevel",
    "add_prefix_space": False,
    "trim_offsets": True,
    "use_regex": True,
}


def _bpe(vocab, merges=(), *, unk_token=None, byte_fallback=False, ignore_merges=False):
    return {
        "type": "BPE",
        "dropout": None,
        "unk_token": unk_token,
        "continuing_subword_prefix": None,
        "end_of_word_suffix": None,
        "fuse_unk": False,
        "byte_fallback": byte_fallback,
        "ignore_merges": ignore_merges,
        "vocab": vocab,
        "merges": [list(merge) for merge in merges],
    }


def _byte_level_bpe(path, vocab, *, whole_words, added_tokens=None):
    """A byte-level BPE over ``vocab`` with no merges. ``whole_words`` looks a
    pre-tokenized word up whole (Llama 3's ``ignore_merges``); without it each
    byte is its own token."""
    return _model_dir(
        path,
        _bpe(vocab, ignore_merges=whole_words),
        _BYTE_LEVEL,
        _BYTE_LEVEL,
        added_tokens=added_tokens,
    )


@pytest.fixture
def model_dir(tmp_path):
    """A model directory whose byte-level ``tokenizer.json`` knows a few words:
    the shape of the models' tokenizers, every id decoding to its own piece."""
    vocab = {"the": 1, "Ġcapital": 2, "Ġof": 3, "Ġfrance": 4, "Ġis": 5, "Ġparis": 6, ".": 7}
    return _byte_level_bpe(tmp_path, vocab, whole_words=True)


@pytest.fixture
def byte_model_dir(tmp_path):
    """A model directory whose byte-level ``tokenizer.json`` holds single bytes
    alone: ``é`` (``Ã`` ``©`` byte-level) is two ids, and U+FFFD (``ï`` ``¿``
    ``½``) three."""
    vocab = {"c": 0, "a": 1, "f": 2, "Ã": 3, "©": 4, "ï": 5, "¿": 6, "½": 7}
    return _byte_level_bpe(tmp_path, vocab, whole_words=False)


def _byte_fallback_model(
    path,
    extra_decoders=(),
    *,
    before_decoders=(),
    added_tokens=None,
    normalizer=None,
):
    vocab = {"<unk>": 0, **{f"<0x{byte:02X}>": byte + 1 for byte in range(256)}}
    model = _bpe(vocab, unk_token="<unk>", byte_fallback=True)
    decoder = {
        "type": "Sequence",
        "decoders": [*before_decoders, {"type": "ByteFallback"}, {"type": "Fuse"}, *extra_decoders],
    }
    return _model_dir(path, model, None, decoder, added_tokens=added_tokens, normalizer=normalizer)


@pytest.fixture
def fallback_model_dir(tmp_path):
    """A model directory whose ``tokenizer.json`` spells every character as
    ByteFallback byte tokens (``<0xC3>``), as Llama 2's spells one it lacks:
    an incomplete run decodes as a whole to U+FFFD, the complete characters
    before it included."""
    return _byte_fallback_model(tmp_path)


@pytest.fixture
def tainted_fallback_model_dir(tmp_path):
    """A ByteFallback directory whose decoder turns ``^b`` into U+FFFD: after
    ``a|b`` the retained prefix ``\ufffd`` triggers ``tainted_run``, so the
    third byte token streams as U+FFFD instead of ``c``."""
    return _byte_fallback_model(
        tmp_path, [{"type": "Replace", "pattern": {"Regex": "^b"}, "content": "\ufffd"}]
    )


@pytest.fixture
def mixed_fallback_byte_level_model_dir(tmp_path):
    """A ByteFallback+ByteLevel directory whose decoder rewrites ``^b$`` to
    ``x\u00c3`` before ByteLevel: ``ab`` retains ``x\ufffd`` at stream end,
    where ``finish_byte_level_chain`` cuts ``0xC3`` and emits an extra ``x``."""
    return _byte_fallback_model(
        tmp_path,
        [{"type": "Replace", "pattern": {"Regex": "^b$"}, "content": "x\u00c3"}, _BYTE_LEVEL],
    )


@pytest.fixture
def mixed_fallback_byte_level_rewritten_model_dir(tmp_path):
    """A ByteFallback+ByteLevel directory where a post-ByteLevel ``Replace``
    rewrites U+FFFD to ``y``, hiding the trailing ``0xC3`` cut from a trailing
    U+FFFD check while ``finish_byte_level_chain`` still emits an extra ``x``."""
    return _byte_fallback_model(
        tmp_path,
        [
            {"type": "Replace", "pattern": {"Regex": "^b$"}, "content": "x\u00c3"},
            _BYTE_LEVEL,
            {"type": "Replace", "pattern": {"String": "\ufffd"}, "content": "y"},
        ],
    )


@pytest.fixture
def empty_prefix_fallback_model_dir(tmp_path):
    """A ByteFallback directory where ``^b`` decodes to ``""`` and ``^c$`` to
    ``X``: the empty retained byte prefix is truncated before id 3, which then
    streams as ``X`` instead of ``c``."""
    return _byte_fallback_model(
        tmp_path,
        [
            {"type": "Replace", "pattern": {"Regex": "^c$"}, "content": "X"},
            {"type": "Replace", "pattern": {"Regex": "^b"}, "content": ""},
        ],
    )


@pytest.fixture
def normalized_byte_fallback_model_dir(tmp_path):
    """A ByteFallback directory with added token ``N`` normalized to ``<0x41>``,
    a ``Replace(<0x41> -> N)`` stage ahead of ByteFallback, and ``^N$ -> ""``
    after Fuse."""
    added = [
        {
            "id": 257,
            "content": "N",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": True,
            "special": False,
        }
    ]
    return _byte_fallback_model(
        tmp_path,
        [{"type": "Replace", "pattern": {"Regex": "^N$"}, "content": ""}],
        before_decoders=[{"type": "Replace", "pattern": {"String": "<0x41>"}, "content": "N"}],
        added_tokens=added,
        normalizer={"type": "Replace", "pattern": {"String": "N"}, "content": "<0x41>"},
    )


@pytest.fixture
def lost_pending_fallback_model_dir(tmp_path):
    """A ByteFallback directory where ``^b$ -> ""`` plus post-Fuse regexes leave
    four pending byte tokens that trigger ``lost_pending_run`` at token 7."""
    return _byte_fallback_model(
        tmp_path,
        [
            {"type": "Replace", "pattern": {"Regex": "^b$"}, "content": ""},
            {"type": "Replace", "pattern": {"Regex": "^\ufffd{3}$"}, "content": "ab\u00e9"},
            {"type": "Replace", "pattern": {"Regex": "^\ufffd$|\u00e9x*$"}, "content": "\u00e9xxx"},
        ],
    )


@pytest.fixture
def four_pending_fallback_model_dir(tmp_path):
    """A ByteFallback directory where ``^ax{1,4}$ -> a`` keeps four empty-delta
    byte tokens pending behind non-empty prefix ``a``."""
    return _byte_fallback_model(
        tmp_path,
        [{"type": "Replace", "pattern": {"Regex": "^ax{1,4}$"}, "content": "a"}],
    )


@pytest.fixture
def sentencepiece_fallback_model_dir(tmp_path):
    """A Llama 2 / TinyLlama-shaped ByteFallback chain where a standalone ``▁``
    token decodes to ``""`` after ``Strip`` without being a byte token."""
    vocab = {
        "<unk>": 0,
        **{f"<0x{byte:02X}>": byte + 1 for byte in range(256)},
        "▁": 257,
        "▁The": 258,
        "▁capital": 259,
    }
    model = _bpe(vocab, unk_token="<unk>", byte_fallback=True, ignore_merges=True)
    decoder = {
        "type": "Sequence",
        "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0},
        ],
    }
    pre = {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": True}
    return _model_dir(tmp_path, model, pre, decoder)


@pytest.fixture
def stripped_byte_model_dir(tmp_path):
    """A model directory whose byte-level ``tokenizer.json`` strips a trailing
    space after the byte-level stage and holds ``ĠÃ`` (a space and the first
    byte of ``é``) as one id."""
    model = _bpe({"Ġ": 0, "Ã": 1, "©": 2, "ĠÃ": 3}, merges=[("Ġ", "Ã")])
    strip = {"type": "Strip", "content": " ", "start": 0, "stop": 1}
    decoder = {"type": "Sequence", "decoders": [_BYTE_LEVEL, strip]}
    return _model_dir(tmp_path, model, _BYTE_LEVEL, decoder)


@pytest.fixture
def anchored_replace_model_dir(tmp_path):
    """A model directory whose decoder fuses tokens and rewrites ``^abcd$`` to
    ``abc``: full-prefix decoding sees ``^abcd$`` at id 3 while a rolling
    streaming window sees ``bcd``."""
    model = _bpe({"a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "cd": 5}, merges=[("c", "d")])
    decoder = {
        "type": "Sequence",
        "decoders": [
            {"type": "Fuse"},
            {"type": "Replace", "pattern": {"Regex": "^abcd$"}, "content": "abc"},
        ],
    }
    return _model_dir(tmp_path, model, None, decoder)


@pytest.fixture
def anchored_tail_replace_model_dir(tmp_path):
    """A model directory whose decoder fuses tokens and rewrites ``^cd$`` to
    ``cX``: full-prefix decoding of ``abcd`` never matches, while a rolling
    streaming window matches on the final window ``[c, d]``."""
    model = _bpe({"a": 0, "b": 1, "c": 2, "d": 3})
    decoder = {
        "type": "Sequence",
        "decoders": [
            {"type": "Fuse"},
            {"type": "Replace", "pattern": {"Regex": "^cd$"}, "content": "cX"},
        ],
    }
    return _model_dir(tmp_path, model, None, decoder)


@pytest.fixture
def retained_prefix_replacement_model_dir(tmp_path):
    """A model directory whose decoder rewrites ``^b`` to ``\ufffdb``: full
    prefixes of ``abc`` hold no U+FFFD, while the rolled window ``[b, c]``
    decodes to ``\ufffdbc`` over retained prefix ``\ufffdb`` and still emits
    ``c``."""
    model = _bpe({"a": 0, "b": 1, "c": 2})
    decoder = {
        "type": "Sequence",
        "decoders": [
            {"type": "Fuse"},
            {"type": "Replace", "pattern": {"Regex": "^b"}, "content": "\ufffdb"},
        ],
    }
    return _model_dir(tmp_path, model, None, decoder)


@pytest.fixture
def harmony_model_dir(tmp_path):
    """A model directory whose byte-level ``tokenizer.json`` holds the Harmony
    channel markers as special added tokens."""
    vocab = {"final": 0, "The": 1, "Ġcapital": 2, ".": 3}
    added = [
        {
            "id": token_id,
            "content": marker,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for token_id, marker in [(4, "<|channel|>"), (5, "<|message|>"), (6, "<|return|>")]
    ]
    return _byte_level_bpe(tmp_path, vocab, whole_words=True, added_tokens=added)


@pytest.fixture
def word_model_dir(tmp_path):
    """A model directory whose ``tokenizer.json`` splits on whitespace and has
    no decoder: its ids decode with a space between every two tokens."""
    vocab = {"[UNK]": 0, "the": 1, "capital": 2, "of": 3, "france": 4, "is": 5, "paris": 6, ".": 7}
    return _model_dir(
        tmp_path,
        {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"},
        {"type": "Whitespace"},
    )


@pytest.fixture
def sentencepiece_model_dir(tmp_path):
    """A model directory whose ``tokenizer.json`` marks a word's leading space
    with ``▁`` (Metaspace), as Llama 2, Mistral and Gemma's do."""
    metaspace = {"replacement": "▁", "prepend_scheme": "first", "split": True}
    vocab = {"<unk>": 0, "▁the": 1, "▁capital": 2, "▁of": 3, "▁france": 4, "▁is": 5, "▁paris": 6}
    return _model_dir(
        tmp_path,
        {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
        {"type": "Metaspace", **metaspace},
        {"type": "Metaspace", **metaspace},
    )


@pytest.fixture
def wordpiece_model_dir(tmp_path):
    """A model directory whose WordPiece ``tokenizer.json`` continues a word
    with a ``##`` token, as BERT's does."""
    vocab = {"[UNK]": 0, "token": 1, "##ization": 2, "is": 3, "fun": 4}
    model = {
        "type": "WordPiece",
        "unk_token": "[UNK]",
        "continuing_subword_prefix": "##",
        "max_input_chars_per_word": 100,
        "vocab": vocab,
    }
    return _model_dir(
        tmp_path,
        model,
        {"type": "BertPreTokenizer"},
        {"type": "WordPiece", "prefix": "##", "cleanup": True},
    )


def _posted_pieces(monkeypatch, model_dir, text, worker=None):
    """The pieces and ids ``enqueue_with_logprobs`` posts for ``text`` on a
    mock worker serving ``model_dir``."""
    posted = []

    def post(url, json, timeout):
        posted.append(json)
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(answers_module, "get_model_spec", lambda model_id: {"model": model_dir})
    if worker is None:
        worker = Worker(model_id="twin", engine="mock", port=1, gpu_ids=[], admin_port=2)
    MockAnswers(workers=[worker]).enqueue_with_logprobs(text)
    (answer,) = posted
    return answer["output_text"], answer["output_ids"]


def test_an_answer_with_logprobs_states_its_pieces_and_ids_with_one_logprob_each(
    monkeypatch, model_dir
):
    posted = []

    def post(url, json, timeout):
        posted.append((url, json))
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(answers_module, "get_model_spec", lambda model_id: {"model": model_dir})
    worker = Worker(model_id="twin", engine="mock", port=1, gpu_ids=[], admin_port=2)
    answers = MockAnswers(workers=[worker])

    answers.enqueue_with_logprobs("the capital of france is paris.", logprob=-0.25, delay_ms=5)

    assert posted == [
        (
            f"{worker.admin_url}/admin/script/all",
            {
                "output_text": ["the", " capital", " of", " france", " is", " paris", "."],
                "output_ids": [1, 2, 3, 4, 5, 6, 7],
                "logprobs": [-0.25] * 7,
                "delay_ms": 5,
            },
        )
    ]
    assert answers.enqueued == 1


def test_a_space_no_token_holds_rides_on_the_token_after_it(monkeypatch, word_model_dir):
    # The decode of the ids puts the space before the next token, as an
    # engine's detokenizer emits it.
    pieces, ids = _posted_pieces(monkeypatch, word_model_dir, "the capital of france is paris")
    assert pieces == ["the", " capital", " of", " france", " is", " paris"]
    assert ids == [1, 2, 3, 4, 5, 6]
    assert "".join(pieces) == "the capital of france is paris"


def test_a_sentencepiece_tokens_leading_space_is_its_own(monkeypatch, sentencepiece_model_dir):
    pieces, ids = _posted_pieces(
        monkeypatch, sentencepiece_model_dir, "the capital of france is paris"
    )
    assert pieces == ["the", " capital", " of", " france", " is", " paris"]
    assert ids == [1, 2, 3, 4, 5, 6]
    assert "".join(pieces) == "the capital of france is paris"


def test_a_wordpiece_continuation_joins_the_word_before_it(monkeypatch, wordpiece_model_dir):
    pieces, ids = _posted_pieces(monkeypatch, wordpiece_model_dir, "tokenization is fun")
    assert pieces == ["token", "ization", " is", " fun"]
    assert ids == [1, 2, 3, 4]
    assert "".join(pieces) == "tokenization is fun"


def test_harmony_special_tokens_stay_as_their_own_pieces(monkeypatch, harmony_model_dir):
    pieces, ids = _posted_pieces(
        monkeypatch, harmony_model_dir, "The capital.", worker=_harmony_worker()
    )
    assert pieces == ["<|channel|>", "final", "<|message|>", "The", " capital", ".", "<|return|>"]
    assert ids == [4, 0, 5, 1, 2, 3, 6]
    assert "".join(pieces) == "<|channel|>final<|message|>The capital.<|return|>"


@pytest.mark.parametrize(
    ("model", "text", "split_at"),
    [
        # Byte-level, é as two ids.
        ("byte_model_dir", "caf\u00e9", "first 4 ids decode to 'caf\ufffd'"),
        # ByteFallback: the incomplete run turns the a before it to U+FFFD too.
        ("fallback_model_dir", "a\u00e9", "first 2 ids decode to '\ufffd\ufffd'"),
        # A Strip after the byte-level stage: a space and half of é in one id.
        ("stripped_byte_model_dir", " \u00e9", "first 1 ids decode to ' \ufffd'"),
    ],
)
def test_an_answer_that_splits_a_character_over_ids_is_refused(
    monkeypatch, request, model, text, split_at
):
    # What a cut inside a character shows depends on the decoder, which the
    # decode of the ids before the cut cannot tell.
    model_dir = request.getfixturevalue(model)
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: pytest.fail("nothing to post"))
    monkeypatch.setattr(answers_module, "get_model_spec", lambda model_id: {"model": model_dir})
    worker = Worker(model_id="twin", engine="mock", port=1, gpu_ids=[], admin_port=2)
    answers = MockAnswers(workers=[worker])

    with pytest.raises(
        ValueError,
        match=re.escape(f"{split_at}, a character split over several ids; state this answer"),
    ):
        answers.enqueue_with_logprobs(text)

    assert answers.enqueued == 0


@pytest.mark.parametrize("text", ["caf\u00e9\ufffd", "\ufffda"])
def test_an_answer_holding_a_replacement_character_is_refused(monkeypatch, byte_model_dir, text):
    # Its decode cannot tell a complete U+FFFD from a character not yet
    # complete, so a cut answer's text wire and token wire could differ.
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: pytest.fail("nothing to post"))
    monkeypatch.setattr(
        answers_module, "get_model_spec", lambda model_id: {"model": byte_model_dir}
    )
    worker = Worker(model_id="twin", engine="mock", port=1, gpu_ids=[], admin_port=2)
    answers = MockAnswers(workers=[worker])

    with pytest.raises(ValueError, match="it holds U\\+FFFD, .*; state this answer as pieces"):
        answers.enqueue_with_logprobs(text)

    assert answers.enqueued == 0


@pytest.mark.parametrize(
    ("text", "decodes", "expected_error"),
    [
        # A Replace over ^a$: the first id alone decodes to X, both to af.
        (
            "af",
            {(1,): "X", (1, 2): "af"},
            "decodes its first 1 ids to 'X', where the text does not begin",
        ),
        # A Replace over ^af$, as long as what it rewrites: a, then X, then afc.
        (
            "afc",
            {(1,): "a", (1, 2): "X", (1, 2, 3): "afc"},
            "decodes its first 2 ids to 'X', where the text does not begin",
        ),
        # A decoder whose second id shrinks the prefix before the third completes it.
        (
            "afc",
            {(1,): "af", (1, 2): "a", (1, 2, 3): "afc"},
            "decodes its first 2 ids to 'a', shorter than the 2 characters already decoded",
        ),
        # Every prefix decode holds, but the rolled window [2, 3] drops the X [2] decodes to.
        (
            "abc",
            {(1,): "a", (1, 2): "ab", (1, 2, 3): "abc", (2,): "X", (2, 3): "bc"},
            "streaming window decode at id 3 ('bc') diverges from prefix 'X'",
        ),
    ],
)
def test_an_answer_a_later_id_rewrites_the_decode_of_is_refused(
    monkeypatch, text, decodes, expected_error
):
    class Rewriting:
        """A tokenizer whose decoder rewrites what the first ids decode to."""

        def encode(self, text, add_special_tokens):
            return SimpleNamespace(ids=list(range(1, len(text) + 1)))

        def decode(self, ids, skip_special_tokens):
            return decodes[tuple(ids)]

    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: pytest.fail("nothing to post"))
    monkeypatch.setattr(answers_module, "get_model_spec", lambda model_id: {"model": "unused"})
    monkeypatch.setattr(answers_module, "_tokenizer", lambda model_dir: Rewriting())
    worker = Worker(model_id="twin", engine="mock", port=1, gpu_ids=[], admin_port=2)
    answers = MockAnswers(workers=[worker])

    with pytest.raises(ValueError, match=re.escape(expected_error)):
        answers.enqueue_with_logprobs(text)

    assert answers.enqueued == 0


@pytest.mark.parametrize(
    ("model", "text", "expected_error"),
    [
        # Full-prefix decodes a|b|cd as "abc" (^abcd$ -> abc); rolling window decodes b|cd as "bcd".
        (
            "anchored_replace_model_dir",
            "abcde",
            "streaming window decode at id 3 emits 'cd', not full-prefix piece 'c'",
        ),
        # Full-prefix decodes abcd as a|b|c|d; rolling window hits ^cd$ -> cX on the final id.
        (
            "anchored_tail_replace_model_dir",
            "abcd",
            "streaming window decode at id 4 emits 'X', not full-prefix piece 'd'",
        ),
        # ByteFallback with ^b -> U+FFFD: retained prefix U+FFFD can trigger tainted_run.
        (
            "tainted_fallback_model_dir",
            "abc",
            "streaming window decode at id 2 retains ByteFallback prefix '\ufffd'",
        ),
        # Mixed ByteFallback + ByteLevel chains are refused up front (finish_byte_level_chain).
        (
            "mixed_fallback_byte_level_model_dir",
            "ab",
            "its decoder mixes ByteFallback and ByteLevel",
        ),
        (
            "mixed_fallback_byte_level_rewritten_model_dir",
            "ab",
            "its decoder mixes ByteFallback and ByteLevel",
        ),
        # ByteFallback with ^b -> "" and ^c$ -> X: empty retained byte prefix can be truncated.
        (
            "empty_prefix_fallback_model_dir",
            "abc",
            "streaming window decode at id 2 retains ByteFallback prefix ''",
        ),
        # Normalized added token N -> <0x41> with Replace(<0x41> -> N) ahead of ByteFallback.
        (
            "normalized_byte_fallback_model_dir",
            "xNz",
            "streaming window decode at id 2 retains ByteFallback prefix ''",
        ),
        # ByteFallback with ^b$ -> "" and post-Fuse regexes leaving four pending byte tokens.
        (
            "lost_pending_fallback_model_dir",
            "ab\u00e9xxx",
            "streaming window decode at id 2 retains ByteFallback prefix ''",
        ),
        # Invalid pending UTF-8 bytes (A9 78 78 78) reach the four-ID lost-run guard at id 5.
        (
            "lost_pending_fallback_model_dir",
            "\u00e9xxxy",
            "streaming window decode at id 5 leaves 4 pending ids under ByteFallback",
        ),
        # ByteFallback with non-empty prefix 'a' and four consecutive empty-delta byte tokens.
        (
            "four_pending_fallback_model_dir",
            "axxxxy",
            "streaming window decode at id 5 leaves 4 pending ids under ByteFallback",
        ),
    ],
)
def test_an_answer_whose_rolling_window_decode_diverges_from_prefix_decode_is_refused(
    monkeypatch, request, model, text, expected_error
):
    model_dir = request.getfixturevalue(model)
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: pytest.fail("nothing to post"))
    monkeypatch.setattr(answers_module, "get_model_spec", lambda model_id: {"model": model_dir})
    worker = Worker(model_id="twin", engine="mock", port=1, gpu_ids=[], admin_port=2)
    answers = MockAnswers(workers=[worker])

    with pytest.raises(ValueError, match=re.escape(expected_error)):
        answers.enqueue_with_logprobs(text)

    assert answers.enqueued == 0


def test_a_replacement_character_only_in_the_retained_window_prefix_is_accepted(
    monkeypatch, retained_prefix_replacement_model_dir
):
    pieces, ids = _posted_pieces(monkeypatch, retained_prefix_replacement_model_dir, "abc")
    assert pieces == ["a", "b", "c"]
    assert ids == [0, 1, 2]


def test_a_trailing_replacement_character_in_the_final_retained_prefix_is_accepted(
    monkeypatch, tainted_fallback_model_dir
):
    # No subsequent step follows id 2, so tainted_run never triggers on "ab".
    pieces, ids = _posted_pieces(monkeypatch, tainted_fallback_model_dir, "ab")
    assert pieces == ["a", "b"]
    assert ids == [98, 99]


def test_a_non_byte_empty_prefix_under_byte_fallback_is_accepted(
    monkeypatch, sentencepiece_fallback_model_dir
):
    # A standalone ▁ token decodes to "" after Strip(" ", 1, 0), as in a double space
    # on Llama 2 / TinyLlama, without being a ByteFallback byte token.
    pieces, ids = _posted_pieces(monkeypatch, sentencepiece_fallback_model_dir, "The  capital")
    assert pieces == ["The", " ", " capital"]
    assert ids == [258, 257, 259]


@pytest.mark.parametrize(
    ("text", "decoded"),
    [
        # A normalizer that lowercases the text.
        ("Paris.", "paris."),
        # A character the vocabulary drops.
        ("Paris!", "Paris"),
    ],
)
def test_an_answer_whose_ids_do_not_decode_back_to_it_is_refused(monkeypatch, text, decoded):
    class Rewriting:
        """A tokenizer whose ids decode to ``decoded``, not to the text."""

        def encode(self, text, add_special_tokens):
            return SimpleNamespace(ids=[1])

        def decode(self, ids, skip_special_tokens):
            return decoded

    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: pytest.fail("nothing to post"))
    monkeypatch.setattr(answers_module, "get_model_spec", lambda model_id: {"model": "unused"})
    monkeypatch.setattr(answers_module, "_tokenizer", lambda model_dir: Rewriting())
    worker = Worker(model_id="twin", engine="mock", port=1, gpu_ids=[], admin_port=2)
    answers = MockAnswers(workers=[worker])

    with pytest.raises(
        ValueError,
        match=re.escape(f"decodes its ids to {decoded!r}, so the text and token wires"),
    ):
        answers.enqueue_with_logprobs(text)

    assert answers.enqueued == 0


def test_an_answer_without_tokens_is_refused(monkeypatch, model_dir):
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: pytest.fail("nothing to post"))
    monkeypatch.setattr(answers_module, "get_model_spec", lambda model_id: {"model": model_dir})
    worker = Worker(model_id="twin", engine="mock", port=1, gpu_ids=[], admin_port=2)
    answers = MockAnswers(workers=[worker])

    with pytest.raises(ValueError, match="'': no tokens to state a logprob for"):
        answers.enqueue_with_logprobs("")

    assert answers.enqueued == 0


def test_a_model_directory_without_a_tokenizer_file_is_named(monkeypatch, tmp_path):
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: pytest.fail("nothing to post"))
    monkeypatch.setattr(answers_module, "get_model_spec", lambda model_id: {"model": str(tmp_path)})
    worker = Worker(model_id="twin", engine="mock", port=1, gpu_ids=[], admin_port=2)
    answers = MockAnswers(workers=[worker])

    with pytest.raises(FileNotFoundError, match="tokenizer.json: no tokenizer file"):
        answers.enqueue_with_logprobs("Paris.")

    assert answers.enqueued == 0


def test_an_answer_with_logprobs_is_a_no_op_without_a_mock_worker(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: pytest.fail("no worker, no post"))
    answers = MockAnswers()

    answers.enqueue_with_logprobs("Paris.")

    assert answers.enqueued == 0


def test_a_scoring_answer_states_its_token_id_logprobs_on_no_tokens(monkeypatch):
    posted = []

    def post(url, json, timeout):
        posted.append(json)
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", _nothing_served)
    worker = Worker(model_id="twin", engine="mock", port=1, gpu_ids=[], admin_port=2)
    answers = MockAnswers(workers=[worker])
    answers.enqueue_scores([-0.2, -1.6])
    assert posted == [{"output_text": "", "token_id_logprobs": [-0.2, -1.6]}]
    assert answers.enqueued == 1
    # No worker, no post: a real engine scores on its own.
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: pytest.fail("no worker, no post"))
    assert MockAnswers().enqueue_scores([-0.2]) is None


def test_a_scoring_answer_on_a_harmony_model_rides_on_no_channel(monkeypatch):
    # An answer of no tokens has no channel: the posted text stays empty where
    # a text answer of this class would ride on the final channel.
    posted = []

    def post(url, json, timeout):
        posted.append(json)
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", _nothing_served)
    answers = MockAnswers(workers=[_harmony_worker()])
    assert answers.harmony
    answers.enqueue_scores([-0.2, -1.6])
    assert posted == [{"output_text": "", "token_id_logprobs": [-0.2, -1.6]}]


def _nothing_served(url, timeout):
    """A worker that served nothing yet (the reconcile before a filing reads the hits)."""
    return httpx.Response(200, json={"hits": 0}, request=httpx.Request("GET", url))


def _harmony_worker():
    return Worker(
        model_id="openai/gpt-oss-20b", engine="mock", port=100, gpu_ids=[], admin_port=200
    )


def test_a_plain_answer_rides_on_the_final_channel_of_a_harmony_model(monkeypatch):
    posted = []

    def post(url, json, timeout):
        posted.append(json)
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", _nothing_served)
    answers = MockAnswers(workers=[_harmony_worker()])
    assert answers.harmony

    answers.enqueue("Paris.")
    answers.enqueue(["Pa", "ris."])
    # An answer that states its channels is left as it is.
    answers.enqueue("<|channel|>final<|message|>Rome.<|return|>")
    # An answer cut short (a matched stop sequence, the token limit) leaves
    # the channel open, as an engine does.
    answers.enqueue("1,", finish_reason="stop", matched_stop=",")
    answers.enqueue(["1, 2,", " 3"], finish_reason="length")
    assert [a["output_text"] for a in posted] == [
        "<|channel|>final<|message|>Paris.<|return|>",
        ["<|channel|>final<|message|>", "Pa", "ris.", "<|return|>"],
        "<|channel|>final<|message|>Rome.<|return|>",
        "<|channel|>final<|message|>1,",
        ["<|channel|>final<|message|>", "1, 2,", " 3"],
    ]
    assert answers.enqueued == 5

    # A model that is not a Harmony one takes the text as stated.
    plain = MockAnswers(
        workers=[Worker(model_id="twin", engine="mock", port=101, gpu_ids=[], admin_port=201)]
    )
    assert not plain.harmony
    plain.enqueue("Paris.")
    assert posted[-1]["output_text"] == "Paris."


def test_a_logprob_answer_cut_short_leaves_the_harmony_channel_open(monkeypatch):
    posted = []

    def post(url, json, timeout):
        posted.append(json)
        return httpx.Response(200, request=httpx.Request("POST", url))

    def pieces_by_marker(model, text):
        # The channel markers as whole pieces, the text between them as one
        # piece each: the shape the model's tokenizer gives, without its files.
        pieces = [p for p in re.split(r"(<\|[a-z_]+\|>)", text) if p]
        return list(range(len(pieces))), pieces

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", _nothing_served)
    monkeypatch.setattr(answers_module, "get_model_spec", lambda model_id: {"model": "unused"})
    monkeypatch.setattr(answers_module, "_pieces", pieces_by_marker)
    answers = MockAnswers(workers=[_harmony_worker()])

    answers.enqueue_with_logprobs("1, 2, 3.")
    answers.enqueue_with_logprobs("1,", finish_reason="stop", matched_stop=",")
    answers.enqueue_with_logprobs("1, 2,", finish_reason="length")
    assert ["".join(a["output_text"]) for a in posted] == [
        "<|channel|>final<|message|>1, 2, 3.<|return|>",
        "<|channel|>final<|message|>1,",
        "<|channel|>final<|message|>1, 2,",
    ]
    assert all(len(a["logprobs"]) == len(a["output_ids"]) == len(a["output_text"]) for a in posted)
    assert answers.enqueued == 3


def test_the_harmony_channels_are_stated_as_the_model_writes_them(monkeypatch):
    posted = []

    def post(url, json, timeout):
        posted.append(json)
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", _nothing_served)
    answers = MockAnswers(workers=[_harmony_worker()])

    answers.enqueue_harmony(analysis="Think.", final="144")
    answers.enqueue_harmony(tool_call=("get_weather", {"location": "Seattle"}))
    answers.enqueue_harmony(analysis="A call.", tool_call=("calculate", '{"expression": "1+1"}'))
    assert [a["output_text"] for a in posted] == [
        "<|channel|>analysis<|message|>Think.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>144<|return|>",
        '<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"location": "Seattle"}<|call|>',
        "<|channel|>analysis<|message|>A call.<|end|>"
        "<|start|>assistant<|channel|>commentary to=functions.calculate <|constrain|>json"
        '<|message|>{"expression": "1+1"}<|call|>',
    ]
    with pytest.raises(ValueError, match="state an analysis"):
        answers.enqueue_harmony()
    with pytest.raises(ValueError, match="not both"):
        answers.enqueue_harmony(tool_call=("calculate", {}), final="4")


def _posting(monkeypatch):
    """Record every answer posted, by admin URL; answer each post with 200."""
    posted = []

    def post(url, json, timeout):
        posted.append((url, json))
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    return posted


def _decodes(count):
    return [
        Worker(
            model_id="twin",
            engine="mock",
            port=100 + i,
            gpu_ids=[],
            worker_type=WorkerType.DECODE,
            admin_port=200 + i,
        )
        for i in range(count)
    ]


def test_an_answer_for_a_prompt_is_filed_on_every_worker_of_the_class(monkeypatch):
    posted = _posting(monkeypatch)
    answers = MockAnswers(workers=_decodes(2))

    answers.enqueue("apricot", prompt_contains="apricot")

    assert [url for url, _ in posted] == [
        "http://127.0.0.1:200/admin/script/all",
        "http://127.0.0.1:201/admin/script/all",
    ]
    assert all(
        body == {"output_text": "apricot", "prompt_contains": "apricot"} for _, body in posted
    )
    assert answers.enqueued == 1, "one answer stated, wherever it is served"


def test_a_class_of_several_workers_takes_no_answer_without_its_prompt(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: pytest.fail("nothing to post"))
    answers = MockAnswers(workers=_decodes(3))

    with pytest.raises(ValueError, match="runs 3 mock workers.*prompt_contains"):
        answers.enqueue("apricot")

    assert answers.enqueued == 0


def test_the_answers_served_are_the_workers_hits_since_the_test_began(monkeypatch):
    hits = {"http://127.0.0.1:200": 4, "http://127.0.0.1:201": 1}

    def get(url, timeout):
        base = url.removesuffix("/admin/script/all")
        return httpx.Response(200, json={"hits": hits[base]}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", get)
    deleted = []
    monkeypatch.setattr(httpx, "delete", lambda url, timeout: deleted.append(url))
    answers = MockAnswers(workers=_decodes(2))
    answers.note_served()
    answers.enqueued = 2

    assert answers.served() == 0
    assert answers.leftovers() == 2, "stated, not yet served"
    hits["http://127.0.0.1:201"] += 2
    assert answers.leftovers() == 0, "served on whichever worker the gateway picked"
    hits["http://127.0.0.1:200"] += 1
    assert answers.leftovers() == -1, "more served than stated: a text matched twice"

    answers.clear()
    assert deleted == [
        "http://127.0.0.1:200/admin/script/all",
        "http://127.0.0.1:201/admin/script/all",
    ]


def test_the_copies_left_on_the_other_workers_are_dropped_once_every_stated_answer_was_served(
    monkeypatch,
):
    hits = {"http://127.0.0.1:200": 0, "http://127.0.0.1:201": 0}

    def get(url, timeout):
        base = url.removesuffix("/admin/script/all")
        return httpx.Response(200, json={"hits": hits[base]}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", get)
    posted = _posting(monkeypatch)
    deleted = []
    monkeypatch.setattr(httpx, "delete", lambda url, timeout: deleted.append(url))
    answers = MockAnswers(workers=_decodes(2))
    answers.note_served()

    # The first turn's answer, served on one worker: its copy on the other
    # would match the second turn's prompt, which carries the first turn.
    answers.enqueue("OK", prompt_contains="Reply OK.")
    assert deleted == [], "nothing stated before it: nothing to drop"
    hits["http://127.0.0.1:200"] += 1
    answers.enqueue("marigold", prompt_contains="What is the password?")
    assert deleted == [
        "http://127.0.0.1:200/admin/script/all",
        "http://127.0.0.1:201/admin/script/all",
    ], "every stated answer served: the leftover copies go before the next is filed"
    assert [body["output_text"] for _, body in posted] == ["OK", "OK", "marigold", "marigold"]

    # Stated answers still waiting are not dropped by the next filing.
    deleted.clear()
    answers.enqueue("blue", prompt_contains="colour")
    assert deleted == [], "marigold is still waiting"
    assert answers.leftovers() == 2


def test_the_class_workers_are_read_in_every_role_as_a_copy():
    encode = Worker(
        model_id="twin",
        engine="mock",
        port=300,
        gpu_ids=[],
        worker_type=WorkerType.ENCODE,
        admin_port=400,
    )
    decodes = _decodes(2)
    set_class_workers([encode, *decodes])
    try:
        workers = class_workers()
        assert workers == [encode, *decodes], "every role, in the order the backend set"
        workers.clear()
        assert len(class_workers()) == 3, "a copy: the class's list is not the caller's to change"
    finally:
        clear_class_workers()
    assert class_workers() == []
