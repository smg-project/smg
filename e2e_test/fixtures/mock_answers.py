"""The answers a test states for the mock engine before it sends a request.

Under ``E2E_RUNTIME=mock`` the workers are scripted mock workers
(``crates/mock_worker``): they answer with what was enqueued on their admin
API, in order, and fall back to a canned answer (counted as a miss) when
nothing was. A test that runs on the mock states the model's answer right
before the request, in the model's own syntax (the tool-call JSON the lane's
parser reads, a reasoning block, the text that holds the stop sequence), and
the gateway does the rest: tokenization, the wire, decoding, parsing.

On a real engine the fixture does nothing, so one test body serves both.

Each mock worker is its own process with its own queue, and a request's
worker is the gateway's choice. A class that runs one mock worker states its
answers in the order of its requests; a class that runs several (the decode
pool of a disaggregated class, where the prefill side answers the prompt's
completion alone) states each answer with the prompt it is for
(``prompt_contains``): the answer is filed on every worker and the one the
gateway picks serves it, whatever order the requests arrive in. The backend
setup registers the class's workers here (every wire, cached or not).
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, overload

import httpx
import pytest
from infra import get_runtime
from infra.constants import WorkerType
from infra.model_specs import get_model_spec
from infra.worker import Worker
from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

# The workers of the class being served, set by the backend setup fixture for
# the life of the class.
_CLASS_WORKERS: list[Worker] = []


def set_class_workers(workers: list[Worker]) -> None:
    """The backend setup names the class's workers (every wire)."""
    _CLASS_WORKERS[:] = list(workers)


def class_workers() -> list[Worker]:
    """The class's workers, every role: a test that reads one worker's own
    admin API (an encode worker's count of the completions it served, which
    the gateway does not count) finds it here."""
    return list(_CLASS_WORKERS)


def clear_class_workers() -> None:
    _CLASS_WORKERS.clear()


# The tokenizers that encoded an answer, by model directory, each ready to
# encode and decode (``_tokenizer``), and ``(raw_byte_ids, has_byte_level)``
# for directories whose decoder uses ByteFallback (``None`` otherwise).
_TOKENIZERS: dict[str, Any] = {}
_BYTE_FALLBACK: dict[str, tuple[frozenset[int], bool] | None] = {}

_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
# Mirrors LOST_RUN_BYTES in crates/tokenizer/src/huggingface.rs.
_LOST_RUN_BYTES = 4


def _decoder_has_type(decoder: Any, kind: str) -> bool:
    if not isinstance(decoder, dict):
        return False
    if decoder.get("type") == kind:
        return True
    if decoder.get("type") == "Sequence":
        return any(_decoder_has_type(child, kind) for child in decoder.get("decoders") or ())
    return False


def _is_byte_token_text(token: Any) -> bool:
    """Whether ``token`` is a ``<0xHH>`` byte spelling as ``ByteFallback`` reads it."""
    if (
        not isinstance(token, str)
        or len(token) != 6
        or not (token.startswith("<0x") and token.endswith(">"))
    ):
        return False
    high, low = token[3], token[4]
    return low in _HEX_DIGITS and (high in _HEX_DIGITS or high == "+")


def _raw_byte_token_ids(config: dict[str, Any]) -> frozenset[int]:
    """Token ids whose raw vocab/added text is a ``<0xHH>`` byte token, or
    normalized added tokens under a normalizer (whose 0.23+ decode spelling can
    normalize to ``<0xHH>`` even when 0.22's ``id_to_token`` returns raw content)."""
    ids: set[int] = set()
    vocab = (config.get("model") or {}).get("vocab")
    if isinstance(vocab, dict):
        for token, token_id in vocab.items():
            if _is_byte_token_text(token) and isinstance(token_id, int):
                ids.add(token_id)
    elif isinstance(vocab, list):
        for token_id, entry in enumerate(vocab):
            if isinstance(entry, list) and entry and _is_byte_token_text(entry[0]):
                ids.add(token_id)
    has_normalizer = config.get("normalizer") is not None
    for entry in config.get("added_tokens") or ():
        if isinstance(entry, dict) and (
            _is_byte_token_text(entry.get("content"))
            or (has_normalizer and entry.get("normalized"))
        ):
            token_id = entry.get("id")
            if isinstance(token_id, int):
                ids.add(token_id)
    return frozenset(ids)


def _is_byte_like(tokenizer: Any, token_id: int, raw_byte_ids: frozenset[int]) -> bool:
    """Superset of Rust's ``byte_fallback_values``: raw vocab/added ``<0xHH>`` or
    normalized ``id_to_token`` spelling."""
    return token_id in raw_byte_ids or _is_byte_token_text(tokenizer.id_to_token(token_id))


def _tokenizer(model_dir: str) -> Any:
    """The model's ``tokenizer.json``, loaded once per directory, ready to
    encode and decode: tokenizers 1.x does both on ``Tokenizer.compile()``,
    earlier releases on the loaded ``Tokenizer``."""
    tokenizer = _TOKENIZERS.get(model_dir)
    if tokenizer is None:
        path = os.path.join(model_dir, "tokenizer.json")
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"{path}: no tokenizer file; the mock engine's classes read the model's "
                "files from ROUTER_LOCAL_MODEL_PATH/<model id>"
            )
        tokenizer = Tokenizer.from_file(path)
        compile_tokenizer = getattr(tokenizer, "compile", None)
        if compile_tokenizer is not None:
            tokenizer = compile_tokenizer()
        with open(path, encoding="utf-8") as handle:
            config = json.load(handle)
        decoder = config.get("decoder")
        byte_fallback = (
            (_raw_byte_token_ids(config), _decoder_has_type(decoder, "ByteLevel"))
            if _decoder_has_type(decoder, "ByteFallback")
            else None
        )
        _TOKENIZERS[model_dir] = tokenizer
        _BYTE_FALLBACK[model_dir] = byte_fallback
    return tokenizer


def _validate_rolling_window(
    tokenizer: Any,
    ids: list[int],
    pieces: list[str],
    text: str,
    advice: str,
    *,
    byte_fallback: tuple[frozenset[int], bool] | None = None,
) -> None:
    """Verify each piece matches the rolling-window streaming decode delta
    (``DecodeStream`` and the gateway's ``stepped`` / ``step_decode_lenient_into``)."""
    byte_fallback_ids = byte_fallback[0] if byte_fallback is not None else None
    if byte_fallback is not None and byte_fallback[1]:
        # The gateway ends this chain's stream through finish_byte_level_chain, which
        # cuts bytes no decode here sees (a stage after ByteLevel can hide the cut).
        raise ValueError(f"{text!r}: its decoder mixes ByteFallback and ByteLevel; {advice}")
    window: list[int] = []
    prefix = ""
    prefix_index = 0
    for step, (token_id, piece) in enumerate(zip(ids, pieces), start=1):
        if not prefix and window:
            prefix = tokenizer.decode(window, skip_special_tokens=False)
            if prefix.endswith("\ufffd"):
                prefix = ""
            else:
                prefix_index = len(window)
        window.append(token_id)
        decoded: str = tokenizer.decode(window, skip_special_tokens=False)
        if decoded.endswith("\ufffd") or not decoded.startswith(prefix):
            raise ValueError(
                f"{text!r}: streaming window decode at id {step} ({decoded!r}) diverges from "
                f"prefix {prefix!r}; {advice}"
            )
        delta = decoded[len(prefix) :]
        if delta != piece:
            raise ValueError(
                f"{text!r}: streaming window decode at id {step} emits {delta!r}, not full-prefix "
                f"piece {piece!r}; {advice}"
            )
        if delta:
            if step < len(ids):
                new_prefix_index = len(window) - prefix_index
                window = window[prefix_index:]
                prefix = tokenizer.decode(window, skip_special_tokens=False)
                prefix_index = new_prefix_index
                if byte_fallback_ids is not None and (
                    prefix.endswith("\ufffd")
                    or (
                        not prefix
                        and any(_is_byte_like(tokenizer, tid, byte_fallback_ids) for tid in window)
                    )
                ):
                    raise ValueError(
                        f"{text!r}: streaming window decode at id {step} retains ByteFallback "
                        f"prefix {prefix!r}; {advice}"
                    )
        # Refused, not mirrored: _LOST_RUN_BYTES pending ids can trigger the gateway's lost byte
        # run (lost_pending_run), and its stream end cuts an unfinished held run (finish_stream).
        elif byte_fallback_ids is not None and (
            len(window) - prefix_index >= _LOST_RUN_BYTES or step == len(ids)
        ):
            raise ValueError(
                f"{text!r}: streaming window decode at id {step} leaves "
                f"{len(window) - prefix_index} pending ids under ByteFallback; {advice}"
            )


def _pieces(model_dir: str, text: str) -> tuple[list[int], list[str]]:
    """``text`` as the ids the model's ``tokenizer.json`` gives it, no special
    tokens (the encode the mock worker does for an answer stated as text), and
    one piece of the text per id, so a text wire carries one logprob per piece.

    A piece is the text an id adds to the decode of the ids before it, as a
    streaming detokenizer emits it (``DecodeStream``, and the gateway's own):
    a sentencepiece token's leading space is its own, and a WordPiece
    continuation joins the word before it. The pieces of the first ``k`` ids
    are so their decode, what the token wire shows when the answer is cut
    there.

    Refused, the text wire and the token wire answering differently, when
    the text has no tokens, when its ids do not decode back to it (a
    normalizer that rewrites it, a character the vocabulary drops), when a
    decode so far is not a monotonic prefix of the text (a decoder that
    rewrites text a later id joins), when a rolling-window streaming decode
    diverges from those pieces (a decoder sensitive to text that left the
    window, such as an anchored regex), or when a character is split over
    several ids or the text holds U+FFFD: what a cut inside a character
    shows depends on the decoder (a ByteFallback run decodes as a whole, a
    ``Strip`` after the byte-level stage sees the cut first), which the
    decode of the ids before the cut cannot tell.
    """
    tokenizer = _tokenizer(model_dir)
    ids: list[int] = tokenizer.encode(text, add_special_tokens=False).ids
    if not ids:
        raise ValueError(f"{text!r}: no tokens to state a logprob for")
    advice = "state this answer as pieces (enqueue([...], output_ids=[...], logprobs=[...]))"
    if "\ufffd" in text:
        raise ValueError(
            f"{text!r}: it holds U+FFFD, which its decode cannot tell from a character "
            f"split over several ids; {advice}"
        )
    decoded: str = tokenizer.decode(ids, skip_special_tokens=False)
    if decoded != text:
        raise ValueError(
            f"{text!r}: the model's tokenizer decodes its ids to {decoded!r}, so the text "
            f"and token wires would answer differently; {advice}"
        )
    pieces: list[str] = []
    emitted = 0
    for end in range(1, len(ids)):
        so_far: str = tokenizer.decode(ids[:end], skip_special_tokens=False)
        # The text holds no U+FFFD: one here is a character not yet complete.
        if "\ufffd" in so_far:
            raise ValueError(
                f"{text!r}: its first {end} ids decode to {so_far!r}, a character split over "
                f"several ids; {advice}"
            )
        if len(so_far) < emitted:
            raise ValueError(
                f"{text!r}: the model's tokenizer decodes its first {end} ids to {so_far!r}, "
                f"shorter than the {emitted} characters already decoded; {advice}"
            )
        if not text.startswith(so_far):
            raise ValueError(
                f"{text!r}: the model's tokenizer decodes its first {end} ids to {so_far!r}, "
                f"where the text does not begin; {advice}"
            )
        pieces.append(so_far[emitted:])
        emitted = len(so_far)
    pieces.append(decoded[emitted:])
    _validate_rolling_window(
        tokenizer,
        ids,
        pieces,
        text,
        advice,
        byte_fallback=_BYTE_FALLBACK.get(model_dir),
    )
    return ids, pieces


HARMONY_FINAL_OPEN = "<|channel|>final<|message|>"
HARMONY_RETURN = "<|return|>"


@overload
def on_final_channel(output_text: str, *, closed: bool = True) -> str: ...


@overload
def on_final_channel(output_text: list[str], *, closed: bool = True) -> list[str]: ...


def on_final_channel(output_text: str | list[str], *, closed: bool = True) -> str | list[str]:
    """A plain text on a Harmony model's final channel, as the model writes
    an answer; a text that opens with a channel marker as it is (it states its
    channels itself). The channel is closed with the model's own end unless
    the answer was cut short (``closed=False``: a matched stop sequence, the
    token limit), when an engine leaves it open. Pieces keep their shape: the
    markers are pieces of their own."""
    pieces = [output_text] if isinstance(output_text, str) else list(output_text)
    if pieces and pieces[0].startswith("<|"):
        return output_text
    wrapped = [HARMONY_FINAL_OPEN, *pieces, *([HARMONY_RETURN] if closed else [])]
    return "".join(wrapped) if isinstance(output_text, str) else wrapped


def _ends_on_its_own(answer: dict[str, Any]) -> bool:
    """Whether a stated answer ends with the model's own end: not on a matched
    stop sequence, not on the token limit."""
    return answer.get("matched_stop") is None and answer.get("finish_reason") != "length"


@dataclass
class MockAnswers:
    """Enqueue answers on the class's mock workers."""

    # The workers that take the answers: the class's one worker, or the
    # decode workers of a disaggregated class. Empty on a real engine.
    workers: list[Worker] = field(default_factory=list)
    enqueued: int = 0
    # What the workers had served when the test began (``note_served``): the
    # hits since are the test's own.
    _served_before: int = 0

    @property
    def active(self) -> bool:
        return bool(self.workers)

    @property
    def worker(self) -> Worker | None:
        """The class's mock worker (the first of several: its model, its admin API)."""
        return self.workers[0] if self.workers else None

    @property
    def harmony(self) -> bool:
        """The class's model answers on the Harmony channels (a gpt-oss model:
        the gateway reads it by the table its model card marks), so a stated text
        rides on the final channel unless the answer states its channels."""
        return self.worker is not None and "gpt-oss" in self.worker.model_id.lower()

    def enqueue(self, output_text: str | list[str] | None = None, **answer: Any) -> None:
        """State the mock worker's next answer.

        ``output_text`` is the model's output (one string, or the pieces it
        streams); the other keys are the mock's (``output_ids``,
        ``finish_reason``, ``matched_stop``, ``cached_tokens``,
        ``prompt_tokens``, ``logprobs``, ``delay_ms``, ``chunk_tokens``).
        ``prompt_contains`` files the answer for the first request whose
        prompt holds the text instead of the next request: what a test
        states when its requests run concurrently, or when the class runs
        several workers and the gateway picks one (the answer is filed on
        every worker; the one that serves it counts the hit). A class of
        several workers takes no answer without it. Once every stated answer
        has been served, the copies left on the workers that did not serve
        one are dropped before the next is filed, so a later prompt that
        carries an earlier one's text (a conversation's second turn) meets no
        sibling's leftover. On a Harmony model the text rides on the final
        channel (the mock's tokenizer turns the channel markers into the
        special tokens the model's table reads), closed with the
        model's own end unless the answer ends on a ``matched_stop`` or on
        ``length``, when the channel stays open as an engine leaves it; a text
        that opens with a channel marker states its channels itself
        (``enqueue_harmony``). No-op on a real engine.
        """
        if not self.workers:
            return
        if output_text is not None:
            answer["output_text"] = (
                on_final_channel(output_text, closed=_ends_on_its_own(answer))
                if self.harmony
                else output_text
            )
        self._file(answer)

    def _file(self, answer: dict[str, Any]) -> None:
        """File a built answer on the class's workers (the checks and the count
        ``enqueue`` documents)."""
        if len(self.workers) > 1 and "prompt_contains" not in answer:
            raise ValueError(
                f"this class runs {len(self.workers)} mock workers and the gateway picks one: "
                "state the prompt the answer is for (enqueue(..., prompt_contains=...))"
            )
        if self.enqueued and self.served() == self.enqueued:
            self.clear()
        for worker in self.workers:
            response = httpx.post(f"{worker.admin_url}/admin/script/all", json=answer, timeout=10.0)
            response.raise_for_status()
        self.enqueued += 1

    def enqueue_harmony(
        self,
        *,
        final: str | None = None,
        analysis: str | None = None,
        tool_call: tuple[str, dict[str, Any] | str] | None = None,
        **answer: Any,
    ) -> None:
        """State the mock worker's next answer on the Harmony channels.

        ``analysis`` is the reasoning (the analysis channel), then either
        ``tool_call`` (a function's name and its JSON arguments on the
        commentary channel; the answer ends with the call) or ``final`` (the
        final channel). Each channel after the first opens a new assistant
        message, as the model writes them. No-op on a real engine.
        """
        if not self.workers:
            return
        if tool_call is not None and final is not None:
            raise ValueError(
                "state a tool call or a final text, not both (the answer ends with the call)"
            )
        segments: list[str] = []
        if analysis is not None:
            segments.append(f"<|channel|>analysis<|message|>{analysis}<|end|>")
        if tool_call is not None:
            name, arguments = tool_call
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments)
            segments.append(
                f"<|channel|>commentary to=functions.{name} <|constrain|>json"
                f"<|message|>{arguments}<|call|>"
            )
        elif final is not None:
            segments.append(f"{HARMONY_FINAL_OPEN}{final}{HARMONY_RETURN}")
        if not segments:
            raise ValueError("state an analysis, a final text or a tool call")
        self.enqueue("<|start|>assistant".join(segments), **answer)

    def enqueue_scores(self, logprobs: list[float]) -> None:
        """State the mock worker's next scoring answer: the logprob of each token
        id the request asks a score for, in the request's order, on a completion
        of no output tokens (what a prefill-only scoring request reads: the
        gateway's Decisions stage sends one per question on the SGLang wire, its
        candidate labels' ids in the question's order). An answer of no tokens
        has no channel, so a Harmony model's scoring answer is filed as it is,
        with an empty ``output_text``. No-op on a real engine.
        """
        if not self.workers:
            return
        self._file({"output_text": "", "token_id_logprobs": list(logprobs)})

    def enqueue_with_logprobs(self, output_text: str, logprob: float = -0.1, **answer: Any) -> None:
        """State the mock worker's next answer with a logprob per token.

        The text is stated as the ids the model's ``tokenizer.json`` gives it
        (the files the worker serves, the encode the mock does itself for a
        text answer), the piece of the text each id covers, and ``logprob`` on
        each: a token wire carries the ids, a text wire the pieces, one logprob
        per unit on either. A request that asks for logprobs then reads one per
        token; for ``top_logprobs`` the mock lists the answer's own distinct
        tokens as the alternatives, so an answer states at least as many as
        the request asks for. No-op on a real engine.
        """
        if self.worker is None:
            return
        if self.harmony:
            output_text = on_final_channel(output_text, closed=_ends_on_its_own(answer))
        ids, pieces = _pieces(get_model_spec(self.worker.model_id)["model"], output_text)
        self.enqueue(pieces, output_ids=ids, logprobs=[logprob] * len(ids), **answer)

    def served(self) -> int:
        """The answers the workers served since ``note_served``: one hit per
        choice a request took (``n`` for an ``n>1`` request), on whichever
        worker served it."""
        return self._hits() - self._served_before

    def note_served(self) -> None:
        """Count the answers served from here on (the test's own)."""
        self._served_before = self._hits()

    def _hits(self) -> int:
        return sum(
            int(httpx.get(f"{w.admin_url}/admin/script/all", timeout=10.0).json().get("hits") or 0)
            for w in self.workers
        )

    def leftovers(self) -> int:
        """Stated answers no request took (negative: more served than stated,
        a prompt text that matched more than one request or a request that
        asked for several choices)."""
        if not self.workers:
            return 0
        return self.enqueued - self.served()

    def clear(self) -> None:
        """Drop what is still queued or filed on every worker (the hit counts stay)."""
        for worker in self.workers:
            httpx.delete(f"{worker.admin_url}/admin/script/all", timeout=10.0)


@pytest.fixture
def mock_answers(setup_backend):
    """The class's mock workers' answer queues, or an inactive no-op elsewhere.

    After the test, an answer the test enqueued and never consumed fails it,
    as does an answer served more often than it was stated: the script and
    the requests no longer match.
    """
    if get_runtime() != "mock":
        yield MockAnswers()
        return
    workers = [w for w in _CLASS_WORKERS if w.admin_url is not None]
    # A disaggregated class: the answers are the decode side's; its prefill
    # side answers the prompt's completion alone.
    decodes = [w for w in workers if w.worker_type == WorkerType.DECODE]
    if decodes:
        workers = decodes
    if not workers:
        pytest.fail(
            "mock engine: this backend has no mock worker with an admin API "
            "(see the module doc of fixtures/mock_answers.py)"
        )
    answers = MockAnswers(workers=workers)
    answers.note_served()
    try:
        yield answers
    finally:
        leftovers = answers.leftovers()
        answers.clear()
        if leftovers > 0:
            pytest.fail(f"mock engine: {leftovers} scripted answer(s) no request took")
        if leftovers < 0:
            pytest.fail(
                f"mock engine: {-leftovers} more answer(s) served than stated: a prompt text "
                "matched more than one request, or a request asked for several choices"
            )
