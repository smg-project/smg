"""The SGLang scheduler behind SMG over ZMQ, speaking msgpack.

SGLang's scheduler only ever talks to a Python tokenizer manager that binds
its sockets, picks their addresses, and decodes Python-only payload
extensions. A frontend in another process cannot join that layout, so this
module adds the one thing it lacks, discovery, and keeps everything else:

* SMG BINDS a handshake socket (ROUTER), an input socket (ROUTER) and an
  output socket (PULL); the scheduler rank that owns request I/O DIALS the
  handshake with a two-byte engine identity, learns the data-plane addresses
  from INIT, registers with its ready response (its geometry, and the field
  order of the positional structs it decodes, which SMG checks the prefixes
  it encodes against once, there, rather than failing request by request)
  and connects in;
* requests arrive as ``[type_byte, payload, *aux]`` frames whose payload is
  the scheduler's own positional ``TokenizedGenerateReqInput`` or
  ``TokenizedEmbeddingReqInput`` (``ADD``, told apart by the tag; the same
  frame carries the scheduler's own ``EncoderDispatchErrorReq`` when a
  language-only worker's encode dispatch failed after its request went out),
  a plain list of request ids (``ABORT``), or a control call ``[call_id,
  method, args]`` (``CONTROL``) that becomes the scheduler's own control
  request (``FlushCacheReqInput``, ``ProfileReq``); an ``ADD``'s large
  tensors ride as frames behind the payload (their slots carry
  :data:`EXT_TENSOR_FRAME`), resolved here into tensors over the frames
  themselves (:class:`_RequestDecoder`), and its metadata map, when it has
  one, is the last frame;
* outputs leave as positional tagged structs: :class:`BatchTokenIDSlimOutput`
  (the token columns a frontend that detokenizes itself needs, plus a
  scheduler-load tail, so the output batch is the one in-band load channel),
  :class:`BatchEmbeddingSlimOutput` and :class:`ControlReplySlim` (the
  scheduler's answer to a control call, under its call id); the scheduler's
  bare health signal rides as an empty token batch without a load tail.

The handshake structs are msgpack maps with named keys; the data-plane
structs are positional arrays. SMG's codec relies on exactly that split. The
adapters here are installed into a running scheduler by
:mod:`smg_grpc_servicer.sglang.zmq_plugin` (an SGLang plugin), and the
scheduler ranks are started by :mod:`smg_grpc_servicer.sglang.headless`.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import operator
import os
import socket
import struct
import time
from array import array
from collections import deque
from collections.abc import Callable, Mapping
from functools import reduce
from typing import TYPE_CHECKING, Any

import msgspec
import zmq

from smg_grpc_servicer.failure_log import log_failure
from smg_grpc_servicer.hostport import host_flags, host_port, parse_tcp_port, split_tcp_host_port
from smg_grpc_servicer.sglang.compat import (
    SchedulerOutputAdapter,
    kv_events_supports_bind,
    parse_kv_bind,
    resolved_server_args,
)
from smg_grpc_servicer.sglang.config_view import EngineConfigView, v41_vision
from smg_grpc_servicer.sglang.hidden_states import new_hidden_rows
from smg_grpc_servicer.sglang.mm_defaults import encoder_dtype
from smg_grpc_servicer.sglang.request_traces import TRACE_HEADERS_KEY, RequestTraces

if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import (
        BatchEmbeddingOutput,
        BatchTokenIDOutput,
        TokenizedEmbeddingReqInput,
        TokenizedGenerateReqInput,
    )
    from sglang.srt.managers.load_snapshot import LoadSnapshot
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)

# Single-byte request-type frame ahead of the payload: the receiver dispatches
# without decoding first.
REQ_TYPE_ADD = b"\x00"
REQ_TYPE_ABORT = b"\x01"
REQ_TYPE_CONTROL = b"\x02"
# The rid a control request carries through the scheduler, so its reply
# (handed back with the request) maps to the call id SMG issued.
CONTROL_RID_PREFIX = "smg-control-"

# Raw single-frame sentinel SMG's output loop treats as terminal, so a
# scheduler that exits marks its worker dead instead of healthy-idle.
ENGINE_CORE_DEAD = b"ENGINE_CORE_DEAD"

# SMG allows a registering worker a long connect window, so it may start the
# handshake well after this scheduler finished loading: wait for INIT in
# slices and log progress rather than giving up early.
INIT_TIMEOUT_MS = 600_000
# How stale the piggybacked scheduler load may be (seconds).
LOAD_TAIL_REFRESH_S = 0.05
INIT_POLL_SLICE_MS = 30_000

# The engine identity is a little-endian u16.
MAX_ENGINE_INDEX = 0xFFFF


# ----------------------------------------------------------------------------
# Startup handshake: msgpack maps with named keys. Not array_like.
# ----------------------------------------------------------------------------


class WireReadyMessage(msgspec.Struct):
    """Scheduler -> SMG handshake status (``status`` = HELLO | READY)."""

    status: str | None = None
    local: bool | None = None
    headless: bool | None = None
    parallel_config_hash: str | None = None
    engine_count: int | None = None


class WireHandshakeAddresses(msgspec.Struct):
    """SMG-owned data-plane addresses delivered in INIT."""

    inputs: list[str] = []
    outputs: list[str] = []
    coordinator_input: str | None = None
    coordinator_output: str | None = None
    frontend_stats_publish_address: str | None = None


class WireHandshakeInitMessage(msgspec.Struct):
    """SMG -> scheduler INIT payload (the reply to HELLO)."""

    addresses: WireHandshakeAddresses
    # Opaque to the scheduler; decoded loosely so unknown keys are ignored.
    parallel_config: dict = {}


class WireEngineCoreReadyResponse(msgspec.Struct):
    """Scheduler -> SMG post-init facts, sent as the registration message on
    the input socket once HELLO/INIT/READY completes. Field names, not order,
    are the contract."""

    max_model_len: int = 0
    num_gpu_blocks: int = 0
    block_size: int = 0
    dp_stats_address: str | None = None
    dtype: str = "bfloat16"
    multimodal_encoder_dtype: str | None = None
    vllm_version: str = ""
    world_size: int = 1
    data_parallel_size: int = 1
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    decode_context_parallel_size: int = 1
    data_parallel_rank: int = 0
    max_num_seqs: int = 0
    max_num_batched_tokens: int = 0
    instance_id: str = ""
    kv_cache_size_tokens: int | None = None
    kv_cache_max_concurrency: float | None = None
    kv_events_config: dict | None = None
    # The field order of each positional struct this side decodes, by class
    # name (the tag of a tagged struct not counted): SMG compares the prefixes
    # it encodes with it once, at the handshake, so a release that moved a
    # field is named there instead of refusing every request. Empty, never
    # None: the key goes out on every response (nothing is omitted here), and
    # an empty map is what SMG reads as "nothing declared".
    positional_layouts: dict[str, list[str]] = {}
    # This side's request decoder resolves a tensor sent as an auxiliary
    # frame of the request's message (:class:`_RequestDecoder`): SMG sends a
    # tensor of 32 KiB or more that way to a scheduler that declares it, and
    # inline to one that does not (an older plugin, which reads no such key).
    tensor_aux_frames: bool = True
    # A served DeepSeek-V4.1 model's patch size and downsample ratio, off the
    # model config this scheduler loads from its server arguments, as its
    # model's is loaded (model overrides applied): SMG checks a V4.1 image
    # batch's patch rows and spans against them. None for another model, or a
    # config without both.
    vision_patch_size: int | None = None
    vision_downsample_ratio: int | None = None
    # Role and layout advertised by the opt-in managed EPD scheduler plugin;
    # None when managed EPD is disabled.
    sglang_managed: dict[str, Any] | None = None


# ----------------------------------------------------------------------------
# Data plane: the slim output (positional, tag = class name at element 0).
# ----------------------------------------------------------------------------


class BatchTokenIDSlimOutput(msgspec.Struct, tag=True, array_like=True):
    """Per-step token output for SMG: the token columns of the scheduler's
    ``BatchTokenIDOutput``, each finish reason reduced to its type, message
    and matched stop, and a scheduler-load tail. SMG decodes a positional
    prefix: append new fields at the end only."""

    rids: list[str]
    output_ids: list[list[int]]
    # "" while generating, else "stop" | "length" | "abort".
    finished_reasons: list[str]
    finished_messages: list[str | None]
    # The matched stop token id or stop string when the finish was a stop.
    finished_matched: list[int | str | None]
    prompt_tokens: list[int]
    completion_tokens: list[int]
    cached_tokens: list[int]
    output_token_logprobs_val: list[list[float]]
    output_token_logprobs_idx: list[list[int]]
    # Producing rank, so SMG attributes outputs and load under DP.
    engine_index: int = 0
    num_running: int = 0
    num_waiting: int = 0
    kv_used_tokens: int = 0
    kv_total_tokens: int = 0
    # HTTP status an abort carries (SGLang stamps 400 on requests it refuses;
    # this wire's own rejections do too); None for other finishes.
    finished_status: list[int | None] | None = None
    # Ranked candidates per newly decoded token (`top_logprobs_num` of them),
    # parallel to the sampled-token logprob columns; empty when not requested.
    output_top_logprobs_val: list[list[list[float]]] | None = None
    output_top_logprobs_idx: list[list[list[int]]] | None = None
    # Reasoning tokens counted so far (hybrid-reasoning models; 0 otherwise).
    reasoning_tokens: list[int] | None = None
    # Prompt logprobs when `logprob_start_len >= 0`, with the prefill tick:
    # the prompt token's logprob per position (None for the first), its id,
    # and the ranked candidates per position when asked; empty otherwise.
    input_token_logprobs_val: list[list[float | None]] | None = None
    input_token_logprobs_idx: list[list[int]] | None = None
    input_top_logprobs_val: list[list[list[float]]] | None = None
    input_top_logprobs_idx: list[list[list[int]]] | None = None
    # Requested candidate scores, independently of sampled tokens and top-k.
    # A prefill-only score has one row even though output_ids is empty.
    output_token_ids_logprobs_val: list[list[list[float]]] | None = None
    output_token_ids_logprobs_idx: list[list[list[int]]] | None = None
    # The scheduler's `err_type` of an abort (the name it gives the failure
    # next to the message and the status; this package's plugin stamps the
    # grammar's rejection of a sampled token with `GRAMMAR_REJECTED_ERR_TYPE`,
    # see `zmq_plugin`); None for other finishes.
    finished_err_types: list[str | None] | None = None
    # Hidden states when the request asked for them (`return_hidden_states`):
    # per request, the final-layer rows this output ADDED (the prefill block
    # once, flattened from the engine's element, then a decode step's rows; the
    # engine keeps the list cumulative, `HiddenStateRows` sends what is new);
    # the frontends accumulate. None for a request that did not ask, or a
    # scheduler that captured none.
    output_hidden_states: list[list[list[float]] | None] | None = None

    @classmethod
    def from_full(
        cls,
        out: BatchTokenIDOutput,
        *,
        engine_index: int = 0,
        num_running: int = 0,
        num_waiting: int = 0,
        kv_used_tokens: int = 0,
        kv_total_tokens: int = 0,
        hidden_rows: list[list[list[float]] | None] | None = None,
        output_adapter: SchedulerOutputAdapter | None = None,
    ) -> BatchTokenIDSlimOutput:
        """Normalize engine rows onto the unchanged wire. Streaming callers must
        reuse their socket adapter so sparse counts survive between batches."""
        adapter = output_adapter if output_adapter is not None else SchedulerOutputAdapter()
        rows, prompt_tokens, cached_tokens = adapter.read(out)
        count = len(out.rids or [])

        def column(values, default):
            values = list(values or [])
            values.extend(default for _ in range(count - len(values)))
            return values

        reasons = column(out.finished_reasons, None)

        def matched(reason):
            # A multi-token stop arrives as a list; SMG only names single stops.
            value = reason.get("matched") if reason else None
            return value if isinstance(value, (int, str)) else None

        def status(reason):
            value = reason.get("status_code") if reason else None
            return int(value) if isinstance(value, int) else None

        def err_type(reason):
            value = reason.get("err_type") if reason else None
            return str(value) if value is not None else None

        return cls(
            rids=list(out.rids or []),
            output_ids=rows,
            finished_reasons=[str((r or {}).get("type") or "") for r in reasons],
            finished_messages=[(r or {}).get("message") for r in reasons],
            finished_matched=[matched(r) for r in reasons],
            prompt_tokens=prompt_tokens,
            completion_tokens=column(out.completion_tokens, 0),
            cached_tokens=cached_tokens,
            output_token_logprobs_val=[
                list(v or []) for v in column(out.output_token_logprobs_val, None)
            ],
            output_token_logprobs_idx=[
                list(v or []) for v in column(out.output_token_logprobs_idx, None)
            ],
            engine_index=engine_index,
            num_running=num_running,
            num_waiting=num_waiting,
            kv_used_tokens=kv_used_tokens,
            kv_total_tokens=kv_total_tokens,
            finished_status=[status(r) for r in reasons],
            output_top_logprobs_val=[
                [list(step) for step in (v or [])]
                for v in column(out.output_top_logprobs_val, None)
            ],
            output_top_logprobs_idx=[
                [list(step) for step in (v or [])]
                for v in column(out.output_top_logprobs_idx, None)
            ],
            reasoning_tokens=[
                int(v or 0) for v in column(getattr(out, "reasoning_tokens", None), 0)
            ],
            input_token_logprobs_val=[
                list(v or []) for v in column(getattr(out, "input_token_logprobs_val", None), None)
            ],
            input_token_logprobs_idx=[
                list(v or []) for v in column(getattr(out, "input_token_logprobs_idx", None), None)
            ],
            input_top_logprobs_val=[
                [list(step or []) for step in (v or [])]
                for v in column(getattr(out, "input_top_logprobs_val", None), None)
            ],
            input_top_logprobs_idx=[
                [list(step or []) for step in (v or [])]
                for v in column(getattr(out, "input_top_logprobs_idx", None), None)
            ],
            output_token_ids_logprobs_val=[
                [list(step or []) for step in (v or [])]
                for v in column(getattr(out, "output_token_ids_logprobs_val", None), None)
            ],
            output_token_ids_logprobs_idx=[
                [list(step or []) for step in (v or [])]
                for v in column(getattr(out, "output_token_ids_logprobs_idx", None), None)
            ],
            finished_err_types=[err_type(r) for r in reasons],
            # The rows each request's hidden states ADD with this output
            # (`HiddenStateRows.column`): the engine keeps them cumulative, the
            # wire carries what is new. None per request without rows.
            output_hidden_states=column(hidden_rows, None),
        )


class HiddenStateRows:
    """The hidden-state rows each output adds per request, for the wire.

    The engine keeps a request's rows cumulative (``req.hidden_states``: the
    prefill's block, then a decode step's rows), so relaying the list as
    it stands would re-encode and re-send the prompt's block on every decode
    step. This side remembers how many of the list's elements it consumed per
    rid (the prefill block is one element, a decode step adds one or more:
    several under speculative decoding) and reshapes
    only the rest, O(new rows) per step; a finished or aborted request is
    forgotten.
    """

    def __init__(self) -> None:
        self._consumed: dict[str, int] = {}

    def column(self, out: Any) -> list[list[list[float]] | None] | None:
        """The slim column for ``out``: per request the rows new since the
        last output (``None`` for a request without hidden states), or None
        when no request of the batch carries any."""
        values = getattr(out, "output_hidden_states", None)
        rids = list(getattr(out, "rids", None) or [])
        finished = list(getattr(out, "finished_reasons", None) or [])
        column: list[list[list[float]] | None] | None = None
        if values:
            column = []
            for i, rid in enumerate(rids):
                value = values[i] if i < len(values) else None
                if value is None:
                    column.append(None)
                    continue
                fresh, self._consumed[rid] = new_hidden_rows(value, self._consumed.get(rid, 0))
                column.append(fresh)
        for i, rid in enumerate(rids):
            if i < len(finished) and finished[i]:
                self._consumed.pop(rid, None)
        return column

    def forget(self, rid: str) -> None:
        self._consumed.pop(rid, None)


def _finish_columns(reasons: list) -> tuple[list[str], list[str | None], list[int | None]]:
    """A scheduler finish per request reduced to its type, message and status."""

    def status(reason):
        value = reason.get("status_code") if reason else None
        return int(value) if isinstance(value, int) else None

    return (
        [str((r or {}).get("type") or "") for r in reasons],
        [(r or {}).get("message") for r in reasons],
        [status(r) for r in reasons],
    )


class BatchEmbeddingSlimOutput(msgspec.Struct, tag=True, array_like=True):
    """The scheduler's ``BatchEmbeddingOutput`` for SMG: each request's pooled
    vector with its counts and finish (``stop``, or ``abort`` with the message
    and status when it could not be served), plus the load tail."""

    rids: list[str]
    embeddings: list[list[float]]
    prompt_tokens: list[int]
    cached_tokens: list[int]
    finished_reasons: list[str]
    finished_messages: list[str | None]
    finished_status: list[int | None]
    engine_index: int = 0
    num_running: int = 0
    num_waiting: int = 0
    kv_used_tokens: int = 0
    kv_total_tokens: int = 0

    @classmethod
    def from_full(
        cls, out: BatchEmbeddingOutput, *, engine_index: int = 0, **load
    ) -> BatchEmbeddingSlimOutput:
        """Encode terminal embeddings with dense or sparse engine counts."""
        prompt_tokens, cached_tokens = SchedulerOutputAdapter().read_usage(out)
        count = len(out.rids or [])

        def column(values, default):
            values = list(values or [])
            values.extend(default for _ in range(count - len(values)))
            return values

        def vector(value) -> list[float] | None:
            # SGLang types an embedding as a list, a bare float (a cross-encoder
            # or single-label classifier) or a sparse dict (token id -> weight,
            # `SGLANG_EMBEDDINGS_SPARSE_HEAD`); the wire carries a vector.
            if value is None:
                return []
            if hasattr(value, "tolist"):
                value = value.tolist()
            if isinstance(value, (int, float)):
                return [float(value)]
            if isinstance(value, dict):
                return None
            return [float(x) for x in value]

        reasons, messages, statuses = _finish_columns(column(out.finished_reasons, None))
        embeddings = []
        for i, value in enumerate(column(out.embeddings, None)):
            vec = vector(value)
            if vec is None:
                vec = []
                reasons[i], statuses[i] = "abort", None
                messages[i] = "sparse embeddings are not carried on this wire"
            embeddings.append(vec)
        return cls(
            rids=list(out.rids or []),
            embeddings=embeddings,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            finished_reasons=reasons,
            finished_messages=messages,
            finished_status=statuses,
            engine_index=engine_index,
            **load,
        )


class ControlReplySlim(msgspec.Struct, tag=True, array_like=True):
    """The scheduler's answer to a control call, under the call id SMG issued."""

    call_id: int
    success: bool
    message: str | None = None
    engine_index: int = 0


class ControlError(ValueError):
    """A control call this side cannot turn into a scheduler request; answered
    under its call id so SMG's caller does not wait out its timeout."""

    def __init__(self, call_id: int, message: str) -> None:
        super().__init__(message)
        self.call_id = call_id


def control_call_id(rid: object) -> int | None:
    """The call id a control request's rid carries, or None for any other rid."""
    if isinstance(rid, str) and rid.startswith(CONTROL_RID_PREFIX):
        try:
            return int(rid[len(CONTROL_RID_PREFIX) :])
        except ValueError:
            return None
    return None


_WIRE_DTYPE_MAP = {
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float16": "float16",
    "half": "float16",
    "fp16": "float16",
    "float32": "float32",
    "float": "float32",
    "fp32": "float32",
}


def wire_dtype(dtype: Any) -> str:
    """Map a torch dtype (or its string form) onto SMG's dtype enum. Raises
    for anything unmapped: misreporting the dtype is worse than not starting."""
    key = str(dtype).lower().replace("torch.", "")
    mapped = _WIRE_DTYPE_MAP.get(key)
    if mapped is None:
        raise ValueError(f"dtype {dtype!r} has no wire mapping; extend _WIRE_DTYPE_MAP")
    return mapped


_ENC = msgspec.msgpack.Encoder()
_DEC_ABORT = msgspec.msgpack.Decoder(list[str])
_DEC_CONTROL = msgspec.msgpack.Decoder(tuple[int, str, list])
_DEC_INIT = msgspec.msgpack.Decoder(WireHandshakeInitMessage)
_DEC_META = msgspec.msgpack.Decoder(dict)
_DEC_ADD: _RequestDecoder | None = None
# SMG's msgpack extension type of a tensor whose bytes ride as an auxiliary
# frame of the request's message (the Rust wire's `EXT_TENSOR_FRAME`): its
# payload is `[shape, dtype, index]`. Well above the engine's own series.
EXT_TENSOR_FRAME = 100
_DEC_FRAME_REFERENCE = msgspec.msgpack.Decoder(list)


class _RequestDecoder:
    """The decoder of an ``ADD``'s payload: the scheduler's request structs
    (generation or embedding, told apart by the tag) and its encode-dispatch
    failure notice (``EncoderDispatchErrorReq``, which a language-only
    worker's frontend sends after the request it names, for the scheduler's
    own receiver), decoded with the engine's own hooks plus one widening of
    each: SMG sends token ids as a plain integer array where the tokenizer
    manager would send an ``array('q')`` extension (the decode hook), and a
    tensor of 32 KiB or more as an auxiliary frame of the message, its slot
    carrying SMG's own extension :data:`EXT_TENSOR_FRAME` whose payload is
    ``[shape, dtype, index]``, the frame's index one-based behind the payload
    (the extension hook; an extension because the decoder calls that hook
    for every extension whatever the slot's declared type, while a plain
    value in the untyped feature slot would reach no hook). The message's
    last frame is the metadata map. Such a tensor is built over the frame
    itself, without a copy (the frame is a writable buffer the tensor keeps
    alive); an index outside the message or a frame of the wrong length is
    refused by name, never read as a plausible tensor of wrong numbers. One
    ``ADD`` is decoded at a time (the scheduler's event loop drains its
    socket), so the frames of the one being decoded are held here for the
    hook."""

    def __init__(self) -> None:
        import torch
        from sglang.srt.utils.msgpack_utils import dec_hook, ext_hook

        self._torch = torch
        self._engine_dec_hook = dec_hook
        self._engine_ext_hook = ext_hook
        self._frames: list = []
        self._decoder = msgspec.msgpack.Decoder(
            reduce(operator.or_, _add_structs()),
            dec_hook=self._dec_hook,
            ext_hook=self._ext_hook,
        )

    def decode(self, frames: list) -> object:
        """The request in ``frames`` (``[type_byte, payload, *aux]``)."""
        self._frames = frames
        try:
            return self._decoder.decode(frames[1])
        finally:
            self._frames = []

    def _dec_hook(self, tp: type, obj: object) -> object:
        if tp is array and isinstance(obj, list):
            return array("q", obj)
        return self._engine_dec_hook(tp, obj)

    def _ext_hook(self, code: int, data: memoryview) -> object:
        if code != EXT_TENSOR_FRAME:
            return self._engine_ext_hook(code, data)
        reference = _DEC_FRAME_REFERENCE.decode(data)
        if not (len(reference) == 3 and isinstance(reference[2], int)):
            raise ValueError(
                f"a tensor frame reference is [shape, dtype, index], got {reference!r}"
            )
        return self._tensor_over_frame(*reference)

    def _tensor_over_frame(self, shape: list, dtype: str, index: int):
        torch = self._torch
        # The tensor frames sit between the payload and the metadata map.
        tensor_frames = len(self._frames) - 3
        if not 1 <= index <= tensor_frames:
            raise ValueError(
                f"tensor frame index {index} is outside the {max(tensor_frames, 0)} tensor "
                f"frame(s) of this message"
            )
        frame = self._frames[1 + index]
        torch_dtype = getattr(torch, dtype)
        count = math.prod(shape)
        expected = count * torch_dtype.itemsize
        if len(frame) != expected:
            raise ValueError(
                f"tensor frame {index} holds {len(frame)} bytes, {dtype} {list(shape)} "
                f"needs {expected}"
            )
        if count == 0:
            return torch.empty(shape, dtype=torch_dtype)
        return torch.frombuffer(frame, dtype=torch_dtype).reshape(shape)


def _request_decoder() -> _RequestDecoder:
    """The one request decoder of this process (see :class:`_RequestDecoder`)."""
    global _DEC_ADD
    if _DEC_ADD is None:
        _DEC_ADD = _RequestDecoder()
    return _DEC_ADD


def control_request(payload: bytes):
    """The scheduler's own control request for SMG's ``[call_id, method,
    args]``: ``flush_cache(timeout_s)``, ``start_profile(options)`` or
    ``stop_profile()``. Unset profiler options take the same environment
    defaults the Python servicer applies."""
    call_id, method, args = _DEC_CONTROL.decode(payload)
    rid = f"{CONTROL_RID_PREFIX}{int(call_id)}"
    try:
        if method == "flush_cache":
            from sglang.srt.managers.io_struct import FlushCacheReqInput

            timeout_s = float(args[0]) if args else 0.0
            return FlushCacheReqInput(rid=rid, timeout_s=timeout_s)
        if method in ("start_profile", "stop_profile"):
            from sglang.srt.managers.io_struct import ProfileReq, ProfileReqType

            if method == "stop_profile":
                return ProfileReq(rid=rid, req_type=ProfileReqType.STOP_PROFILE)
            from sglang.srt.utils import get_bool_env_var

            options = dict(args[0]) if args else {}
            with_stack = options.get("with_stack")
            record_shapes = options.get("record_shapes")
            activities = options.get("activities")
            return ProfileReq(
                rid=rid,
                req_type=ProfileReqType.START_PROFILE,
                output_dir=options.get("output_dir"),
                start_step=options.get("start_step"),
                num_steps=options.get("num_steps"),
                activities=list(activities) if activities else None,
                with_stack=(with_stack is not False)
                and get_bool_env_var("SGLANG_PROFILE_WITH_STACK", "true"),
                record_shapes=(record_shapes is not False)
                and get_bool_env_var("SGLANG_PROFILE_RECORD_SHAPES", "true"),
                profile_by_stage=bool(options.get("profile_by_stage", False)),
                profile_id=str(options.get("profile_id") or time.time()),
            )
    except ControlError:
        raise
    except Exception as exc:
        raise ControlError(int(call_id), f"{method}: {exc}") from exc
    raise ControlError(int(call_id), f"unknown control method {method!r}")


def encode(obj: msgspec.Struct) -> bytes:
    return _ENC.encode(obj)


def decode_init(payload: bytes) -> WireHandshakeInitMessage:
    return _DEC_INIT.decode(payload)


def request_meta(frame: bytes) -> dict:
    """An ADD's metadata frame: what the scheduler's own struct has no slot
    for (the caller's W3C trace context under ``trace_headers``), a msgpack
    map with every key optional. A frame this side cannot read counts as
    empty: the request itself is intact."""
    try:
        meta = _DEC_META.decode(frame)
    except Exception as exc:
        logger.warning("zmq msgpack: ignoring an unreadable request metadata frame: %s", exc)
        return {}
    return meta if isinstance(meta, dict) else {}


def decode_request_frames(frames: list[bytes], traces: RequestTraces | None = None) -> list:
    """Decode one ``[type_byte, payload, *aux]`` message into io_structs. An
    ADD yields exactly one request (generation or embedding) and starts its
    trace in ``traces`` when its metadata frame, the message's last frame
    whenever any follows the payload (the request's large tensors ride as
    the frames between), carries the caller's context, or one
    ``EncoderDispatchErrorReq`` (a language-only worker's encode dispatch
    failed after the request it names went out: the scheduler's own receiver
    consumes it and aborts that request); an ABORT may carry several request
    ids and yields one ``AbortReq`` each; a CONTROL yields the scheduler's
    control request for the call."""
    from sglang.srt.managers.io_struct import AbortReq

    if len(frames) < 2:
        raise ValueError(f"request needs >= 2 frames (type, payload), got {len(frames)}")
    type_byte = bytes(frames[0])
    if type_byte == REQ_TYPE_ADD:
        request = _request_decoder().decode(frames)
        if traces is not None and len(frames) > 2:
            traces.attach(request, request_meta(frames[-1]).get(TRACE_HEADERS_KEY))
        return [request]
    if type_byte == REQ_TYPE_ABORT:
        return [AbortReq(rid=rid) for rid in _DEC_ABORT.decode(frames[1])]
    if type_byte == REQ_TYPE_CONTROL:
        return [control_request(frames[1])]
    raise ValueError(f"unknown request type byte {type_byte!r}")


def _malformed_request_id(frames: list[bytes]) -> str | None:
    """The rid of an ADD whose typed decode failed: element 1 of the positional
    array, read loosely. ``None`` when even that cannot be read."""
    if len(frames) < 2 or bytes(frames[0]) != REQ_TYPE_ADD:
        return None
    try:
        payload = msgspec.msgpack.decode(frames[1])
    except Exception:
        return None
    if isinstance(payload, list) and len(payload) > 1 and isinstance(payload[1], str):
        return payload[1]
    return None


def engine_identity(engine_index: int) -> bytes:
    if not 0 <= engine_index <= MAX_ENGINE_INDEX:
        raise ValueError(f"engine index {engine_index} does not fit a u16 identity")
    return struct.pack("<H", engine_index)


# ----------------------------------------------------------------------------
# Adapters the scheduler drives.
# ----------------------------------------------------------------------------


class MsgpackSendSocket:
    """The scheduler's sender in this mode, in ``SenderWrapper``'s shape.

    Created before the model loads (the scheduler hands its sender to other
    components during init) and attached to the PUSH socket once the
    handshake completes; anything sent before that is dropped with a log
    line. A ``BatchTokenIDOutput`` is sliced to :class:`BatchTokenIDSlimOutput`
    with the load tail sampled at send time, a ``BatchEmbeddingOutput`` to
    :class:`BatchEmbeddingSlimOutput`; an ``AbortReq`` the scheduler emits
    for a request becomes that request's terminal output, so SMG's stream
    never hangs on a scheduler-side abort; a control reply (handed back with
    the control request it answers) becomes a :class:`ControlReplySlim`
    under the request's call id; the scheduler's bare health signal (its
    answer to a probe it did not queue) becomes an empty token batch with no
    load tail (:meth:`send_health_signal`).
    """

    def __init__(self, engine_index: int = 0) -> None:
        """Own the transport and per-request tracing, hidden rows and counts."""
        self.socket: zmq.Socket | None = None
        self.engine_index = engine_index
        self._load_probe: Callable[[], LoadSnapshot] | None = None
        # Requests whose outputs this side could not relay: SMG was told, the
        # scheduler was not; the receiver's next drain aborts them there.
        self.pending_aborts: deque[str] = deque()
        # Managed controls require native release receipts, not synthetic errors.
        self.managed_native_receipts = False
        self._relay_failures_logged: set[tuple[str, str]] = set()
        # The traces of the requests in flight (started by the receiver from
        # the caller's context, ended here on the terminal output).
        self.traces = RequestTraces()
        # The elements of each request's cumulative hidden-state list already
        # consumed (the wire carries each output's new rows).
        self.hidden_rows = HiddenStateRows()
        self.output_adapter = SchedulerOutputAdapter()

    def attach(
        self,
        socket: zmq.Socket,
        engine_index: int,
        load_probe: Callable[[], LoadSnapshot] | None,
    ) -> None:
        self.socket = socket
        self.engine_index = engine_index
        self._load_probe = load_probe
        self._load_cache: tuple[float, dict] | None = None

    def _load_tail(self) -> dict:
        """The scheduler's load, refreshed at most every ``LOAD_TAIL_REFRESH_S``:
        the snapshot walks the waiting queue, too much for every decode step
        of a busy rank, and routing tolerates a tail that old."""
        if self._load_probe is None:
            return {}
        now = time.monotonic()
        if self._load_cache is not None and now - self._load_cache[0] < LOAD_TAIL_REFRESH_S:
            return self._load_cache[1]
        try:
            load = self._load_probe()
            tail = dict(
                num_running=int(load.num_running_reqs),
                num_waiting=int(load.num_waiting_reqs),
                kv_used_tokens=int(load.num_used_tokens),
                kv_total_tokens=int(load.max_total_num_tokens),
            )
        except Exception as exc:  # the load tail is best-effort: never fail an output over it
            logger.warning("zmq msgpack: load snapshot failed: %s", exc)
            return {}
        self._load_cache = (now, tail)
        return tail

    def _send_slim(self, slim: msgspec.Struct) -> None:
        if self.socket is None:
            logger.warning("zmq msgpack: dropping a %s before the handshake", type(slim).__name__)
            return
        self.socket.send(_ENC.encode(slim), copy=False)

    def send_control_reply(self, call_id: int, success: bool, message: str | None) -> None:
        self._send_slim(
            ControlReplySlim(
                call_id=int(call_id),
                success=bool(success),
                message=message,
                engine_index=self.engine_index,
            )
        )

    def send_output(self, output: Any, recv_obj: object | None = None) -> None:
        """Relay one scheduler output. This runs on the scheduler's loop, so
        it never raises: an output this side cannot convert ends its requests
        with a terminal abort (SMG's streams must not hang) and queues them
        for an abort in the scheduler, which would otherwise keep decoding
        for clients that already got an error (``pending_aborts``, read by
        the receiver's next drain). The traceback is logged once per output
        and exception type; a failure that repeats every step logs one line."""
        try:
            self._relay(output, recv_obj)
        except Exception as exc:
            rids = list(getattr(output, "rids", None) or [])
            if not rids and getattr(output, "rid", None):
                rids = [output.rid]
            kind = type(output).__name__
            key = (kind, type(exc).__name__)
            if key not in self._relay_failures_logged:
                self._relay_failures_logged.add(key)
                log_failure(
                    logger,
                    logging.ERROR,
                    "zmq msgpack: could not relay a %s for %s (later %s failures of this "
                    "type log one line)",
                    kind,
                    rids,
                    key[1],
                    exc=exc,
                )
            else:
                line = "zmq msgpack: could not relay a %s for %s"
                log_failure(logger, logging.WARNING, line, kind, rids, exc=exc)
            reasons = getattr(output, "finished_reasons", None) or []
            for index, rid in enumerate(rids):
                if self.managed_native_receipts and not (
                    (index < len(reasons) and reasons[index] is not None)
                    or type(output).__name__ == "AbortReq"
                ):
                    self.pending_aborts.append(rid)
                    continue
                try:
                    self.send_terminal_abort(
                        rid, f"the scheduler's output could not be relayed: {exc}", status=None
                    )
                except Exception as nested:  # the socket is gone: nothing left to tell
                    logger.warning("zmq msgpack: could not abort %s: %s", rid, nested)
                self.pending_aborts.append(rid)

    def _relay(self, output: Any, recv_obj: object | None) -> None:
        from sglang.srt.managers.io_struct import (
            AbortReq,
            BatchEmbeddingOutput,
            BatchTokenIDOutput,
            FlushCacheReqOutput,
            HealthCheckOutput,
            ProfileReqOutput,
        )

        if isinstance(output, BatchTokenIDOutput):
            self._send_slim(
                BatchTokenIDSlimOutput.from_full(
                    output,
                    engine_index=self.engine_index,
                    hidden_rows=self.hidden_rows.column(output),
                    output_adapter=self.output_adapter,
                    **self._load_tail(),
                )
            )
            self.traces.finish_batch(output.rids, getattr(output, "finished_reasons", None) or [])
        elif isinstance(output, BatchEmbeddingOutput):
            self._send_slim(
                BatchEmbeddingSlimOutput.from_full(
                    output, engine_index=self.engine_index, **self._load_tail()
                )
            )
            self.traces.finish_batch(output.rids, getattr(output, "finished_reasons", None) or [])
        elif isinstance(output, (FlushCacheReqOutput, ProfileReqOutput)):
            # The scheduler hands the answered request back; its rid names
            # the call. A reply for a request this side did not issue (the
            # scheduler's own) has no consumer here.
            call_id = control_call_id(getattr(recv_obj, "rid", None))
            if call_id is None:
                call_id = control_call_id(getattr(output, "rid", None))
            if call_id is None:
                logger.debug(
                    "zmq msgpack: dropping %s for no control call of SMG's", type(output).__name__
                )
                return
            self.send_control_reply(call_id, bool(output.success), output.message)
        elif isinstance(output, AbortReq) and output.rid:
            # The scheduler's own abort: its status (400 when it refused the
            # request, none for an operational abort), not this side's.
            reason = output.finished_reason or {}
            status = reason.get("status_code")
            self.send_terminal_abort(
                output.rid,
                output.abort_message or reason.get("message") or "Aborted",
                status=int(status) if isinstance(status, int) else None,
            )
        elif isinstance(output, HealthCheckOutput):
            # The scheduler's answer to a health probe it did not queue (busy
            # with a chunked prefill or a running batch): a bare signal that
            # it is alive, which SMG reads as any output since its probe
            # started.
            self.send_health_signal()
        else:
            logger.debug(
                "zmq msgpack: dropping control reply %s (no consumer on this wire)",
                type(output).__name__,
            )

    def send_terminal_abort(self, rid: str, message: str, status: int | None = 400) -> None:
        """One request's terminal ``abort`` output with no tokens; a request
        this side refused is the client's error (400) unless told otherwise."""
        self.output_adapter.forget(rid)
        self._send_slim(
            BatchTokenIDSlimOutput(
                rids=[rid],
                output_ids=[[]],
                finished_reasons=["abort"],
                finished_messages=[message],
                finished_matched=[None],
                prompt_tokens=[0],
                completion_tokens=[0],
                cached_tokens=[0],
                output_token_logprobs_val=[[]],
                output_token_logprobs_idx=[[]],
                engine_index=self.engine_index,
                finished_status=[status],
                **self._load_tail(),
            )
        )
        self.traces.finish(rid)
        self.hidden_rows.forget(rid)

    def send_health_signal(self) -> None:
        """The scheduler's bare health signal as an output with nothing in
        it: no request columns and, on purpose, no load tail. SMG stamps any
        output as the scheduler having spoken since its probe started, and
        reads an outputs-less batch WITH a load tail as a stats-only step
        report (a wire that reports every step), which this scheduler's
        silences are not."""
        self._send_slim(
            BatchTokenIDSlimOutput(
                rids=[],
                output_ids=[],
                finished_reasons=[],
                finished_messages=[],
                finished_matched=[],
                prompt_tokens=[],
                completion_tokens=[],
                cached_tokens=[],
                output_token_logprobs_val=[],
                output_token_logprobs_idx=[],
                engine_index=self.engine_index,
            )
        )

    def send_engine_dead(self) -> None:
        """Best-effort ENGINE_CORE_DEAD on shutdown or crash; never raises."""
        if self.socket is None:
            return
        try:
            self.socket.send(ENGINE_CORE_DEAD, zmq.NOBLOCK)
        except Exception as exc:
            logger.warning("zmq msgpack: ENGINE_CORE_DEAD send failed: %s", exc)

    def close(self) -> None:
        if self.socket is not None:
            self.socket.close()
            self.socket = None


class MsgpackRecvSocket:
    """The scheduler's request source in this mode.

    ``drain`` is the contract the scheduler's request receiver already uses
    for an in-process ring: return every decoded request currently available
    without blocking. The tokenizer manager's request-side duties this
    transport bypasses run here: ``SamplingParams.normalize``/``verify`` and
    the ``n`` fan-out SMG performs itself. A request that fails them is not
    dropped (that would hang SMG's stream); it is answered with a terminal
    abort through the sender. A malformed frame is logged and skipped for the
    same reason it must never raise: an exception here would kill the
    scheduler.
    """

    def __init__(
        self,
        socket: zmq.Socket,
        vocab_size: int,
        reject: Callable[[str, str], None],
        tokenizer: object | None = None,
        control_reply: Callable[[int, bool, str | None], None] | None = None,
        pending_aborts: deque[str] | None = None,
        traces: RequestTraces | None = None,
    ) -> None:
        self.socket = socket
        self._vocab_size = vocab_size
        self._reject = reject
        self._control_reply = control_reply
        # The sender's registry of request traces: an ADD's metadata frame
        # starts one, the terminal output ends it.
        self._traces = traces
        # The sender's queue of requests it already ended on SMG's side.
        self._pending_aborts = pending_aborts if pending_aborts is not None else deque()
        # The scheduler's tokenizer when it keeps one (grammar-constrained
        # decoding needs it); normalization then resolves stop strings too.
        self._tokenizer = tokenizer

    def _validation_error(self, req: TokenizedGenerateReqInput) -> str | None:
        params = req.sampling_params
        try:
            params.normalize(self._tokenizer)
            params.verify(self._vocab_size)
        except Exception as exc:  # drain must never raise: any failure is the request's
            return str(exc)
        if params.n != 1:
            return f"n={params.n} is not served on this wire; SMG fans out n > 1 itself"
        if req.input_ids is None or len(req.input_ids) == 0:
            return "input_ids are required on this wire"
        return None

    def _embedding_validation_error(self, req: TokenizedEmbeddingReqInput) -> str | None:
        # What the Python servicer does before it hands an embedding request
        # to the scheduler: normalize the (sampling-less) params.
        try:
            req.sampling_params.max_new_tokens = 0
            req.sampling_params.normalize(self._tokenizer)
        except Exception as exc:  # drain must never raise: any failure is the request's
            return str(exc)
        if req.input_ids is None or len(req.input_ids) == 0:
            return "input_ids are required on this wire"
        return None

    def drain(self, max_recv: int) -> list:
        from sglang.srt.managers.io_struct import (
            AbortReq,
            TokenizedEmbeddingReqInput,
            TokenizedGenerateReqInput,
        )

        # Requests the sender ended on SMG's side (an output it could not
        # relay) still run here: free them, the way an ABORT frame would.
        received: list = []
        while self._pending_aborts and (max_recv < 0 or len(received) < max_recv):
            received.append(AbortReq(rid=self._pending_aborts.popleft()))
        while max_recv < 0 or len(received) < max_recv:
            try:
                frames = self.socket.recv_multipart(zmq.NOBLOCK, copy=False)
            except zmq.ZMQError:  # Again, or the context going away
                break
            frames = [frame.buffer for frame in frames]
            try:
                decoded = decode_request_frames(frames, self._traces)
            except ControlError as exc:
                logger.warning("zmq msgpack: control call %d refused: %s", exc.call_id, exc)
                if self._control_reply is not None:
                    self._control_reply(exc.call_id, False, str(exc))
                continue
            except Exception as exc:
                # A request SMG built that this scheduler cannot decode (a
                # version-skewed field, a value the engine's validation
                # refuses) is still SMG's request: answer it so the stream
                # ends, when its id can be read, rather than dropping it.
                rid = _malformed_request_id(frames)
                if rid is not None:
                    line = "zmq msgpack: rejecting undecodable request %s"
                    log_failure(logger, logging.WARNING, line, rid, exc=exc)
                    self._answer(rid, f"the scheduler could not decode the request: {exc}")
                else:
                    log_failure(
                        logger,
                        logging.WARNING,
                        "zmq msgpack: dropping a malformed message (%d frames, sizes=%s)",
                        len(frames),
                        [len(frame) for frame in frames],
                        exc=exc,
                    )
                continue
            for obj in decoded:
                if isinstance(obj, TokenizedGenerateReqInput):
                    reason = self._validation_error(obj)
                elif isinstance(obj, TokenizedEmbeddingReqInput):
                    reason = self._embedding_validation_error(obj)
                else:
                    reason = None
                if reason is not None:
                    # SGLang's own words can quote the request, its stop strings for one.
                    logger.warning(
                        "zmq msgpack: rejecting request %s, reason of %d characters",
                        obj.rid,
                        len(reason),
                    )
                    logger.debug("zmq msgpack: rejecting request %s: %s", obj.rid, reason)
                    self._answer(obj.rid or "", reason)
                    continue
                received.append(obj)
        return received

    def _answer(self, rid: str, reason: str) -> None:
        try:
            self._reject(rid, reason)
        except zmq.ZMQError as exc:  # SMG gone mid-rejection: nothing to answer
            logger.warning("zmq msgpack: could not answer rejected request %s: %s", rid, exc)

    def close(self) -> None:
        self.socket.close()


# ----------------------------------------------------------------------------
# Handshake.
# ----------------------------------------------------------------------------


def _recv_init_with_timeout(socket: zmq.Socket) -> list[bytes]:
    waited_ms = 0
    while waited_ms < INIT_TIMEOUT_MS:
        if socket.poll(INIT_POLL_SLICE_MS, zmq.POLLIN):
            return socket.recv_multipart()
        waited_ms += INIT_POLL_SLICE_MS
        logger.info(
            "zmq msgpack handshake: waiting for SMG's INIT (%ds elapsed)", waited_ms // 1000
        )
    raise TimeoutError(f"zmq msgpack handshake: no INIT from SMG after {INIT_TIMEOUT_MS} ms")


def _unbounded(socket: zmq.Socket) -> zmq.Socket:
    """No high-water marks and no linger, as the scheduler's own channels: a
    stalled SMG queues in memory rather than blocking the event loop inside
    ``send``, and shutdown never waits on it."""
    socket.setsockopt(zmq.SNDHWM, 0)
    socket.setsockopt(zmq.RCVHWM, 0)
    socket.setsockopt(zmq.LINGER, 0)
    return socket


def _enable_ipv6_if_needed(sock: zmq.Socket, address: str) -> None:
    """Enable dual-stack ``ZMQ_IPV6`` on ``sock`` for ``tcp://`` endpoints so
    both bracketed IPv6 literals and IPv6-only DNS hostnames connect cleanly."""
    if address.startswith("tcp://"):
        sock.setsockopt(zmq.IPV6, 1)


def _split_tcp_endpoint(endpoint: str) -> tuple[str, int] | None:
    """Return ``(bare_host, port)`` for a valid ``tcp://<host>:<port>`` endpoint."""
    if not endpoint.startswith("tcp://"):
        return None
    host, raw_port = split_tcp_host_port(endpoint)
    port = parse_tcp_port(raw_port, allow_zero=True)
    if not host or port is None:
        return None
    return host, port


def _is_wildcard_host(host: str) -> bool:
    """Whether ``host`` is a wildcard bind address (``*``, ``0.0.0.0``, ``::``)."""
    return host_flags(host)[1]


def _endpoint_bind_family(endpoint: str) -> int:
    """Return the socket address family bound by a wildcard TCP ``endpoint``."""
    parsed = _split_tcp_endpoint(endpoint)
    if parsed is None:
        return socket.AF_UNSPEC
    host, _ = parsed
    if host in ("*", "0.0.0.0"):
        return socket.AF_INET
    if host == "::":
        return socket.AF_INET6
    return socket.AF_UNSPEC


def _resolve_node_host_for_peer(
    peer_address: str | None,
    *,
    family: int = socket.AF_UNSPEC,
) -> str | None:
    """Resolve this node's reachable IP address for peers connecting from ``peer_address``.

    Honors ``SGLANG_HOST_IP`` when explicitly set to a concrete host compatible
    with ``family``, otherwise queries the OS routing table with a
    non-transmitting UDP connect toward ``peer_address`` filtered by ``family``
    so multi-homed and dual-stack hosts advertise an interface matching the
    bound publisher's address family.
    """
    peer_parsed = _split_tcp_endpoint(peer_address) if peer_address else None
    cross_host_peer = peer_parsed is not None and not host_flags(peer_parsed[0])[0]
    raw = os.environ.get("SGLANG_HOST_IP", "").strip()
    if raw:
        bare = raw[1:-1] if raw.startswith("[") and raw.endswith("]") else raw
        bare_loopback, bare_wildcard = host_flags(bare) if bare else (False, True)
        if bare and not bare_wildcard and not (cross_host_peer and bare_loopback):
            is_ipv6 = ":" in bare
            if (
                (family == socket.AF_INET and not is_ipv6)
                or (family == socket.AF_INET6 and is_ipv6)
                or family == socket.AF_UNSPEC
            ):
                return bare
    if peer_parsed is None:
        return None
    peer_host, peer_port = peer_parsed
    if not peer_port:
        return None
    try:
        infos = socket.getaddrinfo(peer_host, peer_port, family=family, type=socket.SOCK_DGRAM)
    except OSError:
        return None
    for resolved_family, socktype, proto, _, sockaddr in infos:
        try:
            with socket.socket(resolved_family, socktype, proto) as probe:
                probe.connect(sockaddr)
                local_ip = str(probe.getsockname()[0])
            if local_ip and not _is_wildcard_host(local_ip):
                return local_ip
        except OSError:
            continue
    return None


def _offset_sglang_kv_endpoint(endpoint: str, dp_rank: int) -> str:
    """Mirror SGLang's ``ZmqEventPublisher.offset_endpoint_port`` for a rank."""
    if not endpoint or dp_rank == 0:
        return endpoint
    if "inproc" in endpoint:
        return f"{endpoint}_dp{dp_rank}"
    parsed = _split_tcp_endpoint(endpoint)
    if parsed is not None:
        host, port = parsed
        return f"tcp://{host_port(host, port + dp_rank)}"
    return endpoint


def _resolve_bound_kv_endpoint(endpoint: str, node_host: str | None) -> str:
    """Rewrite a wildcard TCP bind address to ``node_host`` when address-family compatible."""
    parsed = _split_tcp_endpoint(endpoint)
    if parsed is None:
        return endpoint
    host, port = parsed
    if _is_wildcard_host(host) and node_host:
        is_ipv6_node = ":" in node_host
        if host in ("*", "0.0.0.0") and is_ipv6_node:
            # SGLang's ZmqEventPublisher binds IPv4 only for "*" / "0.0.0.0"
            # (it does not set ZMQ_IPV6), so an IPv6 peer route is unreachable.
            return endpoint
        if host == "::" and not is_ipv6_node:
            return endpoint
        return f"tcp://{host_port(node_host, port)}"
    return endpoint


def scheduler_kv_events_config(
    scheduler: Scheduler,
    handshake_address: str | None = None,
) -> dict[str, Any] | None:
    """Resolve this rank's concrete ZMQ KV-event publisher config for the handshake.

    Compatible with both SGLang v0.5.21 (where ``init_kv_events_publisher`` runs
    after ``maybe_init_rust_server``) and v0.5.23+ (where it runs before and
    exposes ``_local_pub_endpoint`` / ``_local_replay_endpoint``). Returns ``None``
    when KV events are disabled, non-ZMQ, or connect-style (no listening socket).
    """
    kv_wrapper = getattr(scheduler, "kv_events_publisher", None)
    if kv_wrapper is not None and not getattr(kv_wrapper, "enable_kv_cache_events", True):
        return None

    raw = getattr(resolved_server_args(scheduler.server_args), "kv_events_config", None)
    if not raw:
        return None
    try:
        config = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(config, Mapping) or config.get("publisher", "null") != "zmq":
        return None

    dp_rank = scheduler_dp_rank(scheduler)
    publisher = getattr(kv_wrapper, "kv_event_publisher", None) if kv_wrapper is not None else None
    bound_pub = getattr(publisher, "_local_pub_endpoint", None) if publisher is not None else None
    bound_replay = (
        getattr(publisher, "_local_replay_endpoint", None) if publisher is not None else None
    )

    raw_endpoint = str(config.get("endpoint") or "tcp://*:5557")
    explicit_bind = parse_kv_bind(config.get("bind"))
    supports_bind = kv_events_supports_bind()
    if explicit_bind is False and supports_bind:
        return None
    if isinstance(bound_pub, str) and bound_pub:
        effective_endpoint = bound_pub
    else:
        effective_endpoint = _offset_sglang_kv_endpoint(raw_endpoint, dp_rank)
        parsed = _split_tcp_endpoint(effective_endpoint)
        if parsed is not None:
            host, _ = parsed
            # SGLang's ZmqEventPublisher connects instead of binding concrete
            # non-wildcard TCP PUB addresses unless the release supports `bind=True`
            # (v0.5.23+); v0.5.21 drops `bind` and always connects on concrete IPs.
            if not _is_wildcard_host(host) and not (explicit_bind is True and supports_bind):
                return None

    node_host = _resolve_node_host_for_peer(
        handshake_address, family=_endpoint_bind_family(effective_endpoint)
    )
    resolved_endpoint = _resolve_bound_kv_endpoint(effective_endpoint, node_host)
    if (
        node_host is None
        and handshake_address
        and handshake_address.startswith("tcp://")
        and (parsed_eff := _split_tcp_endpoint(effective_endpoint)) is not None
        and _is_wildcard_host(parsed_eff[0])
    ):
        logger.warning(
            "Could not resolve a node address matching KV-event publisher %s toward leader %s; "
            "set SGLANG_HOST_IP to a routable address of that family or the leader KV relay will "
            "be unavailable",
            effective_endpoint,
            handshake_address,
        )

    raw_replay = config.get("replay_endpoint")
    effective_replay = (
        bound_replay
        if isinstance(bound_replay, str) and bound_replay
        else (_offset_sglang_kv_endpoint(str(raw_replay), dp_rank) if raw_replay else None)
    )
    resolved_replay: str | None = None
    if effective_replay:
        replay_family = _endpoint_bind_family(effective_replay)
        replay_host = (
            node_host
            if replay_family == _endpoint_bind_family(effective_endpoint)
            else _resolve_node_host_for_peer(handshake_address, family=replay_family)
        )
        resolved_replay = _resolve_bound_kv_endpoint(effective_replay, replay_host)
        if (
            replay_host is None
            and handshake_address
            and handshake_address.startswith("tcp://")
            and (parsed_replay := _split_tcp_endpoint(effective_replay)) is not None
            and _is_wildcard_host(parsed_replay[0])
        ):
            logger.warning(
                "Could not resolve a node address matching KV-event replay %s toward leader %s; "
                "set SGLANG_HOST_IP to a routable address of that family or the leader KV relay "
                "will be unavailable",
                effective_replay,
                handshake_address,
            )

    def _uint32_or_default(key: str, default: int) -> int:
        value = config.get(key)
        if value is None:
            return default
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            try:
                as_float = float(value)
            except (TypeError, ValueError):
                return default
            if not math.isfinite(as_float) or not as_float.is_integer():
                return default
            parsed = int(as_float)
        # SGLang accepts non-positive queue sizes (e.g. -1) for unbounded Queue;
        # Rust decodes wire metadata fields as u32, where 0 preserves unbounded.
        return min(max(0, parsed), 0xFFFF_FFFF)

    return {
        "enable_kv_cache_events": True,
        "publisher": "zmq",
        "endpoint": resolved_endpoint,
        "replay_endpoint": resolved_replay,
        "buffer_steps": _uint32_or_default("buffer_steps", 10_000),
        "hwm": _uint32_or_default("hwm", 100_000),
        "max_queue_size": _uint32_or_default("max_queue_size", 100_000),
        "topic": str(config.get("topic") or ""),
    }


def connect_msgpack_engine(
    context: zmq.Context,
    handshake_address: str,
    engine_index: int,
    ready_response: WireEngineCoreReadyResponse,
    vocab_size: int,
    sender: MsgpackSendSocket,
    load_probe: Callable[[], LoadSnapshot] | None = None,
    tokenizer: object | None = None,
) -> MsgpackRecvSocket:
    """Run the startup handshake against SMG and wire both adapters.

    1. HELLO on the handshake DEALER (identity = engine index).
    2. recv INIT -> SMG's input/output addresses.
    3. READY on the handshake DEALER.
    4. connect the input DEALER and register with the ready response.
    5. connect the output PUSH and attach it to ``sender``.
    """
    identity = engine_identity(engine_index)

    handshake = context.socket(zmq.DEALER)
    _enable_ipv6_if_needed(handshake, handshake_address)
    handshake.setsockopt(zmq.IDENTITY, identity)
    handshake.connect(handshake_address)
    logger.info("zmq msgpack handshake: dialing %s", handshake_address)
    hello = WireReadyMessage(
        status="HELLO", local=True, headless=True, engine_count=ready_response.data_parallel_size
    )
    handshake.send(encode(hello))
    init = decode_init(_recv_init_with_timeout(handshake)[-1])
    handshake.send(encode(msgspec.structs.replace(hello, status="READY")))
    if not init.addresses.inputs or not init.addresses.outputs:
        raise ValueError(
            "zmq msgpack handshake: INIT carried no input/output addresses: "
            f"inputs={init.addresses.inputs} outputs={init.addresses.outputs}"
        )
    input_address, output_address = init.addresses.inputs[0], init.addresses.outputs[0]
    logger.info("zmq msgpack handshake: INIT input=%s output=%s", input_address, output_address)

    input_socket = _unbounded(context.socket(zmq.DEALER))
    _enable_ipv6_if_needed(input_socket, input_address)
    input_socket.setsockopt(zmq.IDENTITY, identity)
    input_socket.connect(input_address)
    input_socket.send(encode(ready_response))

    output_socket = _unbounded(context.socket(zmq.PUSH))
    _enable_ipv6_if_needed(output_socket, output_address)
    output_socket.connect(output_address)
    sender.attach(output_socket, engine_index, load_probe)

    handshake.close()
    logger.info("zmq msgpack handshake: complete (engine_index=%d)", engine_index)
    return MsgpackRecvSocket(
        input_socket,
        vocab_size,
        sender.send_terminal_abort,
        tokenizer,
        control_reply=sender.send_control_reply,
        pending_aborts=sender.pending_aborts,
        traces=sender.traces,
    )


def _sglang_version() -> str:
    try:
        from sglang.version import __version__

        return __version__
    except Exception:
        return "unknown"


def scheduler_dp_rank(scheduler: Scheduler) -> int:
    """The scheduler's rank among the engine's schedulers, 0 without DP: the
    identity it dials with and the ``data_parallel_rank`` it reports. SGLang
    <= 0.5.20 keeps the DP rank on the scheduler's own parallel state; later
    versions publish it on the parallel context (which the older context
    raises for). On the pinned release ``dp_rank`` is the attention-DP rank
    under ``--enable-dp-attention``. The newer releases, which resolve the
    flag into ``attn_dp_size``, keep the attention group's rank in
    ``attn_dp_rank``: that is the scheduler's rank once ``attn_dp_size`` is
    above one, whichever index ``dp_rank`` then carries (the engine runs one
    of ``dp_size`` and ``attn_dp_size`` at 1: attention DP does not run inside
    replicas); plain data parallelism on those releases resolves to an
    ``attn_dp_size`` of 1 and keeps ``dp_rank``, the replica index, so every
    scheduler dials with its own identity."""
    state = getattr(scheduler, "ps", None)
    if state is None:
        from sglang.srt.runtime_context import get_parallel

        state = get_parallel()
    rank = _parallel_rank(state, "dp_rank") or 0
    attn_dp_size = _parallel_rank(state, "attn_dp_size")
    if attn_dp_size is None:
        attn_dp_size = EngineConfigView(
            resolved_server_args(scheduler.server_args)
        ).server_args.attention_dp_width
    if attn_dp_size <= 1:
        return rank
    attn_rank = _parallel_rank(state, "attn_dp_rank")
    return rank if attn_rank is None else attn_rank


def _parallel_rank(state: Any, name: str) -> int | None:
    """``state.<name>`` as an int; ``None`` when the state has no such rank."""
    try:
        rank = getattr(state, name)
    except AttributeError:
        return None
    return int(rank) if rank is not None else None


def _add_structs() -> tuple[type, ...]:
    """The release's structs an ``ADD`` decodes into: the two requests, then
    the encode-dispatch failure notice on a release that has it (0.5.20 and
    later). The Rust servicer sends no media for the encoders to a scheduler
    that does not declare the notice, so none arrives on 0.5.19."""
    io_struct = importlib.import_module("sglang.srt.managers.io_struct")
    requests = (io_struct.TokenizedGenerateReqInput, io_struct.TokenizedEmbeddingReqInput)
    notice = getattr(io_struct, "EncoderDispatchErrorReq", None)
    return requests if notice is None else (*requests, notice)


def request_layouts() -> dict[str, list[str]]:
    """The field order of the structs an ``ADD`` decodes into (see
    :func:`_add_structs`), of the sampling params
    nested in them and of the multimodal payload's two structs (the processor
    output in the ``mm_inputs`` slot and its items), from the running
    release's own classes (``__struct_fields__``: declaration order, base
    classes first, the tag not counted), by class name."""
    from sglang.srt.sampling.sampling_params import SamplingParams

    from smg_grpc_servicer.sglang.compat import get_multimodal_types

    _, MultimodalDataItem, MultimodalProcessorOutput = get_multimodal_types()

    return {
        cls.__name__: list(cls.__struct_fields__)
        for cls in (
            *_add_structs(),
            SamplingParams,
            MultimodalProcessorOutput,
            MultimodalDataItem,
        )
    }


def ready_response_for_scheduler(scheduler: Scheduler) -> WireEngineCoreReadyResponse:
    """The facts SMG reads at registration, from a loaded scheduler."""
    args = resolved_server_args(scheduler.server_args)
    view = EngineConfigView(args).server_args
    page_size = int(getattr(scheduler, "page_size", 1) or 1)
    max_total = int(getattr(scheduler, "max_total_num_tokens", 0) or 0)
    chunked_prefill_size = getattr(scheduler, "chunked_prefill_size", None) or 0
    tp_size, pp_size = int(args.tp_size), int(args.pp_size)
    # The attention-DP width on either engine release (the pinned release's
    # `dp_size` under `--enable-dp-attention`, the newer releases' resolved
    # `attn_dp_size`): attention DP splits the TP group across it, and the
    # newer releases' attention context parallelism (`attn_cp_size`) splits
    # one attention group's TP width further; otherwise each data-parallel
    # rank is a full replica with the whole TP group.
    attention_dp_width = view.attention_dp_width
    attention_split = attention_dp_width * (view.attn_cp_size or 1)
    attn_tp_size = max(1, tp_size // attention_split) if attention_split > 1 else tp_size
    vision = v41_vision(getattr(scheduler.model_config, "hf_config", None))
    vision_patch_size, vision_downsample_ratio = vision or (None, None)
    return WireEngineCoreReadyResponse(
        max_model_len=int(scheduler.model_config.context_len),
        num_gpu_blocks=max_total // page_size,
        block_size=page_size,
        dtype=wire_dtype(scheduler.model_config.dtype),
        multimodal_encoder_dtype=encoder_dtype(None, lambda: scheduler.model_config.dtype),
        vllm_version=f"sglang-{_sglang_version()}",
        world_size=tp_size * pp_size,
        # The schedulers the engine runs, one handshake each, as the launcher
        # counts them (`data_parallel_size` in its server facts).
        data_parallel_size=view.scheduler_count,
        tensor_parallel_size=attn_tp_size,
        pipeline_parallel_size=pp_size,
        data_parallel_rank=scheduler_dp_rank(scheduler),
        # The scheduler's bound is one attention-DP worker's share of the
        # flag; the Rust servicer reports the handshake's figure as the
        # worker's window, so it goes out in the flag's units (what an
        # explicit --max-running-requests reports), as GetServerInfo's does.
        max_num_seqs=int(getattr(scheduler, "max_running_requests", 0) or 0) * attention_dp_width,
        # A disabled chunked prefill is -1 here; the wire field is a cap >= 0.
        max_num_batched_tokens=max(0, int(chunked_prefill_size)),
        instance_id=str(args.served_model_name or scheduler.model_config.model_path),
        kv_cache_size_tokens=max_total,
        positional_layouts=request_layouts(),
        vision_patch_size=vision_patch_size,
        vision_downsample_ratio=vision_downsample_ratio,
    )


def connect_scheduler(
    scheduler: Scheduler,
    context: zmq.Context,
    sender: MsgpackSendSocket,
    handshake_address: str,
    engine_index: int,
) -> MsgpackRecvSocket:
    """Handshake this (rank-zero) scheduler with SMG and return its request
    source. Each DP rank dials with its own identity, ``engine_index +
    dp_rank``; SMG tells ranks apart, and routes requests back, by it."""
    ready = ready_response_for_scheduler(scheduler)
    kv_events_config = scheduler_kv_events_config(scheduler, handshake_address)
    if kv_events_config is not None:
        ready = msgspec.structs.replace(ready, kv_events_config=kv_events_config)
    return connect_msgpack_engine(
        context,
        handshake_address,
        int(engine_index) + scheduler_dp_rank(scheduler),
        ready,
        int(scheduler.model_config.vocab_size),
        sender,
        # The load inquirer is built after this point of Scheduler.__init__.
        load_probe=lambda: scheduler.load_inquirer.get_loads(),
        tokenizer=getattr(scheduler, "tokenizer", None),
    )
