"""The planned warm-up of the SGLang servicers: the shared plan
(:mod:`smg_grpc_servicer.warmup`) with the figures SGLang's server arguments
carry, and the wire over the servicer's own gRPC port.

SGLang captures its decode graphs at start for its own batch-size list and
precompiles what its JIT registry knows; the kernels it selects or compiles
per token count (its fused MoE and GEMM paths on the newer GPUs) are still
reached lazily by the first request at each count. The plan visits them before
the health flips, under ``SMG_SGLANG_SERVICER_WARMUP``.

The plan keeps to the length classes (:attr:`WarmupInputs.every_prefill_length`
stays off): the first use of a prefill length between two classes has only
cost this engine a kernel search, never a hang, and at its default step of
16,384 tokens a pass over every length would take an hour.

A prefill or decode side of a disaggregated pair plans as a single engine
does: its requests carry the engine's own stand-in bootstrap (what the
engine's warm-up sets in disaggregation mode: the fake-transfer host and room
0), a transfer to nobody on either side, so the side warms up without its peer
and no first request of a prompt-length class pays a kernel compile under the
Router's prefill-liveness bound. The prefill side skips the decode staircase (:attr:`WarmupInputs.prefill_only`):
its decode steps run on its peer. Under ``SMG_SGLANG_SERVICER_WARMUP_PREFILL_STEP``
(default ``auto``), senders that accept an empty final KV chunk enable the
full prefill ladder (optional repetition-penalty steps first, when
``default_sampling_params_json`` sets a non-neutral ``repetition_penalty``;
then bucket grid, length classes on ``full``, odd variants, multi-sequence
prefill batches, logprob step, and second pass) while skipping
the decode staircase; older or unconfirmed releases keep to one small stand-in
request per rank (carrying the default ``repetition_penalty`` when set, plus the
media step when asked for) so held stand-in KV stays
bounded, with ``on`` and ``off`` available as explicit overrides.
The language side of an encode-disaggregated deployment (``--language-only``)
plans as a single engine: a text warm-up request carries no media, so it
reaches the scheduler untouched and the encoders see nothing of it, and the
first forward of a fresh scheduler process is paid here rather than by the
first request (the engine's own frontend warms that role on the text path for
the same reason). The text ladder does not reach the scheduler's media path,
whose own first use (the first forward with precomputed embeddings) costs a
fresh worker seconds once; so where that worker's frontend dispatches to the
encoders, the plan ends its shapes with one image through them
(:func:`media_warmup`: the prompt the model's own chat template renders around
one image item, its token ids, and the engine's own minimal warm-up image as a
data URL), the production path once, before SERVING. Managed EPD Prefill and
Decode workers are the carve-out: they have no frontend encoder dispatch and
their managed fence refuses raw ``mm_inputs``, so they plan the text stand-in
pass alone. A template that renders
no image placeholder leaves the media request out, and one the encoders cannot
serve yet is a logged step, never the end of the start. The encoder-only role takes
no plan: the engine's entrypoint runs it on its own encoder server, never on a
servicer.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import struct
from collections.abc import Callable, Mapping
from typing import Any

from smg_grpc_servicer.sglang.compat import (
    resolve_server_args,
    resolved_server_args,
    standin_kv_freed,
)
from smg_grpc_servicer.sglang.config_view import EngineConfigView
from smg_grpc_servicer.warmup import (
    FLUSH_IDLE_WAIT_SECS,
    OFF_VALUES,
    WarmupInputs,
    WarmupRequest,
    normalize_repetition_penalty,
    refused,
    unserved,
)

logger = logging.getLogger(__name__)

WARMUP_ENV = "SMG_SGLANG_SERVICER_WARMUP"
#: Override automatic selection of the prefill ladder with on or off.
PREFILL_STEP_ENV = "SMG_SGLANG_SERVICER_WARMUP_PREFILL_STEP"
#: The values of :data:`PREFILL_STEP_ENV` that read as ``on`` (``off`` takes
#: the shared :data:`~smg_grpc_servicer.warmup.OFF_VALUES`).
PREFILL_STEP_ON_VALUES = ("on", "1", "true", "yes")
#: The setting when :data:`PREFILL_STEP_ENV` is unset: auto-detect whether the
#: installed SGLang accepts an empty final KV chunk.
DEFAULT_PREFILL_STEP = "auto"
#: The image of the media request: the engine's own minimal warm-up image (a
#: 32x32 black PNG, what its frontend sends its vision models at start),
#: carried as a data URL so the encoders fetch nothing.
WARMUP_IMAGE_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAYAAABzenr0AAAACXBIWXMAAA7EAAAOxAGVKw4bAAAAbUlEQVRY"
    "he3VsQ2AMAxE0Y/lIgNQULD/OqyCMgCihCKSG4yRuKuiNH6JLsoEbMACOGBcua9HOR7Y6w6swBwMy0qLTpke"
    "I77qdEBpBFAHBBDAGH8WrwJKI4AAegUCfAKgEgpQDvh3CR3oQCuav58qlAw73kKCSgAAAABJRU5ErkJggg=="
)
#: The text beside the image in the media request's prompt.
WARMUP_IMAGE_QUESTION = "Describe the image."
#: The engine's own prefill budget when the arguments carry neither a chunk
#: size nor a prefill budget as a count.
DEFAULT_STEP_TOKENS = 16384
#: The positions the engine's scheduler keeps back beyond a request's prompt
#: and its output budget: it admits a prompt below its ``max_req_input_len``
#: (the context less one, less five more) and answers one at or above it
#: with an error, so a prompt and a one-token output fill at most the
#: context less six; the plan's longest prompt stops there.
CONTEXT_RESERVE_TOKENS = 6
# The engine's own gRPC server sends messages up to this size.
_MAX_MESSAGE_BYTES = 1024 * 1024 * 256
# Fallback float32-representable penalties used only when a valid non-neutral
# float64 penalty would round to 1.0 or underflow to 0.0 on the protobuf wire.
_WIRE_PENALTY_ABOVE_ONE_FALLBACK = 1.05
_WIRE_PENALTY_BELOW_ONE_FALLBACK = 0.95


def _wire_repetition_penalty(value: float) -> float:
    """Return a float32-representable penalty, preserving non-neutrality on the wire."""
    if value == 1.0:
        return 1.0
    if not math.isfinite(value):
        return _WIRE_PENALTY_ABOVE_ONE_FALLBACK
    try:
        f32 = struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        f32 = float("inf")
    if not math.isfinite(f32) or not (0.0 < f32 <= 2.0) or f32 == 1.0:
        return _WIRE_PENALTY_ABOVE_ONE_FALLBACK if value > 1.0 else _WIRE_PENALTY_BELOW_ONE_FALLBACK
    return f32


def parse_prefill_step(text: str | None) -> str:
    """Normalize the prefill override or raise ValueError for an unknown value.

    Empty and unset values select ``auto``, which checks whether the stand-in
    sender accepts an empty final KV chunk.
    """
    raw = (text or "").strip().lower()
    if raw in ("", DEFAULT_PREFILL_STEP):
        return DEFAULT_PREFILL_STEP
    if raw in PREFILL_STEP_ON_VALUES:
        return "on"
    if raw in OFF_VALUES:
        return "off"
    raise ValueError(
        f"{PREFILL_STEP_ENV}={text!r}: expected auto, on or off "
        f"(the default is {DEFAULT_PREFILL_STEP})"
    )


def resolve_prefill_step(setting: str | bool) -> bool:
    """Only auto mode needs to probe the installed sender."""
    if isinstance(setting, bool):
        setting = "on" if setting else "off"
    if setting == DEFAULT_PREFILL_STEP:
        enabled = standin_kv_freed()
        reason = (
            "SGLang accepts an empty final KV chunk"
            if enabled
            else "empty final KV chunk support unconfirmed"
        )
    elif setting in ("on", "off"):
        enabled = setting == "on"
        reason = "explicit override"
    else:
        raise ValueError(f"not a setting of {PREFILL_STEP_ENV}: {setting!r}")
    logger.info(
        "Prefill warm-up: %s (%s=%s, %s)",
        "full prefill ladder enabled" if enabled else "minimal single-request stand-in",
        PREFILL_STEP_ENV,
        setting,
        reason,
    )
    return enabled


def _default_repetition_penalty(facts: Mapping[str, Any]) -> float | None:
    """Return a non-neutral default repetition penalty from model facts, if any."""
    raw = facts.get("default_sampling_params_json")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, Mapping):
        return None
    return normalize_repetition_penalty(parsed.get("repetition_penalty"))


def warmup_inputs(
    server_args: Any,
    facts: Mapping[str, Any],
    *,
    pins_ranks: bool = True,
    prefill_step: str | bool = DEFAULT_PREFILL_STEP,
) -> WarmupInputs | None:
    """What the planner needs, off the server arguments and the advertised
    model facts (``is_generation``, ``max_context_length``, ``vocab_size``,
    ``default_sampling_params_json``):
    the running window (``--max-running-requests``, divided by
    ``attention_dp_width`` on pinned plans where each rank receives its own
    decode staircase, and kept whole when ``pins_ranks=False`` because the
    engine's load balancer spreads one unpinned batch across all ranks;
    unknown when the scheduler sizes it itself), the resolved step budget (the
    chunk size under chunked prefill, else the prefill budget, else the
    engine's default), the context, and on a prefill or decode side the
    engine's stand-in bootstrap host for the requests to carry (the prefill
    side, which runs prefill alone, runs the full prefill ladder when
    ``prefill_step`` resolves enabled and keeps to one small request per rank
    otherwise). ``None`` for a model that generates nothing and for the
    encoder-only role, which the engine runs on its own server; the language
    side of an encode-disaggregated deployment plans as a single engine (its
    warm-up requests carry no media). On a wire that carries the rank pin
    (``pins_ranks``: the Rust servicer's) the plan covers every scheduler
    rank: each request is pinned to its rank, where the servicer places it (on
    a prefill side by the stand-in room, whose residue is that rank), so under
    data parallelism every prefill shape reaches every rank before the Router
    sends anything. On the Python servicer's wire, which forwards no pin, the
    plan is one rank's, placed by the engine's own load balancing, and under
    data parallelism a WARNING line says so."""
    if not facts.get("is_generation", True):
        return None
    resolve_server_args(server_args)
    raw_args = EngineConfigView(server_args).server_args
    args = EngineConfigView(resolved_server_args(server_args)).server_args
    if args.encoder_only:
        return None
    lone_leg_bootstrap = None
    if args.disaggregation_mode != "null":
        # The engine's own warm-up convention for a disaggregation role: a
        # request bound for this host is a transfer to nobody on either side.
        from smg_grpc_servicer.sglang.compat import get_disaggregation_types

        _, FAKE_BOOTSTRAP_HOST = get_disaggregation_types()

        lone_leg_bootstrap = FAKE_BOOTSTRAP_HOST
    ranks = args.scheduler_count
    if ranks > 1 and not pins_ranks:
        logger.warning(
            "The engine runs %d scheduler ranks and this servicer's warm-up requests carry no "
            "rank pin, so the engine's own load balancing places each: each prefill shape of the "
            "planned warm-up reaches one rank; the other ranks pay its first-time cost at their "
            "first request of that shape",
            ranks,
        )
        ranks = 1
    # Read resolved chunked_prefill_size / max_prefill_tokens so GPU-memory
    # defaults and attention-DP per-rank splits match the scheduler's budget.
    step = args.chunked_prefill_size or args.max_prefill_tokens or DEFAULT_STEP_TOKENS
    # Under attention DP, SGLang splits --max-running-requests across the
    # resolved attention-DP width so each rank holds max_running_requests // width
    # slots (ServerArgsSection.attention_dp_width). Pinned plans (pins_ranks=True)
    # run a full decode staircase on every rank, so each rank uses its share;
    # unpinned plans (pins_ranks=False) collapse to one batch that the engine's
    # DP load balancer spreads across all ranks, so they keep the full flag.
    if raw_args.max_running_requests and pins_ranks:
        window = max(1, raw_args.max_running_requests // args.attention_dp_width)
    else:
        window = raw_args.max_running_requests or 0
    prefill_only = args.disaggregation_mode == "prefill"
    return WarmupInputs(
        max_num_seqs=window,
        max_num_batched_tokens=step,
        max_model_len=args.context_length or int(facts.get("max_context_length") or 0),
        vocab_size=int(facts.get("vocab_size") or 0),
        context_reserve_tokens=CONTEXT_RESERVE_TOKENS,
        source="window and step from the server arguments (the engine's default step when unset)",
        data_parallel_size=ranks,
        lone_leg_bootstrap=lone_leg_bootstrap,
        # The prefill side never decodes: its decode steps are its peer's.
        prefill_only=prefill_only,
        prefill_only_step=prefill_only and resolve_prefill_step(prefill_step),
        prefill_batch_warmup=True,
        logprob_warmup=True,
        repetition_penalty=_default_repetition_penalty(facts),
    )


@dataclasses.dataclass(frozen=True)
class MediaWarmup:
    """What the media request carries: the prompt the model's own chat
    template renders around one image item, its token ids, and the image as a
    data URL."""

    prompt: str
    input_ids: tuple[int, ...]
    image_url: str


def _render(tokenizer: Any, with_image: bool) -> str:
    content = ([{"type": "image"}] if with_image else []) + [
        {"type": "text", "text": WARMUP_IMAGE_QUESTION}
    ]
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )


def media_warmup(
    tokenizer_dir: str | None,
    *,
    trust_remote_code: bool = False,
    load_tokenizer: Callable[[str], Any] | None = None,
    log: logging.Logger = logger,
) -> MediaWarmup | None:
    """The media request's material, or ``None`` with the reason logged.
    Two expected omissions are INFO lines: no tokenizer directory to render
    the prompt from, or a chat template that renders no image placeholder
    (the request would carry text alone). A render that raises (a tokenizer that
    does not load, a template that fails, a tokenization error) is a WARNING
    with its traceback. The prompt is what the template renders around one
    image item and :data:`WARMUP_IMAGE_QUESTION`, unexpanded, as a client
    sends it to a language-side worker; the ids are its tokens."""
    if not tokenizer_dir:
        log.info(
            "Planned warm-up: no image request (no tokenizer directory to render the prompt from)"
        )
        return None
    try:
        if load_tokenizer is None:
            from transformers import AutoTokenizer

            def load_tokenizer(directory: str) -> Any:
                return AutoTokenizer.from_pretrained(directory, trust_remote_code=trust_remote_code)

        tokenizer = load_tokenizer(tokenizer_dir)
        with_image = _render(tokenizer, with_image=True)
        without_image = _render(tokenizer, with_image=False)
        if with_image == without_image:
            log.info(
                "Planned warm-up: no image request (the chat template renders no image placeholder)"
            )
            return None
        input_ids = tuple(
            int(t) for t in tokenizer(with_image, add_special_tokens=False)["input_ids"]
        )
    except Exception as error:  # noqa: BLE001 -- the image request is an optimisation; the fault is logged
        # Unlike the two expected omissions above, a render that raises is a
        # fault worth a look (a tokenizer that does not load, a template that
        # fails, a tokenization error): a WARNING with its traceback.
        log.warning(
            "Planned warm-up: no image request (the prompt could not be rendered: %s)",
            error,
            exc_info=error,
        )
        return None
    return MediaWarmup(
        prompt=with_image,
        input_ids=input_ids,
        image_url=f"data:image/png;base64,{WARMUP_IMAGE_PNG_BASE64}",
    )


class GrpcWire:
    """The warm-up's requests over the servicer's own port, as a client sends
    them: tokenized input and the request's sampling, the stop ignored, so a
    request produces exactly the output it asked for; the media request with
    its image reference and the prompt rendered around it (``media``)."""

    def __init__(self, target: str, channel: Any = None, media: MediaWarmup | None = None) -> None:
        import grpc
        from smg_grpc_proto import sglang_scheduler_pb2_grpc

        self._media = media
        self._owns_channel = channel is None
        self._channel = channel or grpc.insecure_channel(
            target,
            options=[
                ("grpc.max_send_message_length", _MAX_MESSAGE_BYTES),
                ("grpc.max_receive_message_length", _MAX_MESSAGE_BYTES),
            ],
        )
        self._stub = sglang_scheduler_pb2_grpc.SglangSchedulerStub(self._channel)

    def generate(self, request: WarmupRequest, timeout: float) -> None:
        import grpc
        from smg_grpc_proto import sglang_scheduler_pb2

        if request.media:
            if self._media is None:
                raise RuntimeError("the plan's media request has nothing to send on this wire")
            tokenized = sglang_scheduler_pb2.TokenizedInput(
                input_ids=list(self._media.input_ids), original_text=self._media.prompt
            )
        else:
            tokenized = sglang_scheduler_pb2.TokenizedInput(
                input_ids=list(request.token_ids), original_text="warm-up"
            )
        sampling = request.sampling
        greedy = sampling.temperature == 0.0
        message = sglang_scheduler_pb2.GenerateRequest(
            request_id=request.request_id,
            tokenized=tokenized,
            # The proto's scalar defaults are not valid sampling values for
            # the engine; every setting is spelled out.
            sampling_params=sglang_scheduler_pb2.SamplingParams(
                temperature=sampling.temperature,
                top_p=sampling.top_p,
                top_k=1 if greedy else sampling.top_k or -1,
                repetition_penalty=_wire_repetition_penalty(request.repetition_penalty),
                n=1,
                max_new_tokens=request.max_tokens,
                ignore_eos=True,
            ),
            stream=False,
        )
        if request.data_parallel_rank is not None:
            message.data_parallel_rank = request.data_parallel_rank
        if request.return_logprob:
            # Start at 0 so SGLang enters input-logprob normalizer processing
            # (warming its row logsumexp kernel and eager logprob tail).
            message.return_logprob = True
            message.logprob_start_len = 0
        if request.lone_leg_bootstrap is not None:
            # As the engine's own warm-up sends it in disaggregation mode: the
            # stand-in host and a room, which is the request's rank (0 on one
            # rank, as the engine sends it): a prefill side places a
            # disaggregated request on the rank of its room's residue, so the
            # request runs on the rank the plan pinned it to.
            message.disaggregated_params.CopyFrom(
                sglang_scheduler_pb2.DisaggregatedParams(
                    bootstrap_host=request.lone_leg_bootstrap,
                    bootstrap_room=request.data_parallel_rank or 0,
                )
            )
        if request.media:
            # As a client names an image to a language-side worker: the
            # reference alone, the prompt unexpanded; the encoders do the rest.
            message.mm_inputs.CopyFrom(
                sglang_scheduler_pb2.MultimodalInputs(
                    image_urls=[self._media.image_url], modalities=["image"]
                )
            )
        last = None
        try:
            for frame in self._stub.Generate(message, timeout=timeout):
                last = frame
        except grpc.RpcError as error:
            if refusal := refused(error):
                # The servicer answered the refusal as the status its code
                # means: a failed request, not a covered step; whether it is
                # a step toward the stop is UnservedRequest's rule.
                raise refusal from error
            raise
        if last is None or not last.HasField("complete"):
            raise RuntimeError("the request ended without a complete frame")
        if error := unserved(last.complete.finish_reason, len(last.complete.output_ids)):
            # The engine ended the request without serving it (an abort at
            # admission arrives as a completion with no token): a failed
            # request, not a covered step.
            raise error

    def flush_cache(self) -> bool:
        from smg_grpc_proto.generated import common_pb2

        request = common_pb2.FlushCacheRequest(timeout_s=FLUSH_IDLE_WAIT_SECS)
        response = self._stub.FlushCache(request, timeout=60)
        success = bool(getattr(response, "success", True))
        if not success and (message := str(getattr(response, "message", "") or "")):
            # The servicer answered the refusal with its reason: raised, the
            # warm-up's end line carries the words as it does for a raised status.
            raise RuntimeError(message)
        return success

    def close(self) -> None:
        if self._owns_channel:
            self._channel.close()


def warmup_wire(target: str, channel: Any = None, media: MediaWarmup | None = None) -> GrpcWire:
    """The wire to the servicer at ``target`` (a loopback ``host:port``), or
    over a ``channel`` the caller already holds and closes; ``media`` is what
    the plan's media request sends, when the plan has one."""
    return GrpcWire(target, channel, media)
