"""TokenSpeed gRPC servicer.

Implements ``tokenspeed.grpc.scheduler.TokenSpeedScheduler`` on top of
:class:`tokenspeed.runtime.engine.async_llm.AsyncLLM`. The proto field set
is intentionally minimal — generative LLM serving, precomputed multimodal,
KV-cache-event streaming for cache-aware routing, and tokenizer-bundle
streaming (GetTokenizer) for remote tokenizer construction; no Embed /
PD-disaggregated / LoRA / hidden states / classifier outputs.
"""

from __future__ import annotations

import asyncio
import dataclasses
import enum
import functools
import json
import logging
import math
import os
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import grpc
import numpy as np
import torch
from google.protobuf.struct_pb2 import Struct
from google.protobuf.timestamp_pb2 import Timestamp
from smg_grpc_proto import tokenspeed_scheduler_pb2_grpc
from smg_grpc_proto.generated import common_pb2, tokenspeed_scheduler_pb2
from tokenspeed.runtime.multimodal.inputs import (
    Modality,
    MultimodalDataItem,
    MultimodalInputs,
)
from tokenspeed.runtime.multimodal.shm_transport import ShmTensorHandle

from smg_grpc_servicer import mm_shm
from smg_grpc_servicer.engine_status import grpc_code_for_http_status
from smg_grpc_servicer.health_probe import await_probe
from smg_grpc_servicer.load_record import (
    LoadSource,
    SnapshotLoadSource,
    dp_rank_mask,
    stamp_dp_ranks,
    stream_load_records,
)
from smg_grpc_servicer.mm_rdma import RdmaPixelPuller
from smg_grpc_servicer.redact import redact_secrets
from smg_grpc_servicer.tokenizer_bundle import tokenizer_bundle, tokenizer_chunks
from smg_grpc_servicer.tokenspeed.config_view import EngineConfigView, advertise_running_window
from smg_grpc_servicer.tokenspeed.health_servicer import TokenSpeedHealthServicer
from smg_grpc_servicer.tokenspeed.kv_events import (
    dp_rank_count,
    resolve_kv_events_config,
    subscribe_kv_events,
)
from smg_grpc_servicer.tokenspeed.loads import (
    convert_load_to_protobuf,
    convert_snapshot_to_protobuf,
    load_record,
    load_record_lookup,
    running_window,
)

from ..constrained_decoding import (
    grammar_backend_entry,
    grammar_start_labels,
    structural_tag_vocabulary_entry,
    tokenspeed_constrained_decoding_start,
    tokenspeed_grammar_backend,
)
from ..pd_pairing import pairing_protocol_from_env

if TYPE_CHECKING:
    # Type-only — keeps these out of the cold-path graph when the servicer is
    # imported by tooling that stubs the engine surface.
    from tokenspeed.runtime.engine.async_llm import AsyncLLM
    from tokenspeed.runtime.utils.server_args import ServerArgs

logger = logging.getLogger(__name__)

HEALTH_CHECK_TIMEOUT = int(os.getenv("TOKENSPEED_HEALTH_CHECK_TIMEOUT", "20"))
# GetServerInfo's pause query must stay well under the gateway's 10 s metadata
# step: a silent scheduler costs the `is_paused` field, not the registration.
PAUSE_PROBE_TIMEOUT = float(os.getenv("TOKENSPEED_PAUSE_PROBE_TIMEOUT", "2"))
# Profile round-trips include trace serialization, which can take minutes.
PROFILE_TIMEOUT = 600.0
# The engine refuses a flush while any request still pins cached blocks, and
# it retires a finished request a scheduler round after its last token was
# streamed: a flush issued right after a completion returns lands in that gap.
# FlushCache repeats the non-mutating attempt this often, for at least this
# long, before it reports the refusal.
FLUSH_RETRY_INTERVAL_S = 0.05
FLUSH_RETIRE_GRACE_S = 2.0
# The bound of the whole FlushCache RPC, attempts included: the scheduler's
# round-trip floor, or the request's own wait plus a margin; the gateway's
# client deadline is sized on it.
FLUSH_SCHEDULER_TIMEOUT_S = 30.0
FLUSH_SCHEDULER_MARGIN_S = 10.0
LOG_MM_TENSOR_DATA = os.getenv("TOKENSPEED_LOG_MM_TENSOR_DATA", "").lower() in (
    "1",
    "true",
    "yes",
)
LOG_MM_TIMING = os.getenv("TOKENSPEED_LOG_MM_TIMING", "").lower() in (
    "1",
    "true",
    "yes",
)


def _lazy_generate_req_input():
    """Late import for ``tokenspeed.runtime.engine.io_struct.GenerateReqInput``.

    Kept lazy so the top of this module loads in test environments that stub
    the TokenSpeed engine surface (unit tests don't need a fully-working
    TokenSpeed install to exercise proto ↔ request-input conversion).
    """
    from tokenspeed.runtime.engine.io_struct import GenerateReqInput

    return GenerateReqInput


@functools.cache
def _engine_supports_dp_rank_pin() -> bool:
    """Capability probe: can this engine honor an attention-DP hard pin?

    Gates both handshake sides — the ``dp_size`` label (GetServerInfo) and
    the proto pin forwarding (Generate). Requires the engine request schema
    AND the installed proto stubs to carry the field.
    """
    try:
        engine_has_field = any(
            f.name == "data_parallel_rank" for f in dataclasses.fields(_lazy_generate_req_input())
        )
    except Exception as exc:  # noqa: BLE001 — stubbed engine surface in tests.
        logger.warning("dp-rank-pin capability probe failed; dp affinity disabled: %s", exc)
        return False
    # The installed smg-grpc-proto stubs must also carry the field: a stale
    # wheel would make HasField() raise ValueError on EVERY Generate call.
    stub_has_field = (
        "data_parallel_rank" in tokenspeed_scheduler_pb2.GenerateRequest.DESCRIPTOR.fields_by_name
    )
    if engine_has_field and not stub_has_field:
        logger.warning(
            "engine supports data_parallel_rank but the installed "
            "smg-grpc-proto stubs predate it; dp affinity disabled — "
            "upgrade smg-grpc-proto."
        )
    return engine_has_field and stub_has_field


def _finish_reason_to_dict(reason: Any) -> dict | None:
    """Normalise a TokenSpeed finish reason into a dict.

    TokenSpeed emits ``BaseFinishReason``-style objects (or an already-
    normalised dict) in ``meta_info["finish_reason"]``; downstream code
    expects a dict with at minimum ``{"type": ...}`` and optionally
    ``{"matched": int|str}``. ``None`` means "still running".

    We duck-type on ``to_json()`` so the servicer module loads without
    pulling in TokenSpeed's full request-processing graph. Unknown shapes
    raise ``TypeError`` rather than silently flipping ``length`` / ``abort``
    to ``stop`` — the caller maps that to ``StatusCode.INTERNAL``.
    """
    if reason is None or isinstance(reason, dict):
        return reason
    to_json = getattr(reason, "to_json", None)
    if callable(to_json):
        result = to_json()
        if isinstance(result, dict):
            return result
        raise TypeError(
            f"finish_reason {type(reason).__name__!r}.to_json() returned "
            f"{type(result).__name__!r}; expected dict with at least 'type'."
        )
    raise TypeError(
        f"Unknown finish_reason shape {type(reason).__name__!r}; expected "
        f"a dict or an object with a to_json() method."
    )


class TokenSpeedSchedulerServicer(tokenspeed_scheduler_pb2_grpc.TokenSpeedSchedulerServicer):
    """gRPC servicer exposing TokenSpeed's AsyncLLM over the dedicated TokenSpeed proto."""

    def __init__(
        self,
        async_llm: AsyncLLM,
        server_args: ServerArgs,
        scheduler_info: dict,
        health_servicer: TokenSpeedHealthServicer | None = None,
    ):
        self.async_llm = async_llm
        self.server_args = server_args
        self.scheduler_info = scheduler_info
        self.health_servicer = health_servicer
        self.start_time = time.time()

        # Resolved ZMQ KV-events endpoint, or None when the worker was not
        # launched with --kv-events-config (SubscribeKvEvents → UNIMPLEMENTED).
        self._kv_events_config = resolve_kv_events_config(server_args)
        self._rdma_pixel_puller = RdmaPixelPuller(
            agent_name=(
                f"smg-scheduler-{getattr(server_args, 'host', 'unknown')}-"
                f"{getattr(server_args, 'port', 'unknown')}"
            ),
            log_prefix="TokenSpeed RDMA",
        )

        # Drive AsyncLLM's output-dispatch loop. This is idempotent — the
        # first caller creates the handle loop; subsequent callers (including
        # the HealthCheck RPC) are no-ops thanks to ``no_create_loop``.
        self.async_llm.auto_create_handle_loop()

        logger.info("TokenSpeedSchedulerServicer initialized")

    # ------------------------------------------------------------------
    # Generate (server-streaming)
    # ------------------------------------------------------------------

    @functools.cached_property
    def _config(self) -> EngineConfigView:
        """The launcher's server args and the engine's model config, read once:
        the load record reads them on every KV-event batch. One field of the
        args does change for the servicer's life, ``weight_version`` (an RL
        weight update writes the new version back onto the args), so
        ``GetModelInfo`` reads it live through a fresh view, not from here."""
        return EngineConfigView(self.server_args, getattr(self.async_llm, "model_config", None))

    @functools.cached_property
    def _engine_config(self) -> EngineConfigView:
        """The engine's own copy of the server args (the knobs it resolved:
        the page size, the token budget), read once."""
        return EngineConfigView(self.async_llm.server_args)

    async def Generate(
        self,
        request: tokenspeed_scheduler_pb2.GenerateRequest,
        context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[tokenspeed_scheduler_pb2.GenerateResponse]:
        rid = request.request_id
        logger.info("Generate request %s (stream=%s)", rid, request.stream)

        try:
            build_started = time.perf_counter()
            req_obj = self._build_generate_req(request)
            if LOG_MM_TIMING:
                has_mm = getattr(req_obj, "precomputed_multimodal_inputs", None) is not None
                logger.info(
                    "mm_timing generate_build_ms rid=%s elapsed=%.3f has_mm=%s",
                    rid,
                    (time.perf_counter() - build_started) * 1000,
                    has_mm,
                )
        except ValueError as e:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
            return
        except Exception as e:  # noqa: BLE001
            logger.exception("Failed to build generate request for %s", rid)
            await context.abort(grpc.StatusCode.INTERNAL, str(e))
            return

        # n>1 emits a *list* of final dicts (non-streaming) or per-choice
        # streamed dicts tagged with ``index`` — both handled below.
        expanded_rid = getattr(req_obj, "rid", None)
        # The stream closes once every requested choice has its Complete: the
        # engine's iterator may stay open briefly after its final output, and a
        # client must not wait on transport EOF for a response that is whole.
        expected_choices = len(expanded_rid) if isinstance(expanded_rid, list) else 1
        completed_indices: set[int] = set()
        if os.environ.get("SMG_CACHE_TRACE") == "1":
            logger.info(
                "cache_request_mapping %s",
                json.dumps(
                    {
                        "schema": 1,
                        "parent_id": rid,
                        "child_ids": expanded_rid
                        if isinstance(expanded_rid, list)
                        else [expanded_rid],
                    }
                ),
            )

        # Threaded through the response builders so the matched stop token
        # stays in ``output_ids`` when the client asked to keep it.
        no_stop_trim = bool(request.sampling_params.no_stop_trim)

        aborted = False
        # Held so the finally can close it: a return at semantic completion
        # leaves the engine's iterator suspended at its final yield, and the
        # close releases what it holds there now, not in asyncio's generator
        # finalizer later.
        engine_outputs = self.async_llm.generate_request(req_obj)
        # Choices that have sent a Chunk; only their empty terminal delta is skipped.
        indices_with_chunks: set[int] = set()
        try:
            engine_started = time.perf_counter()
            first_output = True
            async for output in engine_outputs:
                if LOG_MM_TIMING and first_output:
                    first_output = False
                    logger.info(
                        "mm_timing generate_first_output_ms rid=%s elapsed=%.3f",
                        rid,
                        (time.perf_counter() - engine_started) * 1000,
                    )
                # Non-streaming n>1 emits a list of final dicts in one yield.
                # Pre-scan for aborts so we don't yield partial successes
                # before raising on a later aborted choice.
                if isinstance(output, list):
                    item_reasons = [
                        _finish_reason_to_dict(item.get("meta_info", {}).get("finish_reason"))
                        for item in output
                    ]
                    for r in item_reasons:
                        if r and r.get("type") == "abort":
                            code = _abort_status_code(r)
                            await context.abort(code, r.get("message") or "aborted")
                            return
                    for idx, (item, item_reason) in enumerate(zip(output, item_reasons)):
                        ci = int(item.get("index", idx))
                        yield self._complete_response(
                            rid, item, item_reason, ci, no_stop_trim=no_stop_trim
                        )
                    return

                meta = output.get("meta_info", {})
                reason_dict = _finish_reason_to_dict(meta.get("finish_reason"))
                is_finished = reason_dict is not None

                if reason_dict is not None and reason_dict.get("type") == "abort":
                    code = _abort_status_code(reason_dict)
                    await context.abort(code, reason_dict.get("message") or "aborted")
                    return

                choice_index = int(output.get("index", 0))

                if request.stream:
                    chunk_response = self._chunk_response(
                        rid, output, reason_dict, choice_index, no_stop_trim=no_stop_trim
                    )
                    # A matched stop token may be the whole final engine delta;
                    # trimmed, it leaves no client-visible payload, and an empty
                    # Chunk before Complete would hold a streaming client at the
                    # terminal boundary. A choice's first output goes out even
                    # when empty: the gateway opens the choice (its role delta,
                    # its first-token time) on the first Chunk, and a Complete
                    # alone opens nothing.
                    if chunk_response.chunk.token_ids or choice_index not in indices_with_chunks:
                        indices_with_chunks.add(choice_index)
                        yield chunk_response
                    if is_finished:
                        yield self._complete_response(
                            rid, output, reason_dict, choice_index, no_stop_trim=no_stop_trim
                        )
                elif is_finished:
                    yield self._complete_response(
                        rid, output, reason_dict, choice_index, no_stop_trim=no_stop_trim
                    )

                if is_finished:
                    completed_indices.add(choice_index)
                    if len(completed_indices) == expected_choices:
                        return

        except ValueError as e:
            logger.warning("Generate invalid request %s: %s", rid, e)
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
        except asyncio.CancelledError:
            # Client disconnected — sweep every scheduler-side rid we minted
            # (including the per-choice ``{rid}-n{i}`` children n>1 creates)
            # so abandoned requests don't keep consuming GPU work.
            aborted = True
            if isinstance(expanded_rid, list):
                for r in expanded_rid:
                    self.async_llm.abort_request(r)
            else:
                self.async_llm.abort_request(rid)
            raise
        except grpc.aio.AbortError:
            raise
        except Exception as e:
            logger.exception("Generate failed for request %s", rid)
            await context.abort(grpc.StatusCode.INTERNAL, str(e))
        finally:
            # The engine's iterator first: closing it runs the engine's own
            # exit (the model-update reader lock it holds across yields) now
            # rather than in asyncio's generator finalizer. Its per-request
            # cleanup is not part of that close, so the check below is still
            # what aborts an abandoned request.
            await engine_outputs.aclose()
            # Defensive cleanup — the scheduler owns rid_to_state, but if the
            # stream was torn down before finish we need to notify it. When
            # n>1 we expanded rid to a list of per-choice ids, so walk them.
            if not aborted:
                rids_to_check = (
                    list(expanded_rid)
                    if isinstance(expanded_rid, list)
                    else ([expanded_rid] if isinstance(expanded_rid, str) else [])
                )
                for r in rids_to_check:
                    state = self.async_llm.rid_to_state.get(r)
                    if state is not None and not getattr(state, "finished", False):
                        self.async_llm.abort_request(r)

    # ------------------------------------------------------------------
    # HealthCheck (unary)
    # ------------------------------------------------------------------

    async def HealthCheck(
        self,
        request: tokenspeed_scheduler_pb2.HealthCheckRequest,
        context: grpc.aio.ServicerContext,
    ) -> tokenspeed_scheduler_pb2.HealthCheckResponse:
        """Deep health probe — sends a 1-token generation to the scheduler.

        The wait is :func:`await_probe`'s: any scheduler push after the probe
        started, or the probe's own output, counts as alive within
        ``HEALTH_CHECK_TIMEOUT``; a probe the engine refuses at the request
        (its stream raises, or ends without an output) is unhealthy at once.
        ``log_metrics=False`` so health checks don't skew Prometheus counters.
        """
        rid = f"HEALTH_CHECK_{time.time()}"

        if self.async_llm.gracefully_exit:
            return tokenspeed_scheduler_pb2.HealthCheckResponse(
                healthy=False, message="Server is shutting down"
            )

        # Disaggregation workers (prefill/decode/encode) can't serve a standalone
        # 1-token generate: a prefill/decode request needs a P->D bootstrap_room
        # to pair with its peer, and the decode scheduler raises (no peer) on a
        # bootstrap-less probe. So skip the deep probe and report shallow liveness
        # for any disaggregated role; the deep generate probe is meaningful only
        # for aggregated (null) workers.
        if self._config.server_args.disaggregation_mode != "null":
            return tokenspeed_scheduler_pb2.HealthCheckResponse(
                healthy=True,
                message="Health check passed (disaggregation worker; shallow probe)",
            )

        GenerateReqInput = _lazy_generate_req_input()
        probe = GenerateReqInput(
            input_ids=[0],
            sampling_params={"max_new_tokens": 1, "temperature": 0.0},
            log_metrics=False,
        )
        probe.rid = rid

        started = time.time()

        async def _drive_probe() -> bool:
            # Held so the finally can close it, as Generate holds its own: the
            # return at the first output leaves the engine's iterator suspended
            # at that yield, and the close runs the engine's exit now, in the
            # probe's own task, not in asyncio's generator finalizer later.
            engine_outputs = self.async_llm.generate_request(probe)
            try:
                async for _ in engine_outputs:
                    return True
            except Exception as e:  # noqa: BLE001 — the probe is best-effort.
                logger.warning("Health probe failed: %s", e)
                return False
            finally:
                # Best-effort like the probe itself: an error the engine's exit
                # raises is logged, not raised over the probe's verdict (an
                # exception out of a finally would replace the return).
                try:
                    await engine_outputs.aclose()
                except Exception as e:  # noqa: BLE001 — the probe is best-effort.
                    logger.warning("Health probe close failed: %s", e)
            return False

        task = asyncio.create_task(_drive_probe())
        try:
            verdict = await await_probe(
                task,
                started=started,
                last_receive=lambda: self.async_llm.last_receive_tstamp,
                timeout=HEALTH_CHECK_TIMEOUT,
            )
            if verdict is not None:
                return tokenspeed_scheduler_pb2.HealthCheckResponse(
                    healthy=verdict,
                    message="Health check passed" if verdict else "Scheduler returned no output",
                )
        finally:
            if not task.done():
                task.cancel()
            # Best-effort cleanup: the probe rid shouldn't linger.
            self.async_llm.abort_request(rid)

        return tokenspeed_scheduler_pb2.HealthCheckResponse(
            healthy=False,
            message=f"Health check timeout after {HEALTH_CHECK_TIMEOUT}s",
        )

    # ------------------------------------------------------------------
    # Abort (unary)
    # ------------------------------------------------------------------

    async def Abort(
        self,
        request: tokenspeed_scheduler_pb2.AbortRequest,
        _context: grpc.aio.ServicerContext,
    ) -> tokenspeed_scheduler_pb2.AbortResponse:
        """Abort the request + any per-choice expansions from n>1.

        Generate rewrites ``n>1`` requests into a list of rids
        ``[{request_id}-n0, {request_id}-n1, ...]`` so TokenSpeed's batch
        path sees unique rids. Aborting only the original ``request_id``
        would leave those children running — we sweep them all.
        """
        rid = request.request_id
        logger.info("Abort request %s", rid)
        state_map = self.async_llm.rid_to_state

        # Anchored regex avoids matching unrelated rids like "{rid}-name".
        child_pattern = re.compile(rf"^{re.escape(rid)}-n\d+$")
        targets = [r for r in state_map if r == rid or child_pattern.match(r)]

        try:
            for r in targets:
                self.async_llm.abort_request(r)
            known = bool(targets)
            return tokenspeed_scheduler_pb2.AbortResponse(
                success=known,
                message=(
                    f"Aborted {len(targets)} request(s) for {rid}"
                    if known
                    else f"Request {rid} not found"
                ),
            )
        except Exception as e:
            logger.exception("Abort failed for %s", rid)
            return tokenspeed_scheduler_pb2.AbortResponse(success=False, message=str(e))

    # ------------------------------------------------------------------
    # GetModelInfo (unary)
    # ------------------------------------------------------------------

    async def GetModelInfo(
        self,
        _request: tokenspeed_scheduler_pb2.GetModelInfoRequest,
        _context: grpc.aio.ServicerContext,
    ) -> tokenspeed_scheduler_pb2.GetModelInfoResponse:
        model_config = self.async_llm.model_config
        args, model = self._config.server_args, self._config.model

        max_req_input_len = self.scheduler_info.get("max_req_input_len") or (
            self.async_llm.max_req_input_len or 0
        )
        supported_modalities = self._static_supported_modalities(model_config, model.hf_config)
        supports_vision = any(
            modality in (common_pb2.IMAGE, common_pb2.VIDEO) for modality in supported_modalities
        )
        supports_multimodal = bool(supported_modalities)

        response_kwargs = dict(
            model_path=args.model,
            tokenizer_path=args.tokenizer,
            default_sampling_params_json=args.preferred_sampling_params or "",
            # Live, not from the cached view: an RL weight update rewrites it.
            weight_version=EngineConfigView(self.server_args).server_args.weight_version,
            served_model_name=(args.served_model_name or args.model),
            max_context_length=int(self.async_llm.context_len),
            vocab_size=model.vocab_size,
            model_type=model.model_type,
            architectures=model.architectures,
            eos_token_ids=model.eos_token_ids,
            pad_token_id=model.pad_token_id,
            bos_token_id=model.bos_token_id,
            max_req_input_len=int(max_req_input_len),
            supports_vision=supports_vision,
        )
        fields = tokenspeed_scheduler_pb2.GetModelInfoResponse.DESCRIPTOR.fields_by_name
        if "supports_multimodal" in fields:
            response_kwargs["supports_multimodal"] = supports_multimodal
        if "supported_modalities" in fields:
            response_kwargs["supported_modalities"] = supported_modalities
        dtype = self._torch_dtype_to_proto(model.dtype)
        if "model_dtype" in fields:
            response_kwargs["model_dtype"] = dtype
        if "multimodal_encoder_dtype" in fields:
            response_kwargs["multimodal_encoder_dtype"] = dtype
        return tokenspeed_scheduler_pb2.GetModelInfoResponse(**response_kwargs)

    @staticmethod
    def _static_supported_modalities(model_config, hf_config) -> list[int]:
        """Return modalities backed by towers present in the static model config."""

        if getattr(model_config, "is_multimodal_active", None) is False:
            return []

        def config_value(config, name: str, default=None):
            if isinstance(config, dict):
                return config.get(name, default)
            return getattr(config, name, default)

        image_modality = common_pb2.IMAGE
        audio_modality = common_pb2.AUDIO
        video_modality = common_pb2.VIDEO
        model_type = config_value(hf_config, "model_type", "") if hf_config is not None else ""
        is_inkling = model_type == "inkling_mm_model"

        if is_inkling:
            supported = []
            vision_config = config_value(hf_config, "vision_config")
            if config_value(vision_config, "decoder_dmodel") is not None:
                supported.append(image_modality)
            audio_config = config_value(hf_config, "audio_config")
            if config_value(audio_config, "decoder_dmodel") is not None:
                supported.append(audio_modality)
            return supported

        thinker_config = config_value(hf_config, "thinker_config")
        if model_type == "qwen3_asr":
            audio_config = config_value(thinker_config, "audio_config")
            return [audio_modality] if audio_config is not None else []

        if model_type.startswith("qwen3_omni"):
            supported = []
            if config_value(thinker_config, "vision_config") is not None:
                supported.append(image_modality)
            if config_value(thinker_config, "audio_config") is not None:
                supported.append(audio_modality)
            if config_value(thinker_config, "video_token_id") is not None:
                supported.append(video_modality)
            return supported

        supported = []
        if bool(getattr(model_config, "is_multimodal", False)):
            supported.append(image_modality)
            if hf_config is not None and config_value(hf_config, "video_token_id") is not None:
                supported.append(video_modality)
        # A checkpoint that declares a waveform tower in its own config
        # (`audio_config` with an `audio_token_id`) takes audio whether or not
        # the engine's architecture list names it an audio model.
        declares_audio_tower = (
            hf_config is not None
            and config_value(hf_config, "audio_config") is not None
            and config_value(hf_config, "audio_token_id") is not None
        )
        if (
            bool(getattr(model_config, "is_audio_model", False)) or declares_audio_tower
        ) and config_value(hf_config, "audio_token_id") is not None:
            supported.append(audio_modality)
        return supported

    # ------------------------------------------------------------------
    # GetServerInfo (unary)
    # ------------------------------------------------------------------

    async def GetServerInfo(
        self,
        _request: tokenspeed_scheduler_pb2.GetServerInfoRequest,
        _context: grpc.aio.ServicerContext,
    ) -> tokenspeed_scheduler_pb2.GetServerInfoResponse:
        # TokenSpeed's ``ServerArgs`` is a dataclass, but tests sometimes pass
        # a plain namespace. Fall back to ``__dict__`` so both shapes work.
        if dataclasses.is_dataclass(self.server_args) and not isinstance(self.server_args, type):
            server_args_dict = dataclasses.asdict(self.server_args)
        else:
            server_args_dict = dict(getattr(self.server_args, "__dict__", {}))
        # Advertise the attention-DP width ("dp_size" is the exact key the
        # gateway's label extraction reads) only when the engine can honor a
        # rank pin — the label doubles as the capability handshake.
        if _engine_supports_dp_rank_pin():
            dp_size = self._config.server_args.attention_dp_size
            # > 1 only: a width-1 pin has no placement to choose, yet an
            # explicit pin still changes engine-side scheduling. Dp-aware
            # gateways degrade a missing label to a plain worker, so
            # single-rank engines simply stay label-free.
            if dp_size is not None and dp_size > 1:
                server_args_dict["dp_size"] = dp_size
        advertise_running_window(server_args_dict, self._config.server_args)

        # The operator's PD pairing protocol rides with the server args, so
        # the gateway reads it as the worker's `pairing_protocol` label.
        pairing_protocol = pairing_protocol_from_env()
        if pairing_protocol:
            server_args_dict["pairing_protocol"] = pairing_protocol
        # The engine's reasoning parser and where it starts a grammar on a
        # thinking prompt (the first token: this engine has no reasoning gate
        # in front of a grammar), for the gateway to shape a forced tool
        # call's grammar by.
        server_args_dict.update(
            grammar_start_labels(self.server_args, tokenspeed_constrained_decoding_start())
        )
        # The grammar backend the scheduler runs, resolved, under the same key
        # the Rust servicer reads.
        grammar_backend = tokenspeed_grammar_backend(self.server_args)
        grammar_backend_entry(server_args_dict, grammar_backend)
        # The vocabulary of structural-tag nodes that backend takes, as the
        # Rust launcher reports it: the Router spells an older xgrammar's
        # structural tags in the older vocabulary.
        structural_tag_vocabulary_entry(server_args_dict, grammar_backend)

        # Control endpoint and capabilities for a fronting gateway (SMG reads
        # the `rl.*` keys straight into worker labels). Older engines have no
        # advertisement; they simply stay label-free.
        advertise = getattr(self.async_llm, "rl_advertisement", None)
        if callable(advertise):
            try:
                server_args_dict.update(advertise())
            except Exception:  # noqa: BLE001 — a failed probe must not break discovery
                logger.warning(
                    "rl_advertisement failed; serving without rl.* labels", exc_info=True
                )
        server_args_struct = Struct()
        server_args_struct.update(redact_secrets(_make_json_serializable(server_args_dict)))

        scheduler_info_struct = Struct()
        scheduler_info_struct.update(_make_json_serializable(dict(self.scheduler_info)))
        # Advertise this worker's /dev/shm namespace identity so the router can
        # verify a shared /dev/shm before using the SHM tensor transport, instead
        # of inferring locality from the worker URL.
        scheduler_info_struct["shm_namespace_id"] = _shm_namespace_id()

        uptime = time.time() - self.start_time
        start_timestamp = Timestamp()
        start_timestamp.FromSeconds(int(self.start_time))

        try:
            import tokenspeed  # local import: avoid module-load-time dependency

            version = getattr(tokenspeed, "__version__", "unknown")
        except Exception:  # noqa: BLE001 — fall back gracefully.
            version = "unknown"

        info = tokenspeed_scheduler_pb2.GetServerInfoResponse(
            server_args=server_args_struct,
            scheduler_info=scheduler_info_struct,
            active_requests=len(self.async_llm.rid_to_state),
            is_paused=await self._is_paused(),
            uptime_seconds=float(uptime),
            tokenspeed_version=version,
            start_time=start_timestamp,
            max_total_num_tokens=int(self.scheduler_info.get("max_total_num_tokens", 0)),
        )
        # The engine's declared constrained-decoding policy, a field of its own:
        # the gateway follows it per worker as the `constrained_decoding` label
        # (a grammar on every turn, or only when the request asks). An engine
        # that declares none, and a proto package predating the field, leave
        # it out.
        constrained_decoding = self._config.constrained_decoding
        if constrained_decoding and "constrained_decoding" in info.DESCRIPTOR.fields_by_name:
            info.constrained_decoding = constrained_decoding
        return info

    # The in-flight pause probe, kept across calls. TokenSpeed answers the query
    # through a queueing communicator that resets its result state only after a
    # normal completion: cancelling the await mid-wait (our deadline, or a gRPC
    # client giving up) leaves that state set and wedges every later query. So
    # the probe is never cancelled; a timed-out one keeps running and the next
    # call waits on it instead of queueing another behind it.
    _pause_probe: asyncio.Future | None = None

    async def _bounded_probe(self, slot: str, start: Callable[[], Awaitable[Any]]) -> Any:
        """Await an engine query with a deadline, without ever cancelling it."""
        probe = getattr(self, slot, None)
        if probe is None or probe.done():
            probe = asyncio.ensure_future(start())
            # A late failure on an orphaned probe is reported by the caller that
            # was waiting then; retrieve it so asyncio does not log it as lost.
            probe.add_done_callback(lambda f: f.cancelled() or f.exception())
            setattr(self, slot, probe)
        return await asyncio.wait_for(asyncio.shield(probe), timeout=PAUSE_PROBE_TIMEOUT)

    async def _is_paused(self) -> bool:
        """Live scheduler pause state; False when the engine cannot be asked.

        An EPD encode worker is never asked: its encode loop has no pause
        controller, so the query would take its scheduler down. The deadline
        is well under the gateway's 10 s metadata step, so a silent scheduler
        costs this one field, not the worker's registration.
        """
        if self._config.server_args.disaggregation_mode == "encode":
            return False
        query = getattr(self.async_llm, "is_scheduler_paused", None)
        if not callable(query):
            return False
        try:
            return bool(await self._bounded_probe("_pause_probe", query))
        # asyncio.TimeoutError is a separate exception on Python 3.10.
        except (TimeoutError, asyncio.TimeoutError):  # noqa: UP041
            logger.warning(
                "is_scheduler_paused did not answer within %ss; reporting not paused",
                PAUSE_PROBE_TIMEOUT,
            )
            return False
        except Exception:  # noqa: BLE001 — a failed probe must not break discovery
            logger.warning("is_scheduler_paused failed; reporting not paused", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # GetLoads (unary) — bridges to TokenSpeed's scheduler-side load metrics
    # ------------------------------------------------------------------

    async def GetLoads(
        self,
        request: tokenspeed_scheduler_pb2.GetLoadsRequest,
        context: grpc.aio.ServicerContext,
    ) -> tokenspeed_scheduler_pb2.GetLoadsResponse:
        """Return per-DP-rank scheduler load (optionally filtered to one rank).

        New engines maintain a complete, fresh replica of scheduler snapshots.
        Preserve its allocator capacity and active/resident page distinction;
        older engines return only request counts and resident pages.
        """
        # The EPD encode loop has no control-message dispatch: a GetLoadReqInput
        # forwarded over the scheduler channel is submitted to the encode worker
        # as if it were an encode request and kills the scheduler. Mirror the
        # shallow health probe above — answer with an empty, well-formed
        # response so a frontend polling loads on an encode worker reads "no
        # scheduler load" instead of crashing the engine. Prefill/decode loops
        # dispatch GetLoadReqInput correctly and keep reporting real loads.
        if self._config.server_args.disaggregation_mode == "encode":
            return tokenspeed_scheduler_pb2.GetLoadsResponse(
                timestamp=datetime.now(timezone.utc).isoformat(),
                version="tokenspeed",
                dp_rank_count=0,
                loads=[],
                aggregate=tokenspeed_scheduler_pb2.AggregateMetrics(
                    total_running_reqs=0,
                    total_waiting_reqs=0,
                    total_reqs=0,
                    avg_token_usage=0.0,
                ),
            )
        try:
            load_outputs = await asyncio.wait_for(
                self.async_llm.get_load(), timeout=HEALTH_CHECK_TIMEOUT
            )
            store = getattr(self.async_llm, "load_snapshot_store", None)
            snapshots = (
                {int(snapshot.dp_rank): snapshot for snapshot in store.fresh_snapshots()}
                if store is not None
                else None
            )
            # A snapshot can expire between projection and conversion. A
            # partial replica is unavailable load, never a zero-filled rank.
            if snapshots is not None and any(
                int(lo.dp_rank) not in snapshots for lo in load_outputs
            ):
                load_outputs = []
        # asyncio.TimeoutError is a separate exception on Python 3.10.
        except (TimeoutError, asyncio.TimeoutError):  # noqa: UP041
            await context.abort(
                grpc.StatusCode.DEADLINE_EXCEEDED,
                f"tokenspeed scheduler did not respond to GetLoad within {HEALTH_CHECK_TIMEOUT}s",
            )
            return
        except Exception as e:  # noqa: BLE001
            logger.exception("GetLoads failed")
            await context.abort(grpc.StatusCode.INTERNAL, str(e))
            return

        # Honor the optional ``dp_rank`` filter before any aggregation.
        if request.HasField("dp_rank"):
            wanted = int(request.dp_rank)
            load_outputs = [lo for lo in load_outputs if int(lo.dp_rank) == wanted]

        # Only legacy token pages have a page size. Native snapshots count
        # LCM allocator blocks, whose packing is independent of launch grain.
        page_size = self._engine_config.server_args.page_size
        if load_outputs and snapshots is None and page_size <= 0:
            await context.abort(grpc.StatusCode.UNAVAILABLE, "KV page geometry is unavailable")
            return
        max_total_num_tokens = self._max_total_num_tokens()
        max_running_requests = running_window(self.async_llm.server_args)

        scheduler_loads = [
            convert_snapshot_to_protobuf(
                snapshots[int(lo.dp_rank)],
                max_total_num_tokens=max_total_num_tokens,
                max_running_requests=max_running_requests,
            )
            if snapshots is not None
            else convert_load_to_protobuf(
                lo,
                page_size=page_size,
                max_total_num_tokens=max_total_num_tokens,
                max_running_requests=max_running_requests,
            )
            for lo in load_outputs
        ]
        token_usages = [load.token_usage for load in scheduler_loads]
        total_running = sum(load.num_running_reqs for load in scheduler_loads)
        total_waiting = sum(load.num_waiting_reqs for load in scheduler_loads)

        aggregate = tokenspeed_scheduler_pb2.AggregateMetrics(
            total_running_reqs=total_running,
            total_waiting_reqs=total_waiting,
            total_reqs=total_running + total_waiting,
            avg_token_usage=(sum(token_usages) / len(token_usages)) if token_usages else 0.0,
        )

        dp_rank_count = (
            1
            if request.HasField("dp_rank")
            else max(1, int(self._config.server_args.attention_dp_size or 1))
        )
        response = tokenspeed_scheduler_pb2.GetLoadsResponse(
            timestamp=datetime.now(timezone.utc).isoformat(),
            version="tokenspeed",
            dp_rank_count=dp_rank_count,
            loads=scheduler_loads,
            aggregate=aggregate,
        )
        if "dp_rank_count_verified" in response.DESCRIPTOR.fields_by_name:
            response.dp_rank_count_verified = True
        return response

    # ------------------------------------------------------------------
    # SubscribeKvEvents (server-streaming) — feeds the gateway's
    # cache-aware router the scheduler's actual KV-cache state.
    # ------------------------------------------------------------------

    def _max_total_num_tokens(self) -> int:
        # Fall back to ``server_args.max_total_num_tokens`` for SimpleNamespace test stubs.
        return int(
            (self.scheduler_info.get("max_total_num_tokens") if self.scheduler_info else None)
            or self._engine_config.server_args.max_total_num_tokens
        )

    def _load_snapshot(self) -> LoadSource:
        """Read fresh snapshots once and index by ``dp_rank`` for one heartbeat
        tick. An encode worker has no scheduler load, and an older engine
        without the replica would need a scheduler round trip per record: both
        push none and stay polled."""
        if self._config.server_args.disaggregation_mode == "encode":
            return lambda _dp_rank: None
        store = getattr(self.async_llm, "load_snapshot_store", None)
        if store is None:
            return lambda _dp_rank: None
        snapshots = list(store.fresh_snapshots())
        if not snapshots:
            return lambda _dp_rank: None
        return load_record_lookup(
            snapshots,
            max_total_num_tokens=self._max_total_num_tokens(),
            max_running_requests=running_window(self.async_llm.server_args),
            dp_rank_count=max(1, int(self._config.server_args.attention_dp_size or 1)),
        )

    def _load_record(self, dp_rank: int | None) -> common_pb2.EngineLoad | None:
        """The load record the KV-event stream carries for ``dp_rank`` on
        stamped batches and single-rank callers (heartbeat sweeps use
        :meth:`_load_snapshot`). A read that raises is the recorder's to
        report."""
        if self._config.server_args.disaggregation_mode == "encode":
            return None
        store = getattr(self.async_llm, "load_snapshot_store", None)
        if store is None:
            return None
        record = load_record(
            store.fresh_snapshots(),
            dp_rank,
            max_total_num_tokens=self._max_total_num_tokens(),
            max_running_requests=running_window(self.async_llm.server_args),
        )
        if record is not None:
            ranks = range(max(1, int(self._config.server_args.attention_dp_size or 1)))
            stamp_dp_ranks(record, ranks, dp_rank_mask(ranks))
        return record

    def _load_source(self) -> LoadSource:
        return SnapshotLoadSource(self._load_record, self._load_snapshot)

    async def SubscribeKvEvents(
        self,
        request: common_pb2.SubscribeKvEventsRequest,
        context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[common_pb2.KvEventBatch]:
        """Relay the scheduler's ZMQ KV cache events, every attention
        data-parallel rank's publisher, as one gRPC stream (see
        :mod:`smg_grpc_servicer.tokenspeed.kv_events` and
        :mod:`smg_grpc_servicer.kv_relay`), or stream load records alone when
        ``request.loads_only`` is set."""
        if request.loads_only:
            if EngineConfigView(self.server_args).server_args.disaggregation_mode == "encode":
                await context.abort(
                    grpc.StatusCode.UNIMPLEMENTED,
                    "Load records are unavailable on TokenSpeed encode workers",
                )
                return
            if getattr(self.async_llm, "load_snapshot_store", None) is None:
                await context.abort(
                    grpc.StatusCode.UNIMPLEMENTED,
                    "Load records require TokenSpeed's load_snapshot_store",
                )
                return
            async for batch in stream_load_records(
                self._load_source(),
                context,
                ranks=range(dp_rank_count(self.server_args)),
            ):
                yield batch
            return
        if self._kv_events_config is None:
            await context.abort(
                grpc.StatusCode.UNIMPLEMENTED,
                "KV cache events not enabled. Start TokenSpeed with "
                "--kv-events-config "
                '\'{"enable_kv_cache_events": true, "publisher": "zmq"}\'',
            )
            return  # defensive: context.abort() raises

        async for batch in subscribe_kv_events(
            self._kv_events_config,
            self.server_args,
            request.start_sequence_number,
            context,
            load_source=self._load_source(),
            load_records_before_first_batch=request.load_records_before_first_batch,
            requested_incarnation=getattr(request, "publisher_incarnation", 0),
        ):
            yield batch

    async def FlushCache(
        self,
        request: common_pb2.FlushCacheRequest,
        context: grpc.aio.ServicerContext,
    ) -> common_pb2.FlushCacheResponse:
        """Flush the KV cache on the scheduler.

        TokenSpeed's ``FlushCacheReqInput`` carries no wait-for-idle knob: each
        attempt is immediate, and the scheduler refuses it while any request
        still pins cached blocks. A finished request is retired a scheduler
        round after its last token was streamed, so an attempt made right
        after a completion returns is refused although nothing is in flight.
        The attempt is non-mutating and is repeated every
        ``FLUSH_RETRY_INTERVAL_S`` until the engine accepts it, for the
        request's ``timeout_s`` and never less than ``FLUSH_RETIRE_GRACE_S``;
        a request that is really in flight still fails the flush, at the end
        of that wait instead of at once. The attempts share one deadline,
        ``comm_timeout``, so the RPC as a whole stays bounded as before.
        """
        logger.debug("Receive flush cache request (timeout_s=%.1f)", request.timeout_s)
        timeout_s = request.timeout_s
        if not math.isfinite(timeout_s) or timeout_s < 0:
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT, "timeout_s must be finite and non-negative"
            )
            return
        comm_timeout = max(FLUSH_SCHEDULER_TIMEOUT_S, timeout_s + FLUSH_SCHEDULER_MARGIN_S)
        loop = asyncio.get_running_loop()
        rpc_deadline = loop.time() + comm_timeout
        retry_deadline = loop.time() + max(timeout_s, FLUSH_RETIRE_GRACE_S)
        attempts = 0
        try:
            while True:
                attempts += 1
                result = await asyncio.wait_for(
                    self.async_llm.flush_cache(), timeout=max(0.0, rpc_deadline - loop.time())
                )
                if result.success or loop.time() >= retry_deadline:
                    break
                await asyncio.sleep(FLUSH_RETRY_INTERVAL_S)
        # asyncio.TimeoutError is a separate exception on Python 3.10.
        except (TimeoutError, asyncio.TimeoutError):  # noqa: UP041
            await context.abort(
                grpc.StatusCode.DEADLINE_EXCEEDED,
                f"Flush cache timed out after {comm_timeout}s",
            )
            return
        except Exception as e:  # noqa: BLE001
            logger.exception("FlushCache failed")
            await context.abort(grpc.StatusCode.INTERNAL, f"Flush cache failed: {e}")
            return

        if attempts > 1:
            logger.debug(
                "Flush cache %s after %d attempts",
                "accepted" if result.success else "refused",
                attempts,
            )
        # TokenSpeed's FlushCacheReqOutput only carries `success` (no message
        # field); tolerate one appearing upstream later.
        message = getattr(result, "message", "") or (
            "Cache flushed successfully"
            if result.success
            else f"Cache flush refused: requests still in flight after {attempts} attempts"
        )
        return common_pb2.FlushCacheResponse(success=bool(result.success), message=message)

    async def StartProfile(
        self,
        request: common_pb2.StartProfileRequest,
        context: grpc.aio.ServicerContext,
    ) -> common_pb2.ProfileResponse:
        """Start the profiler on the scheduler.

        ``AsyncLLM.start_profile`` owns the business logic (env-var defaults,
        ProfileReq construction) and raises on failure.
        """
        logger.debug("Receive start profile request")
        try:
            await asyncio.wait_for(
                self.async_llm.start_profile(
                    output_dir=request.output_dir if request.HasField("output_dir") else None,
                    start_step=request.start_step if request.HasField("start_step") else None,
                    num_steps=request.num_steps if request.HasField("num_steps") else None,
                    activities=list(request.activities) if request.activities else None,
                    with_stack=request.with_stack if request.HasField("with_stack") else None,
                    record_shapes=(
                        request.record_shapes if request.HasField("record_shapes") else None
                    ),
                    profile_by_stage=request.profile_by_stage,
                ),
                timeout=PROFILE_TIMEOUT,
            )
        # asyncio.TimeoutError is a separate exception on Python 3.10.
        except (TimeoutError, asyncio.TimeoutError):  # noqa: UP041
            await context.abort(
                grpc.StatusCode.DEADLINE_EXCEEDED,
                f"Start profiling timed out after {PROFILE_TIMEOUT}s",
            )
            return
        except Exception as e:  # noqa: BLE001
            logger.exception("StartProfile failed")
            await context.abort(grpc.StatusCode.INTERNAL, f"Start profiling failed: {e}")
            return

        return common_pb2.ProfileResponse(success=True, message="Start profiling succeeded")

    async def StopProfile(
        self,
        request: common_pb2.StopProfileRequest,
        context: grpc.aio.ServicerContext,
    ) -> common_pb2.ProfileResponse:
        """Stop the profiler on the scheduler and export traces."""
        logger.debug("Receive stop profile request")
        try:
            await asyncio.wait_for(self.async_llm.stop_profile(), timeout=PROFILE_TIMEOUT)
        # asyncio.TimeoutError is a separate exception on Python 3.10.
        except (TimeoutError, asyncio.TimeoutError):  # noqa: UP041
            await context.abort(
                grpc.StatusCode.DEADLINE_EXCEEDED,
                f"Stop profiling timed out after {PROFILE_TIMEOUT}s",
            )
            return
        except Exception as e:  # noqa: BLE001
            logger.exception("StopProfile failed")
            await context.abort(grpc.StatusCode.INTERNAL, f"Stop profiling failed: {e}")
            return

        return common_pb2.ProfileResponse(success=True, message="Stop profiling succeeded")

    async def GetTokenizer(
        self,
        _request: common_pb2.GetTokenizerRequest,
        context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[common_pb2.GetTokenizerChunk]:
        """Stream tokenizer artifacts as a ZIP bundle.

        Lets the gateway build the tokenizer remotely when it cannot read the
        tokenizer path locally (e.g. the model files live only on this host).
        Resolves the tokenizer directory from server_args, zips the relevant
        tokenizer files, and streams them as GetTokenizerChunk messages; the
        final chunk carries the SHA-256 fingerprint of the full archive.
        """
        logger.info("Receive GetTokenizer request")

        # Upstream renamed ``tokenizer_path`` → ``tokenizer``; accept either so
        # the servicer works against both old and new builds (see GetModelInfo).
        tokenizer_path = self._config.server_args.tokenizer
        if not tokenizer_path:
            await context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                "Tokenizer path is not configured on this server.",
            )
            return

        # Reading and compressing the tokenizer directory is file I/O and CPU
        # measured in hundreds of milliseconds: the shared bundle builds it in
        # a worker thread, once, and the scheduler keeps answering everything
        # else (streams, health checks, aborts) meanwhile.
        try:
            zip_data, sha256 = await tokenizer_bundle(Path(tokenizer_path))
        except Exception as e:  # noqa: BLE001
            logger.exception("Failed to build tokenizer ZIP")
            await context.abort(grpc.StatusCode.INTERNAL, str(e))
            return

        logger.info("Streaming tokenizer bundle: %d bytes, sha256=%s", len(zip_data), sha256)

        for chunk in tokenizer_chunks(zip_data, sha256):
            yield chunk

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def shutdown(self, drain_timeout_secs: float = 30.0) -> None:
        """Graceful shutdown — drain in-flight requests, then kill scheduler children.

        AsyncLLM's ``sigterm_watchdog`` polls ``gracefully_exit`` every 5s,
        drains ``rid_to_state`` and finally calls
        ``kill_process_tree(getpid, include_parent=True)``. That works in
        steady-state but the gRPC server's main coroutine may unwind before
        the watchdog ticks again, in which case the scheduler subprocesses
        outlive the parent and end up orphaned. To avoid that, we:

        1. Flag ``gracefully_exit`` so AsyncLLM stops accepting work and
           the watchdog will eventually run its own cleanup.
        2. Wait up to ``drain_timeout_secs`` for ``rid_to_state`` to empty.
        3. Forcibly kill the subprocess tree (``include_parent=False``) so
           the scheduler children are reaped regardless of whether the
           watchdog tick fires before this coroutine returns. Idempotent
           with the watchdog's own ``kill_process_tree`` call.
        """
        self.async_llm.gracefully_exit = True
        if self.health_servicer:
            self.health_servicer.set_not_serving()

        deadline = time.monotonic() + drain_timeout_secs
        while time.monotonic() < deadline:
            if not getattr(self.async_llm, "rid_to_state", None):
                break
            await asyncio.sleep(0.5)
        else:
            logger.warning(
                "shutdown drain timed out after %.1fs with %d in-flight requests; "
                "killing scheduler children anyway",
                drain_timeout_secs,
                len(getattr(self.async_llm, "rid_to_state", {}) or {}),
            )

        # Reap the scheduler subprocesses without taking down our own PID;
        # server.py's stop sequence still needs us alive to finish gRPC drain.
        try:
            from tokenspeed.runtime.utils.process import kill_process_tree
        except ImportError:
            logger.exception(
                "Could not import tokenspeed.runtime.utils.process.kill_process_tree; "
                "scheduler subprocesses may be orphaned"
            )
            return
        kill_process_tree(os.getpid(), include_parent=False)

    def _build_generate_req(self, request: tokenspeed_scheduler_pb2.GenerateRequest):
        """Translate proto GenerateRequest → TokenSpeed GenerateReqInput.

        Keeps the router's pre-tokenized inputs intact (``input_ids`` set,
        ``text`` left blank) so the TokenSpeed InputProcessor skips its own
        tokenizer pass.
        """
        if "token_ids_logprob_rows" in request.DESCRIPTOR.fields_by_name and request.HasField(
            "token_ids_logprob_rows"
        ):
            raise ValueError(
                "token_ids_logprob_rows requires a direct TokenSpeed ZMQ worker with prompt row support."
            )
        if not request.HasField("tokenized"):
            raise ValueError("GenerateRequest.tokenized is required")

        input_ids = list(request.tokenized.input_ids)
        if not input_ids:
            raise ValueError("GenerateRequest.tokenized.input_ids is empty")

        sampling = self._sampling_params_from_proto(
            request.sampling_params,
            reasoning_parser=self._config.server_args.reasoning_parser,
        )

        # Decode the precomputed multimodal payload, if the request carries one.
        # EPD requests carry mm metadata WITHOUT encoder inputs (the multimodal
        # embeddings arrive from encode workers over Mooncake), so build the mm
        # whenever mm_inputs is present, not only when pixel_values is.
        precomputed_mm = None
        if request.HasField("mm_inputs"):
            precomputed_mm = self._mm_inputs_from_proto(
                request.mm_inputs,
                model_dtype=self._config.model_dtype,
            )

        # EPD: per-item encode->prefill bootstrap info. Each entry tells the prefill
        # which Mooncake room to receive that item's embedding on, and the encode
        # worker's bootstrap endpoint to discover it. The gateway splits the mm
        # payload one RPC per item, so ``item_index`` indexes ``mm_items`` 1:1;
        # we attach each entry ONTO its item (``item.encode_handshake``) so it
        # rides with the item through the engine. Absent for non-EPD.
        if request.HasField("encode_bootstrap_info"):
            if precomputed_mm is None:
                raise ValueError(
                    "GenerateRequest.encode_bootstrap_info present but mm_inputs "
                    "is missing; bootstrap info describes items that must be in mm_inputs"
                )
            n_items = len(precomputed_mm.mm_items)
            for h in request.encode_bootstrap_info.items:
                if not 0 <= h.item_index < n_items:
                    raise ValueError(
                        f"EPD encode bootstrap item_index {h.item_index} out of range "
                        f"for {n_items} mm item(s)"
                    )
                precomputed_mm.mm_items[h.item_index].encode_handshake = {
                    "bootstrap_host": h.bootstrap_host,
                    "bootstrap_port": h.bootstrap_port,
                    "bootstrap_room": h.bootstrap_room,
                }

        # PD: prefill->decode KV rendezvous. The gateway sends identical params to
        # both workers; the engine keys the Mooncake transfer on ``bootstrap_room``
        # and reaches the prefill's bootstrap server at host:port. Scalars are
        # fine: ``normalize_batch_and_arguments`` broadcasts them per-choice for
        # n>1. Absent for aggregated (single-worker) requests.
        bootstrap_host = None
        bootstrap_port = None
        bootstrap_room = None
        if request.HasField("kv_bootstrap_info"):
            dp = request.kv_bootstrap_info
            bootstrap_host = dp.bootstrap_host or None
            bootstrap_port = dp.bootstrap_port
            bootstrap_room = dp.bootstrap_room

        # Attention-DP hard pin: only pass the kwarg at all when the engine
        # schema carries it — an unknown kwarg raises TypeError on older
        # engines, so "absent" cannot be spelled as "None".
        pin_kwargs = {}
        if _engine_supports_dp_rank_pin():
            pin_kwargs["data_parallel_rank"] = (
                request.data_parallel_rank if request.HasField("data_parallel_rank") else None
            )

        GenerateReqInput = _lazy_generate_req_input()
        obj = GenerateReqInput(
            input_ids=input_ids,
            sampling_params=sampling,
            stream=bool(request.stream),
            return_logprob=bool(request.return_logprob),
            # presence-tracking distinguishes "client omitted" (→ ``-1`` =
            # no input logprobs) from explicit ``0`` (start at position 0).
            logprob_start_len=(
                request.logprob_start_len if request.HasField("logprob_start_len") else -1
            ),
            top_logprobs_num=int(request.top_logprobs_num or 0),
            token_ids_logprob=(
                list(request.token_ids_logprob) if request.token_ids_logprob else None
            ),
            precomputed_multimodal_inputs=precomputed_mm,
            bootstrap_host=bootstrap_host,
            bootstrap_port=bootstrap_port,
            bootstrap_room=bootstrap_room,
            **pin_kwargs,
        )
        # ``normalize_batch_and_arguments`` asserts ``rid`` is a list when
        # n>1; expand to deterministic per-choice rids so the assert holds.
        n = sampling.get("n", 1) or 1
        if n > 1:
            obj.rid = [f"{request.request_id}-n{i}" for i in range(n)]
        else:
            obj.rid = request.request_id

        # Don't set ``obj.text`` even when the proto carries
        # ``original_text``: the HTTP path passes ``input_ids=[...], text=None``
        # and setting both perturbs the engine's input-processor.

        return obj

    @staticmethod
    def _sampling_params_from_proto(
        params: tokenspeed_scheduler_pb2.SamplingParams,
        *,
        reasoning_parser: str | None = None,
    ) -> dict[str, Any]:
        """Build the dict that ``GenerateReqInput.sampling_params`` expects.

        Field names must match :class:`SamplingParams.__init__`
        (``max_new_tokens``, ``stop``, ``stop_token_ids``, ...).
        """
        out: dict[str, Any] = {}

        # Sampling scalars are ``optional``; ``HasField()`` forwards only
        # what the client explicitly set so absent fields fall through to
        # engine defaults. Avoids the truthy-check pitfall that would drop
        # an explicit ``temperature=0`` (greedy decoding).
        for _field in (
            "max_new_tokens",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "frequency_penalty",
            "presence_penalty",
            "repetition_penalty",
        ):
            if params.HasField(_field):
                out[_field] = getattr(params, _field)

        if params.HasField("sampling_seed"):
            out["seed"] = params.sampling_seed

        if params.min_new_tokens:
            # ``min_new_tokens`` is non-optional; 0 is the "no minimum" sentinel.
            out["min_new_tokens"] = params.min_new_tokens

        # Lists
        if params.stop:
            out["stop"] = list(params.stop)
        if params.stop_token_ids:
            out["stop_token_ids"] = list(params.stop_token_ids)

        # Bools (always forwarded)
        out["skip_special_tokens"] = bool(params.skip_special_tokens)
        out["spaces_between_special_tokens"] = bool(params.spaces_between_special_tokens)
        out["ignore_eos"] = bool(params.ignore_eos)
        # Keeps the matched stop token in ``output_ids`` so it reaches the
        # gateway's detokenizer when ``skip_special_tokens=False``.
        out["no_stop_trim"] = bool(params.no_stop_trim)

        # n (OpenAI-compat, passthrough)
        if params.n:
            out["n"] = params.n
        if params.logit_bias:
            out["logit_bias"] = dict(params.logit_bias)

        # Constraint types — exactly one may be set.
        if params.HasField("regex"):
            out["regex"] = params.regex
        elif params.HasField("json_schema"):
            # For reasoning parsers with an xgrammar template (e.g.
            # ``gpt-oss`` → ``harmony``), wrap the JSON schema as a
            # structural tag so the grammar only activates inside the
            # response channel — otherwise xgrammar fights the channel
            # preamble (``<|channel|>analysis<|message|>…``) and the model
            # stalls until ``max_tokens``.
            wrapped: str | None = None
            if reasoning_parser:
                try:
                    from tokenspeed.runtime.grammar.reasoning_structural_tag import (
                        structural_tag_for_reasoning_json_schema,
                    )

                    wrapped = structural_tag_for_reasoning_json_schema(
                        reasoning_parser, json.loads(params.json_schema)
                    )
                except (ImportError, json.JSONDecodeError):
                    wrapped = None
            if wrapped is not None:
                out["structural_tag"] = wrapped
            else:
                out["json_schema"] = params.json_schema
        elif params.HasField("ebnf_grammar"):
            out["ebnf"] = params.ebnf_grammar
        elif params.HasField("structural_tag"):
            out["structural_tag"] = params.structural_tag

        return out

    def _mm_inputs_from_proto(
        self,
        mm_inputs: tokenspeed_scheduler_pb2.MultimodalInputs,
        *,
        model_dtype: torch.dtype | None = None,
    ):
        """Reconstruct the engine's ``MultimodalInputs`` from the precomputed proto.

        The gateway already preprocessed, so the engine skips its own preprocessing
        (``precomputed_multimodal_inputs`` is set); this just boxes the tensors and
        placeholder offsets into the engine's data class.
        """
        return self._mm_inputs_from_itemized_proto(mm_inputs, model_dtype=model_dtype)

    def _mm_inputs_from_itemized_proto(
        self,
        mm_inputs: tokenspeed_scheduler_pb2.MultimodalInputs,
        *,
        model_dtype: torch.dtype | None = None,
    ):
        items = []
        im_token_id = None
        video_token_id = None
        total_started = time.perf_counter() if LOG_MM_TIMING else None

        for item_proto in mm_inputs.items:
            item_started = time.perf_counter() if LOG_MM_TIMING else None
            modality = self._modality_from_proto(item_proto.modality)
            # EPD prefill items omit encoder_input: the per-item embedding
            # arrives over Mooncake and is written into item.encoded. Keep the
            # metadata (model_specific/grid_thw, placeholders, token id) so the
            # prefill can slot it; content_hash supplies the pad-value hash.
            feature = None
            feature_elapsed_ms = None
            if item_proto.HasField("encoder_input"):
                feature_started = time.perf_counter() if LOG_MM_TIMING else None
                encoder_input = item_proto.encoder_input
                if encoder_input.WhichOneof("payload") == "remote":
                    feature = self._rdma_pixel_puller.feature_from_remote(
                        encoder_input,
                        explicit_room=None,
                        cast_to=model_dtype,
                    )
                else:
                    feature = self._feature_from_proto(encoder_input, cast_to=model_dtype)
                feature_elapsed_ms = (
                    (time.perf_counter() - feature_started) * 1000
                    if feature_started is not None
                    else None
                )
                if LOG_MM_TENSOR_DATA:
                    payload = encoder_input.WhichOneof("payload")
                    inline_nbytes = len(encoder_input.inline) if payload == "inline" else None
                    logger.info(
                        "Multimodal encoder_input received: modality=%s proto_dtype=%s "
                        "shape=%s payload=%s inline_nbytes=%s feature_type=%s "
                        "torch_dtype=%s cast_to=%s",
                        modality,
                        encoder_input.dtype,
                        list(encoder_input.shape),
                        payload,
                        inline_nbytes,
                        type(feature).__name__,
                        feature.dtype,
                        model_dtype,
                    )
            model_started = time.perf_counter() if LOG_MM_TIMING else None
            model_specific_data = {
                # Side tensors are metadata, not encoder activations. Preserve
                # their wire dtype: reducing video timing values to BF16 can
                # change the integer M-RoPE positions at fractional frame rates.
                name: self._tensor_from_proto(tensor_data)
                for name, tensor_data in item_proto.model_specific_tensors.items()
            }
            model_elapsed_ms = (
                (time.perf_counter() - model_started) * 1000 if model_started is not None else None
            )
            self._validate_item_tensor_consistency(modality, model_specific_data)

            if not item_proto.placeholders:
                raise ValueError("MultimodalItem carried no placeholders")
            if any(p.length <= 0 for p in item_proto.placeholders):
                raise ValueError("MultimodalItem.placeholders.length must be > 0")
            offsets = [(p.offset, p.offset + p.length - 1) for p in item_proto.placeholders]

            content_hash = bytes(item_proto.content_hash)
            mm_item = MultimodalDataItem(
                modality=modality,
                feature=feature,
                model_specific_data=model_specific_data,
                offsets=offsets,
                hash=int.from_bytes(content_hash[:8], "little") if content_hash else None,
            )
            mm_item.set_pad_value()
            items.append(mm_item)

            if LOG_MM_TIMING and item_started is not None:
                if item_proto.HasField("encoder_input"):
                    encoder_input = item_proto.encoder_input
                    payload = encoder_input.WhichOneof("payload")
                    proto_dtype = encoder_input.dtype
                    shape = list(encoder_input.shape)
                else:
                    payload = None
                    proto_dtype = None
                    shape = None
                feature_ms = (
                    f"{feature_elapsed_ms:.3f}" if feature_elapsed_ms is not None else "n/a"
                )
                logger.info(
                    "mm_timing item_build_ms modality=%s elapsed=%.3f "
                    "feature_ms=%s model_specific_ms=%.3f payload=%s "
                    "proto_dtype=%s shape=%s feature_type=%s tensors=%s",
                    modality.name,
                    (time.perf_counter() - item_started) * 1000,
                    feature_ms,
                    model_elapsed_ms,
                    payload,
                    proto_dtype,
                    shape,
                    type(feature).__name__,
                    sorted(model_specific_data.keys()),
                )

            if item_proto.HasField("placeholder_token_id"):
                placeholder_token_id = int(item_proto.placeholder_token_id)
                if modality == Modality.IMAGE:
                    im_token_id = self._merge_placeholder_token_id(
                        im_token_id, placeholder_token_id, modality
                    )
                elif modality == Modality.VIDEO:
                    video_token_id = self._merge_placeholder_token_id(
                        video_token_id, placeholder_token_id, modality
                    )

        if not items:
            raise ValueError("MultimodalInputs.items is empty")
        if LOG_MM_TIMING and total_started is not None:
            logger.info(
                "mm_timing mm_inputs_build_ms items=%d elapsed=%.3f",
                len(items),
                (time.perf_counter() - total_started) * 1000,
            )
        return MultimodalInputs(
            mm_items=items,
            im_token_id=im_token_id,
            video_token_id=video_token_id,
        )

    @staticmethod
    def _modality_from_proto(modality: int) -> Modality:
        if modality == common_pb2.IMAGE:
            return Modality.IMAGE
        if modality == common_pb2.VIDEO:
            return Modality.VIDEO
        if modality == common_pb2.AUDIO:
            return Modality.AUDIO
        raise ValueError(f"Unsupported multimodal item modality: {modality}")

    @staticmethod
    def _merge_placeholder_token_id(
        current: int | None,
        incoming: int,
        modality: Modality,
    ) -> int:
        if current is not None and current != incoming:
            raise ValueError(
                f"Conflicting placeholder_token_id for {modality.name}: {current} != {incoming}"
            )
        return incoming

    @staticmethod
    def _validate_item_tensor_consistency(
        modality: Modality, model_specific_data: dict[str, torch.Tensor]
    ) -> None:
        has_image_grid = "image_grid_thw" in model_specific_data
        has_video_grid = "video_grid_thw" in model_specific_data
        if modality == Modality.IMAGE and has_video_grid:
            raise ValueError("IMAGE MultimodalItem must not carry video_grid_thw")
        if modality == Modality.VIDEO and has_image_grid:
            raise ValueError("VIDEO MultimodalItem must not carry image_grid_thw")
        if modality == Modality.VIDEO and not has_video_grid:
            raise ValueError("VIDEO MultimodalItem must carry video_grid_thw")
        if modality == Modality.AUDIO and (has_image_grid or has_video_grid):
            raise ValueError("AUDIO MultimodalItem must not carry image/video grid tensors")

    @staticmethod
    def _tensor_from_proto(
        tensor_data: tokenspeed_scheduler_pb2.TensorData,
        cast_to: torch.dtype | None = None,
    ):
        """Reconstruct a torch.Tensor from a proto TensorData.

        Floats are cast to ``cast_to``, fused into the decode; the buffer is
        copied so it never aliases the transient proto bytes.
        """
        shape = list(tensor_data.shape)
        raw = mm_shm.tensor_payload_bytes(tensor_data)

        if tensor_data.dtype == "bfloat16":
            # numpy has no bfloat16 — read the raw bits as uint16, reinterpret.
            expected = int(np.prod(shape, dtype=np.int64)) * np.dtype(np.uint16).itemsize
            if len(raw) != expected:
                raise ValueError(
                    f"TensorData byte length mismatch for bfloat16 shape={shape}: "
                    f"expected {expected}, got {len(raw)}"
                )
            t = torch.from_numpy(np.frombuffer(raw, dtype=np.uint16).copy().reshape(shape)).view(
                torch.bfloat16
            )
        else:
            dtype = np.dtype(tensor_data.dtype)
            expected = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
            if len(raw) != expected:
                raise ValueError(
                    f"TensorData byte length mismatch for dtype={tensor_data.dtype}, "
                    f"shape={shape}: expected {expected}, got {len(raw)}"
                )
            t = torch.from_numpy(np.frombuffer(raw, dtype=dtype).copy().reshape(shape))

        if cast_to is not None and t.dtype != cast_to and t.is_floating_point():
            return t.to(cast_to)
        return t

    @staticmethod
    def _feature_from_proto(
        tensor_data: tokenspeed_scheduler_pb2.TensorData,
        cast_to: torch.dtype | None = None,
    ) -> torch.Tensor | ShmTensorHandle:
        """Reconstruct a feature tensor, preserving SHM handles when possible.

        ``MultimodalInputs.publish_shm_features`` is a no-op for existing
        ``ShmTensorHandle`` values, so the scheduler worker can consume the
        upstream SMG segment directly instead of the gRPC frontend first
        materializing bytes and cloning a CPU tensor.
        """
        if tensor_data.WhichOneof("payload") != "shm":
            return TokenSpeedSchedulerServicer._tensor_from_proto(tensor_data, cast_to=cast_to)

        dtype = TokenSpeedSchedulerServicer._torch_dtype_from_proto(tensor_data.dtype)
        if (
            cast_to is not None
            and dtype != cast_to
            and torch.is_floating_point(torch.empty((), dtype=dtype))
        ):
            return TokenSpeedSchedulerServicer._tensor_from_proto(tensor_data, cast_to=cast_to)

        shm = tensor_data.shm
        if shm.offset != 0:
            return TokenSpeedSchedulerServicer._tensor_from_proto(tensor_data, cast_to=cast_to)

        shape = tuple(int(dim) for dim in tensor_data.shape)
        expected = int(np.prod(shape, dtype=np.int64)) * torch.empty((), dtype=dtype).element_size()
        if int(shm.nbytes) != expected:
            raise ValueError(
                f"TensorData.shm byte length mismatch for dtype={tensor_data.dtype}, "
                f"shape={list(shape)}: expected {expected}, got {int(shm.nbytes)}"
            )

        name = mm_shm.validated_shm_name(shm.name)
        return ShmTensorHandle(shm_name=name, shape=shape, dtype=dtype)

    @staticmethod
    def _torch_dtype_from_proto(dtype: str) -> torch.dtype:
        if dtype == "bfloat16":
            return torch.bfloat16
        if dtype == "float16":
            return torch.float16
        if dtype == "float32":
            return torch.float32
        raise ValueError(f"Unsupported TensorData dtype for SHM feature: {dtype!r}")

    @staticmethod
    def _torch_dtype_to_proto(dtype: torch.dtype | None) -> str:
        if dtype is torch.bfloat16:
            return "bfloat16"
        if dtype is torch.float16:
            return "float16"
        if dtype is torch.float32:
            return "float32"
        return ""

    def _generated_output_ids(
        self,
        output: dict,
        reason_dict: dict | None,
        *,
        no_stop_trim: bool = False,
    ) -> list[int]:
        """Return just the newly-generated tokens from an AsyncLLM output dict.

        ``output_ids`` is prefixed with the Llama-3 assistant chat-template
        header (``<|eot_id|><|start_header_id|>assistant<|end_header_id|>\\n\\n``)
        and suffixed with the trailing matched stop token. Slicing the last
        ``meta_info.completion_tokens`` strips the prefix; we then drop any
        trailing matched stop. The per-choice ``matched_stop`` rides in a
        dedicated proto field, so nothing is lost.
        """
        raw = list(output.get("output_ids") or [])
        if not raw:
            return raw
        completion = output.get("meta_info", {}).get("completion_tokens")
        if isinstance(completion, int) and 0 <= completion <= len(raw):
            # ``raw[-0:]`` is the whole list, not empty — guard explicitly.
            token_ids = raw[-completion:] if completion > 0 else []
        else:
            token_ids = raw
        if not no_stop_trim and reason_dict and reason_dict.get("type") == "stop":
            matched = reason_dict.get("matched")
            if isinstance(matched, int) and token_ids and token_ids[-1] == matched:
                token_ids = token_ids[:-1]
        return token_ids

    def _chunk_response(
        self,
        rid: str,
        output: dict,
        reason_dict: dict | None,
        choice_index: int = 0,
        *,
        no_stop_trim: bool = False,
    ) -> tokenspeed_scheduler_pb2.GenerateResponse:
        meta = output.get("meta_info", {})
        token_ids = self._generated_output_ids(output, reason_dict, no_stop_trim=no_stop_trim)
        return tokenspeed_scheduler_pb2.GenerateResponse(
            request_id=rid,
            chunk=tokenspeed_scheduler_pb2.GenerateStreamChunk(
                token_ids=token_ids,
                prompt_tokens=int(meta.get("prompt_tokens", 0)),
                completion_tokens=int(meta.get("completion_tokens", len(token_ids))),
                cached_tokens=int(meta.get("cached_tokens", 0)),
                output_logprobs=self._convert_output_logprobs_to_proto(output, len(token_ids)),
                index=choice_index,
                # protobuf treats None as unset for an optional field.
                weight_version=_version_str(meta.get("weight_version")),
            ),
        )

    def _complete_response(
        self,
        rid: str,
        output: dict,
        reason_dict: dict | None,
        choice_index: int = 0,
        *,
        no_stop_trim: bool = False,
    ) -> tokenspeed_scheduler_pb2.GenerateResponse:
        meta = output.get("meta_info", {})
        token_ids = self._generated_output_ids(output, reason_dict, no_stop_trim=no_stop_trim)

        finish_reason = "stop"
        matched_kwargs: dict[str, Any] = {}
        if reason_dict:
            kind = reason_dict.get("type")
            if kind == "length":
                finish_reason = "length"
            elif kind == "abort":
                finish_reason = "abort"
            matched = reason_dict.get("matched")
            if isinstance(matched, int):
                matched_kwargs["matched_token_id"] = matched
            elif isinstance(matched, str):
                matched_kwargs["matched_stop_str"] = matched

        return tokenspeed_scheduler_pb2.GenerateResponse(
            request_id=rid,
            complete=tokenspeed_scheduler_pb2.GenerateComplete(
                output_ids=token_ids,
                finish_reason=finish_reason,
                prompt_tokens=int(meta.get("prompt_tokens", 0)),
                completion_tokens=int(meta.get("completion_tokens", len(token_ids))),
                cached_tokens=int(meta.get("cached_tokens", 0)),
                spec_accepted_tokens=int(meta.get("spec_accepted_tokens", 0)),
                spec_draft_tokens=int(meta.get("spec_draft_tokens", 0)),
                output_logprobs=self._convert_output_logprobs_to_proto(output, len(token_ids)),
                index=choice_index,
                # protobuf treats None as unset for an optional field.
                weight_version=_version_str(meta.get("weight_version")),
                **matched_kwargs,
            ),
        )

    @staticmethod
    def _convert_output_logprobs_to_proto(
        output: dict, n_keep: int
    ) -> tokenspeed_scheduler_pb2.OutputLogProbs | None:
        """Build an ``OutputLogProbs`` proto from a tokenspeed output dict.

        TokenSpeed accumulates the request's logprobs in per-request state
        across chunks; ``meta_info["output_token_logprobs"]`` is therefore the
        running cumulative list of detokenized
        ``(logprob: float, token_id: int, text: Optional[str])`` tuples, and
        ``meta_info["output_top_logprobs"]`` is the parallel list of top-K
        alternatives per position (each entry is ``None`` or a list of the
        same tuple shape).

        We slice the cumulative list down to just **this frame's tokens** by
        taking the last ``len(output["output_ids"])`` entries — that's how
        many new tokens this frame emitted — and then keep only the first
        ``n_keep`` of those, so the alignment matches whatever
        ``_generated_output_ids`` returned (it strips a trailing stop token
        when the finish reason is ``stop``, leaving the last logprob entry
        with no corresponding output id).

        Returns ``None`` when there are no logprobs to emit — either the
        client did not request them, or the server was started without
        ``--enable-output-logprobs`` (in which case TokenSpeed silently
        leaves these meta_info lists empty rather than raising).
        """
        if n_keep <= 0:
            return None
        meta = output.get("meta_info", {}) or {}
        raw_token = meta.get("output_token_logprobs") or []
        if not raw_token:
            return None
        n_chunk = len(output.get("output_ids", []) or [])
        if n_chunk <= 0:
            return None

        raw_top = meta.get("output_top_logprobs") or []
        chunk_token = raw_token[-n_chunk:] if len(raw_token) >= n_chunk else raw_token
        chunk_top = raw_top[-n_chunk:] if len(raw_top) >= n_chunk else raw_top
        delta_token = chunk_token[:n_keep]
        # Pad ``delta_top`` to align with ``delta_token`` — a position has no
        # ranked alternatives when the request asked for none (the usual path)
        # or the engine reported none for it (it fills ``output_top_logprobs``
        # for prefill-sampled tokens only), but the gateway expects one
        # ``TopLogProbs`` per emitted token.
        delta_top = chunk_top[:n_keep] + [None] * max(0, len(delta_token) - len(chunk_top))

        top_proto = []
        for entry in delta_top:
            if entry:
                top_proto.append(
                    tokenspeed_scheduler_pb2.TopLogProbs(
                        values=[t[0] for t in entry],
                        token_ids=[t[1] for t in entry],
                    )
                )
            else:
                # Position with no top-K data (top-k not requested, or a
                # prefill-only entry; on a decode step the engine aborts a
                # top-k request instead); a placeholder per position keeps
                # the gateway's indices aligned.
                top_proto.append(tokenspeed_scheduler_pb2.TopLogProbs())

        return tokenspeed_scheduler_pb2.OutputLogProbs(
            token_logprobs=[t[0] for t in delta_token],
            token_ids=[t[1] for t in delta_token],
            top_logprobs=top_proto,
        )


def _abort_status_code(reason: dict) -> grpc.StatusCode:
    """The gRPC code for an abort the engine reports with an HTTP-style
    ``status_code`` (400 for the caller's input, 429 for a full queue, 408 or
    504 for a timeout, ...): the table every engine servicer shares, so the
    same engine condition is the same status behind every engine. An abort
    without a status (a pause, a shutdown, a capacity abort) is ``INTERNAL``,
    as it was."""
    return grpc_code_for_http_status(reason.get("status_code"))


def _version_str(version: Any) -> str | None:
    """``meta_info["weight_version"]`` as the proto's string, ``None`` when absent."""
    return None if version is None else str(version)


def _make_json_serializable(obj: Any, _path: frozenset[int] = frozenset()) -> Any:
    """Flatten an arbitrary dataclass/config graph into JSON-safe primitives.

    Anything that carries attributes (a nested dataclass, a plain config
    object) becomes a dict, so :func:`redact_secrets` sees its keys instead of
    a ``str`` rendering that could carry a credential past it. Enums, paths,
    dtypes and the like still render with ``str``. ``_path`` holds the ids of
    the containers on the current descent: a back-reference (a sub-config
    pointing at its parent) becomes a ``<cycle: Type>`` placeholder instead of
    recursing forever (never ``str(obj)``, whose repr could carry a credential),
    while the same object reached twice by different paths is expanded twice.
    """
    if obj is None or isinstance(obj, str | int | float | bool):
        return obj
    if id(obj) in _path:
        return f"<cycle: {type(obj).__name__}>"
    path = _path | {id(obj)}
    if isinstance(obj, list | tuple | set):
        return [_make_json_serializable(x, path) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _make_json_serializable(v, path) for k, v in obj.items()}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            f.name: _make_json_serializable(getattr(obj, f.name), path)
            for f in dataclasses.fields(obj)
        }
    attrs = getattr(obj, "__dict__", None)
    if attrs and not isinstance(obj, enum.Enum | type):
        return {
            str(k): _make_json_serializable(v, path)
            for k, v in attrs.items()
            if not str(k).startswith("_")
        }
    return str(obj)


def _shm_namespace_id() -> str:
    """Identity of this process's ``/dev/shm`` tmpfs: ``<boot_id>:<st_dev>``.

    ``boot_id`` (``/proc/sys/kernel/random/boot_id``) is not namespaced, so it
    pins the host; ``st_dev`` is the tmpfs superblock device backing
    ``/dev/shm``. Two processes share ``/dev/shm`` iff both match — including
    separate containers sharing it via ``--ipc``/bind-mount, where mount
    namespaces differ but the underlying superblock (``st_dev``) is the same. The
    router compares this token to its own to decide the SHM tensor transport.
    Empty string if it can't be determined.
    """
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as f:
            boot_id = f.read().strip()
        shm_dev = os.stat("/dev/shm").st_dev
        return f"{boot_id}:{shm_dev}"
    except OSError:
        return ""
