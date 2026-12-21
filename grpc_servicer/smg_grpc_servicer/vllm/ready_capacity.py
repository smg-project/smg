"""Per-rank KV-cache capacity capture for vLLM's multiprocess frontend client.

vLLM's ``EngineCoreProc`` profiles ``kv_cache_size_tokens`` independently on each
data-parallel rank and sends it inside ``EngineCoreReadyResponse``. Upstream
``MPClient._apply_ready_response`` keeps only the first non-``None`` value on the
frontend-wide ``vllm_config.cache_config.kv_cache_size_tokens`` and drops every
subsequent rank's capacity.

:func:`install_ready_capacity_hook` wraps ``MPClient._apply_ready_response`` via
:func:`smg_grpc_servicer.vllm.import_hook.install_post_exec_finder` (without
importing vLLM eagerly) and records each rank's reported ``kv_cache_size_tokens``
on the client instance under :data:`READY_CAPACITY_ATTR`. ``scheduler_loads``
reads that per-rank map on both poll (``GetLoads``) and push
(``SubscribeKvEvents``) paths and falls back to the frontend scalar only when no
per-rank handshake capacities were captured.
"""

from __future__ import annotations

import functools
import logging
import sys
import types
from typing import Any

from smg_grpc_servicer.vllm import attach_vllm_logging, settle_logging
from smg_grpc_servicer.vllm.import_hook import install_post_exec_finder

logger = logging.getLogger(__name__)

READY_CAPACITY_ATTR = "_smg_kv_cache_size_tokens_by_rank"
_CORE_CLIENT_MODULE = "vllm.v1.engine.core_client"
_ENGINE_MODULE = "vllm.v1.engine"
_CAPACITY_MARK = "_smg_ready_capacity_hook"
_MAX_INT32 = 2**31 - 1
_fallback_logged: set[str] = set()


def _log_fallback_once(reason: str, *, runtime: bool = False, exc_info: bool = False) -> None:
    if reason in _fallback_logged:
        return
    _fallback_logged.add(reason)
    if runtime:
        settle_logging()
        logger.warning(
            "vLLM per-rank KV capacity capture failed (%s); "
            "uncaptured ranks report 0 or fall back to frontend cache_config",
            reason,
            exc_info=exc_info,
        )
        return
    attach_vllm_logging()
    logger.info(
        "vLLM per-rank KV capacity capture disabled (%s); using frontend cache_config capacity",
        reason,
    )


def _is_valid_rank(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= _MAX_INT32


def _resolve_ready_response_type(module: types.ModuleType) -> type | None:
    ready_cls = getattr(module, "EngineCoreReadyResponse", None)
    if isinstance(ready_cls, type):
        return ready_cls
    engine_mod = sys.modules.get(_ENGINE_MODULE)
    ready_cls = getattr(engine_mod, "EngineCoreReadyResponse", None)
    return ready_cls if isinstance(ready_cls, type) else None


def _decode_ready_response(
    payload: Any,
    module: types.ModuleType,
    ready_response_cls: type,
) -> Any | None:
    if isinstance(payload, ready_response_cls):
        return payload
    if not payload:
        return None
    msgpack = getattr(getattr(module, "msgspec", None), "msgpack", None)
    if msgpack is None:
        import msgspec

        msgpack = msgspec.msgpack
    return msgpack.decode(payload, type=ready_response_cls)


def _record_ready_capacity(
    client: Any,
    payload: Any,
    module: types.ModuleType,
    ready_response_cls: type,
) -> None:
    try:
        response = _decode_ready_response(payload, module, ready_response_cls)
        if response is None or not hasattr(response, "kv_cache_size_tokens"):
            return
        if not hasattr(response, "data_parallel_rank"):
            return
        rank = response.data_parallel_rank
        if not _is_valid_rank(rank):
            _log_fallback_once("invalid data_parallel_rank", runtime=True)
            return
        capacities = getattr(client, READY_CAPACITY_ATTR, None)
        if not isinstance(capacities, dict):
            capacities = {}
            setattr(client, READY_CAPACITY_ATTR, capacities)
        # Record None/invalid entries explicitly so a rank with no declared
        # capacity reports 0 rather than borrowing a peer rank's scalar.
        capacities[rank] = response.kv_cache_size_tokens
    except Exception as error:  # noqa: BLE001 - capture must never fail engine startup
        _log_fallback_once(f"{type(error).__name__}", runtime=True, exc_info=True)


def _wrap_core_client_module(module: types.ModuleType) -> bool:
    if type(module) is _PendingCoreClientModule:
        object.__setattr__(module, "__class__", types.ModuleType)
    mp_client = getattr(module, "MPClient", None)
    if not isinstance(mp_client, type):
        _log_fallback_once(f"{_CORE_CLIENT_MODULE}.MPClient is missing")
        return False
    original = getattr(mp_client, "_apply_ready_response", None)
    if getattr(original, _CAPACITY_MARK, False):
        return True
    if not callable(original):
        _log_fallback_once(f"{_CORE_CLIENT_MODULE}.MPClient._apply_ready_response is missing")
        return False
    ready_response_cls = _resolve_ready_response_type(module)
    if ready_response_cls is None:
        _log_fallback_once(f"{_CORE_CLIENT_MODULE}.EngineCoreReadyResponse is missing")
        return False

    @functools.wraps(original)
    def _apply_ready_response(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(self, *args, **kwargs)
        payload = kwargs["payload"] if "payload" in kwargs else (args[0] if args else None)
        if payload is not None:
            _record_ready_capacity(self, payload, module, ready_response_cls)
        return result

    setattr(_apply_ready_response, _CAPACITY_MARK, True)
    setattr(mp_client, "_apply_ready_response", _apply_ready_response)
    return True


class _PendingCoreClientModule(types.ModuleType):
    """One-shot wrapper for ``vllm.v1.engine.core_client`` when registered mid-import."""

    def __getattribute__(self, name: str) -> Any:
        if name not in ("__dict__", "__class__", "__spec__"):
            spec = object.__getattribute__(self, "__dict__").get("__spec__")
            if not getattr(spec, "_initializing", False):
                _wrap_core_client_module(self)
        return types.ModuleType.__getattribute__(self, name)


def install_ready_capacity_hook() -> bool:
    """Wrap ``MPClient._apply_ready_response`` to retain each rank's KV capacity.

    Wraps immediately when ``vllm.v1.engine.core_client`` is already loaded,
    defers to a one-shot post-import wrap when it is mid-import, and registers a
    post-exec meta-path finder otherwise so CLI startups never import vLLM
    eagerly.
    """
    install_post_exec_finder(_CORE_CLIENT_MODULE, _wrap_core_client_module)
    module = sys.modules.get(_CORE_CLIENT_MODULE)
    if module is None:
        return False
    if getattr(getattr(module, "__spec__", None), "_initializing", False):
        if type(module) is types.ModuleType:
            module.__class__ = _PendingCoreClientModule
        return False
    return _wrap_core_client_module(module)
