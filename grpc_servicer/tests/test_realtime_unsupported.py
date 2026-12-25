"""Tests for explicit unsupported `RealtimeService` registration on Python servicers."""

from __future__ import annotations

import asyncio
import logging
import sys
from types import ModuleType, SimpleNamespace

import pytest


class _Abort(Exception):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code
        self.detail = detail


def test_unsupported_realtime_servicer_reports_false_and_aborts(monkeypatch):
    fake_grpc = ModuleType("grpc")
    fake_grpc.StatusCode = SimpleNamespace(UNIMPLEMENTED="UNIMPLEMENTED")
    monkeypatch.setitem(sys.modules, "grpc", fake_grpc)

    registered = []
    fake_proto = ModuleType("smg_grpc_proto")
    fake_proto.realtime_pb2 = SimpleNamespace(
        GetCapabilitiesResponse=lambda **kwargs: SimpleNamespace(**kwargs)
    )
    fake_proto.realtime_pb2_grpc = SimpleNamespace(
        RealtimeServiceServicer=object,
        add_RealtimeServiceServicer_to_server=lambda svc, srv: registered.append((svc, srv)),
    )
    monkeypatch.setitem(sys.modules, "smg_grpc_proto", fake_proto)
    sys.modules.pop("smg_grpc_servicer.realtime", None)

    from smg_grpc_servicer.realtime import register_unsupported_realtime

    class _Ctx:
        async def abort(self, code, detail):
            raise _Abort(code, detail)

    async def _check():
        for engine in ("vllm", "sglang", "mlx", "tokenspeed"):
            sentinel = object()
            register_unsupported_realtime(sentinel, engine)
            svc, srv = registered[-1]
            assert srv is sentinel
            resp = await svc.GetCapabilities(None, None)
            assert resp.supported is False
            assert resp.engine == engine
            assert engine in resp.unsupported_reason
            with pytest.raises(_Abort) as exc:
                async for _ in svc.Session(None, _Ctx()):
                    pass
            assert exc.value.code == "UNIMPLEMENTED"

    asyncio.run(_check())


@pytest.mark.parametrize("has_pb2_grpc", [False, True])
def test_register_unsupported_realtime_skips_when_proto_stubs_are_absent(
    monkeypatch, caplog, has_pb2_grpc
):
    fake_grpc = ModuleType("grpc")
    fake_grpc.StatusCode = SimpleNamespace(UNIMPLEMENTED="UNIMPLEMENTED")
    monkeypatch.setitem(sys.modules, "grpc", fake_grpc)

    registered = []
    fake_proto = ModuleType("smg_grpc_proto")
    if has_pb2_grpc:
        fake_proto.realtime_pb2_grpc = SimpleNamespace(
            RealtimeServiceServicer=object,
            add_RealtimeServiceServicer_to_server=lambda svc, srv: registered.append((svc, srv)),
        )
    monkeypatch.setitem(sys.modules, "smg_grpc_proto", fake_proto)
    sys.modules.pop("smg_grpc_servicer.realtime", None)

    from smg_grpc_servicer.realtime import register_unsupported_realtime

    with caplog.at_level(logging.DEBUG, logger="smg_grpc_servicer.realtime"):
        register_unsupported_realtime(object(), "mlx")

    assert registered == []
    assert any(
        "Skipping unsupported realtime registration" in r.getMessage() for r in caplog.records
    )
