"""Explicit unsupported `smg.grpc.realtime.v1.RealtimeService` for Python servicers."""

from __future__ import annotations

import logging

import grpc

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 1


def unsupported_reason(engine: str) -> str:
    return f"native gRPC realtime is not supported by the {engine} Python servicer"


def make_unsupported_servicer(engine: str, *, reason: str | None = None):
    """Build a `RealtimeServiceServicer` that answers `supported=False` and `UNIMPLEMENTED`."""
    from smg_grpc_proto import realtime_pb2, realtime_pb2_grpc

    detail = reason or unsupported_reason(engine)

    class _UnsupportedRealtimeServicer(realtime_pb2_grpc.RealtimeServiceServicer):
        async def GetCapabilities(self, request, context):
            del request, context
            return realtime_pb2.GetCapabilitiesResponse(
                supported=False,
                protocol_version=PROTOCOL_VERSION,
                min_protocol_version=PROTOCOL_VERSION,
                max_protocol_version=PROTOCOL_VERSION,
                unsupported_reason=detail,
                engine=engine,
            )

        async def Session(self, request_iterator, context):
            del request_iterator
            await context.abort(grpc.StatusCode.UNIMPLEMENTED, detail)
            yield  # pragma: no cover

    return _UnsupportedRealtimeServicer()


def register_unsupported_realtime(server, engine: str, *, reason: str | None = None) -> None:
    """Attach the explicit unsupported realtime service to `server`."""
    try:
        from smg_grpc_proto import realtime_pb2_grpc

        servicer = make_unsupported_servicer(engine, reason=reason)
    except ImportError as exc:
        logger.debug(
            "Skipping unsupported realtime registration for %s: %s",
            engine,
            exc,
        )
        return

    realtime_pb2_grpc.add_RealtimeServiceServicer_to_server(servicer, server)
