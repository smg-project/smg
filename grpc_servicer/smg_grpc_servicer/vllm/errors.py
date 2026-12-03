"""gRPC status codes for engine exceptions, following vLLM's client/server error split."""

from http import HTTPStatus

import grpc
from vllm.exceptions import VLLMNotFoundError
from vllm.v1.engine.exceptions import EngineGenerateError

from smg_grpc_servicer.engine_status import constraint_refused_trailer, grpc_code_for_http_status

try:
    from vllm.exceptions import VLLMClientError
except ImportError:  # vLLM < 0.27 raises ValueError for request validation
    VLLMClientError = ValueError

try:
    from vllm.exceptions import GracefulHTTPError
except ImportError:  # vLLM < 0.29 has no admission-control rejections

    class GracefulHTTPError(Exception):
        http_status = HTTPStatus.INTERNAL_SERVER_ERROR


#: What the engine raises for a request it refuses as the caller's own: its
#: client error class, and a plain ValueError.
CLIENT_ERRORS = (VLLMClientError, ValueError)


def grpc_code_for(exc: BaseException) -> grpc.StatusCode:
    """gRPC code for an engine failure: client-caused errors are INVALID_ARGUMENT."""
    if isinstance(exc, EngineGenerateError) and exc.__cause__ is not None:
        exc = exc.__cause__
    if isinstance(exc, GracefulHTTPError):
        return grpc_code_for_http_status(exc.http_status)
    if isinstance(exc, VLLMNotFoundError):
        return grpc.StatusCode.NOT_FOUND
    if isinstance(exc, CLIENT_ERRORS):
        return grpc.StatusCode.INVALID_ARGUMENT
    return grpc.StatusCode.INTERNAL


# How vLLM's scheduler words a grammar it failed to compile (RequestError "validation_error"):
# this head, a space and the reason. vLLM's VLLMError.message strips the space an empty reason
# leaves, so the head alone is a failed compile too.
_COMPILE_FAILURE_HEAD = "Invalid structured outputs:"


def _engine_cause(exc: BaseException) -> BaseException:
    """The failure an ``EngineGenerateError`` wraps, or ``exc`` itself."""
    if isinstance(exc, EngineGenerateError) and exc.__cause__ is not None:
        return exc.__cause__
    return exc


def _names_a_failed_compile(message: str) -> bool:
    """Whether ``message`` is the scheduler's words for a grammar it failed to compile."""
    return message == _COMPILE_FAILURE_HEAD or message.startswith(_COMPILE_FAILURE_HEAD + " ")


def grpc_trailer_for(exc: BaseException) -> tuple[tuple[str, str], ...]:
    """Trailing metadata for an engine failure: a refused constraint's for a failed compile."""
    exc = _engine_cause(exc)
    if isinstance(exc, CLIENT_ERRORS) and _names_a_failed_compile(str(exc)):
        return constraint_refused_trailer()
    return ()


def grpc_refusal_message(exc: BaseException) -> str:
    """A failed compile's message, saying the grammar failed to compile, from the failure
    itself where an ``EngineGenerateError`` wraps it."""
    message = str(_engine_cause(exc))
    if not _names_a_failed_compile(message):
        return message
    reason = message[len(_COMPILE_FAILURE_HEAD) :].strip()
    return f"{_COMPILE_FAILURE_HEAD} the grammar failed to compile: {reason}".rstrip()
