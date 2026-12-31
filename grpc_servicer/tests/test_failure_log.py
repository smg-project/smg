"""The log lines of a failed request quote its exception at DEBUG alone."""

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from smg_grpc_servicer.failure_log import log_failure
from test_selected_token_logprobs import manager_mod, servicer  # noqa: F401

QUOTE = "a private stop string"


def lines_above_debug(caplog):
    """The lines above DEBUG, tracebacks included; the exception's text must be at DEBUG."""
    whole = [(r.levelno, logging.Formatter().format(r)) for r in caplog.records]
    assert any(QUOTE in line for level, line in whole if level == logging.DEBUG), whole
    shown = "\n".join(line for level, line in whole if level > logging.DEBUG)
    assert QUOTE not in shown
    return shown


@pytest.fixture(autouse=True)
def every_level(caplog):
    caplog.set_level(logging.DEBUG)


def test_an_error_line_keeps_the_stacks_of_the_exception_and_of_its_cause(caplog):
    def the_engine():
        raise KeyError(QUOTE)

    try:
        try:
            the_engine()
        except KeyError as cause:
            cause.status = 404
            raise RuntimeError from cause
    except RuntimeError as failure:
        log_failure(logging.getLogger(), logging.ERROR, "Request %s failed", "r1", exc=failure)
    shown = lines_above_debug(caplog)
    first = "Request r1 failed: RuntimeError from KeyError (HTTP status 404), message of 0 "
    assert shown.startswith(first)
    assert "in the_engine" in shown and shown.count("Traceback") == 2


def test_an_exception_that_cannot_be_read_still_gets_its_line(caplog):
    class Unreadable(Exception):
        __str__ = None
        status = property(len)

    log_failure(logging.getLogger(), logging.WARNING, "Request failed", exc=Unreadable())
    assert "Request failed: Unreadable, message of ? characters" in caplog.text


@pytest.mark.parametrize("error", [ValueError, RuntimeError])
def test_a_failed_sglang_request_is_quoted_at_debug_alone(servicer, caplog, error):  # noqa: F811
    failing = Mock(side_effect=error(QUOTE))
    servicer._convert_generate_request = servicer._convert_embed_request = failing
    asyncio.run(_generate(servicer))
    asyncio.run(servicer.Embed(_request(), _context()))
    assert lines_above_debug(caplog).count(f"{error.__name__}, message of 21 characters") >= 2


@pytest.mark.parametrize("error", [ValueError, RuntimeError])
def test_a_failed_tokenspeed_request_is_quoted_at_debug_alone(
    tokenspeed_servicer_mod, caplog, error
):
    module = tokenspeed_servicer_mod
    failing = module.TokenSpeedSchedulerServicer.__new__(module.TokenSpeedSchedulerServicer)
    failing._build_generate_req = lambda request: SimpleNamespace(rid="r1")

    async def outputs(request):
        raise error(QUOTE)
        yield  # makes this an async generator

    failing.async_llm = SimpleNamespace(rid_to_state={}, generate_request=outputs)
    asyncio.run(_generate(failing))
    assert f"{error.__name__}, message of 21 characters" in lines_above_debug(caplog)


@pytest.mark.usefixtures("the_python_vllm_servicer_chosen")
@pytest.mark.parametrize("error", [ValueError, RuntimeError])
def test_a_failed_vllm_request_is_quoted_at_debug_alone(monkeypatch, caplog, error):
    vllm = pytest.importorskip("test_vllm_pd_rejection_notice")
    engine = vllm._RefusingEngine(error(QUOTE))
    # A notice that fails is raised while the request's own failure is handled.
    engine.notify_kv_transfer_request_rejected.side_effect = ConnectionError
    failing = vllm._servicer(monkeypatch, engine)
    asyncio.run(vllm._drive_to_the_end(failing, vllm._decode_request()))
    shown = lines_above_debug(caplog)
    assert f"{error.__name__}, message of 21 characters" in shown and "Traceback" in shown


def _request():
    params = SimpleNamespace(no_stop_trim=False)
    return SimpleNamespace(request_id="r1", stream=False, sampling_params=params)


def _context():
    return SimpleNamespace(abort=AsyncMock(), invocation_metadata=lambda: ())


async def _generate(failing):
    async for _ in failing.Generate(_request(), _context()):
        pass
