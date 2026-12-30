"""Run the real Generate handler with a recording engine, without importing vLLM."""

import ast
import asyncio
import inspect
import json
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import grpc
import pytest
from smg_grpc_proto import vllm_engine_pb2 as pb
from smg_grpc_servicer import constrained_decoding
from smg_grpc_servicer.failure_log import log_failure
from smg_grpc_servicer.vllm.config_view import EngineConfigView
from smg_grpc_servicer.vllm.mm_keys import batches_missing_pixels, mm_batches
from smg_grpc_servicer.vllm.mm_salt import has_preprocessed_mm_payload, request_cache_salt


class _Aborted(Exception):
    """The fake gRPC context stops the RPC just as context.abort does."""


def _generate(**overrides):
    """Compile the actual handler with engine-independent dependencies."""
    path = Path(__file__).parents[1] / "smg_grpc_servicer/vllm/servicer.py"
    module = ast.parse(path.read_text())
    helpers = [
        n
        for n in module.body
        if isinstance(n, ast.FunctionDef)
        and n.name
        in ("_valid_cpu_ec_handle", "_takes_reasoning_ended", "_structured_outputs_backend")
    ]
    cls = next(
        n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "VllmEngineServicer"
    )
    method = next(
        n for n in cls.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "Generate"
    )
    method.returns = None
    for arg in method.args.args:
        arg.annotation = None
    namespace = {
        "inspect": inspect,
        "json": json,
        "asyncio": asyncio,
        "build_media_identity": Mock(),
        "EngineConfigView": EngineConfigView,
        "time": time,
        "logger": logging.getLogger(__name__),
        "logging": logging,
        "log_failure": log_failure,
        "grpc": grpc,
        "mm_batches": mm_batches,
        "has_preprocessed_mm_payload": has_preprocessed_mm_payload,
        "request_cache_salt": request_cache_salt,
        "batches_missing_pixels": batches_missing_pixels,
        "params_from_request": lambda req: (
            json.loads(req.kv_transfer_params_json)
            if req.HasField("kv_transfer_params_json")
            else None
        ),
        "trace_headers": lambda _: {},
        "_prompt_length": lambda prompt: len(prompt["prompt_token_ids"]),
        "grpc_code_for": lambda error: (
            grpc.StatusCode.INVALID_ARGUMENT
            if isinstance(error, ValueError)
            else grpc.StatusCode.INTERNAL
        ),
        "grpc_trailer_for": lambda error: (),
        "grpc_refusal_message": lambda message: f"grammar: {message}",
        "MmProcessorUnavailable": type("MmProcessorUnavailable", (Exception,), {}),
        "VLLMClientError": type("VLLMClientError", (Exception,), {}),
        "GracefulHTTPError": type("GracefulHTTPError", (Exception,), {}),
    }
    namespace.update(overrides)
    exec(
        compile(ast.Module(body=[*helpers, method], type_ignores=[]), str(path), "exec"), namespace
    )
    return namespace["Generate"]


@pytest.mark.asyncio
@pytest.mark.parametrize("hashes", [[], ["h"]])
@pytest.mark.parametrize("consumer", [False, True])
@pytest.mark.parametrize(
    "ec",
    [
        None,
        "{}",
        '{"ec_items":[]}',
        '{"ec_items":[{"mm_hash":"h"}]}',
        '{"ec_items":[{"mm_hash":"h","transfer_id":"t"}]}',
        '{"ec_items":[{"mm_hash":"other","transfer_id":"t"}]}',
        "{",
        "[]",
        "null",
    ],
)
@pytest.mark.parametrize("kv", [False, True])
async def test_grid_only_requires_a_handoff(hashes, consumer, ec, kv):
    """Reject incomplete EC inputs before processing tensors or submitting engine work."""
    request = pb.GenerateRequest(
        request_id="ec-test",
        tokenized=pb.TokenizedInput(input_ids=[1, 2]),
        mm_inputs=pb.MultimodalInputs(mm_hashes=hashes),
    )
    request.mm_inputs.model_specific_tensors["image_grid_thw"].shape.extend([1, 3])
    if ec is not None:
        request.ec_transfer_params_json = ec
    if kv:
        request.kv_transfer_params_json = '{"do_remote_prefill":true}'
    seen = []

    async def generate(**kwargs):
        """Record requests that passed the real handler's validation."""
        seen.append(kwargs)
        if False:
            yield

    async def abort(code, message):
        """End the RPC with an observable status."""
        raise _Aborted(code, message)

    build = Mock(return_value={"prompt_token_ids": [1, 2]})
    servicer = SimpleNamespace(
        engine=SimpleNamespace(
            generate=generate,
            vllm_config=SimpleNamespace(
                ec_transfer_config=SimpleNamespace(
                    is_ec_consumer=consumer,
                    is_ec_producer=not consumer,
                    ec_connector="ECMooncakeConnector",
                )
            ),
        ),
        _build_preprocessed_mm_inputs=build,
        _off_the_event_loop=AsyncMock(side_effect=lambda fn, *args: fn(*args)),
        _structured_outputs_backend="auto",
        _sampling_params_from_proto=lambda *args, **kwargs: SimpleNamespace(
            extra_args=None, logprobs=None, prompt_logprobs=None
        ),
        _tokenization_kwargs_from_proto=lambda _: {},
        _loads=Mock(),
        _notify_kv_transfer_rejected=AsyncMock(),
    )
    context = SimpleNamespace(abort=abort, invocation_metadata=lambda: ())
    valid_json = ec not in ("{", "[]", "null")
    allowed = valid_json and (
        kv
        if ec is None
        else consumer and bool(hashes) and ec == '{"ec_items":[{"mm_hash":"h","transfer_id":"t"}]}'
    )
    if allowed:
        assert [reply async for reply in _generate()(servicer, request, context)] == []
        assert len(seen) == 1
        build.assert_called_once()
        if ec is not None:
            assert seen[0]["sampling_params"].extra_args["ec_transfer_params"] == json.loads(ec)
    else:
        with pytest.raises(_Aborted) as exc:
            _ = [reply async for reply in _generate()(servicer, request, context)]
        assert exc.value.args[0] is grpc.StatusCode.INVALID_ARGUMENT
        assert not seen
        build.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("consumer", [False, True])
@pytest.mark.parametrize("connector", ["ECCPUConnector", "ECExampleConnector"])
@pytest.mark.parametrize(
    "handle",
    [
        {},
        {"metadata": {}},
        {"peer_host": "e"},
        {"peer_host": "e", "peer_port": 0},
        {"peer_host": "e", "peer_port": 9000},
    ],
)
async def test_encoder_only_validates_connector_specific_handles(consumer, connector, handle):
    """CPU cache misses fail before metadata escapes; other connector handles stay opaque."""
    identity = pb.MediaIdentity(
        prompt_token_ids=[1, 2], mm_inputs=pb.MultimodalInputs(mm_hashes=["h"])
    )
    request = pb.GenerateRequest(
        request_id="encoder",
        tokenized=pb.TokenizedInput(input_ids=[1, 2]),
        mm_inputs=pb.MultimodalInputs(mm_hashes=["h"]),
        ec_transfer_params_json="{}",
    )
    request.mm_inputs.pixel_values.shape.extend([1, 2])

    async def generate(**kwargs):
        """Return an encoder-only completion with the chosen connector handle."""
        yield SimpleNamespace(
            finished=True, outputs=[], prompt_token_ids=[1, 2], ec_transfer_params={"h": handle}
        )

    async def abort(code, message):
        """End the RPC with an observable status."""
        raise _Aborted(code, message)

    complete = Mock(return_value="complete")
    servicer = SimpleNamespace(
        engine=SimpleNamespace(
            generate=generate,
            vllm_config=SimpleNamespace(
                ec_transfer_config=SimpleNamespace(
                    is_ec_consumer=consumer, is_ec_producer=True, ec_connector=connector
                )
            ),
        ),
        _build_preprocessed_mm_inputs=lambda *args: {"prompt_token_ids": [1, 2]},
        _off_the_event_loop=AsyncMock(side_effect=lambda fn, *args: fn(*args)),
        _structured_outputs_backend="auto",
        _sampling_params_from_proto=lambda *args, **kwargs: SimpleNamespace(
            extra_args=None, logprobs=None, prompt_logprobs=None
        ),
        _tokenization_kwargs_from_proto=lambda _: {},
        _loads=Mock(),
        _notify_kv_transfer_rejected=AsyncMock(),
        _complete_response=complete,
    )
    context = SimpleNamespace(abort=abort, invocation_metadata=lambda: ())
    method = _generate(
        build_media_identity=lambda prompt: identity, _request_rank=lambda *args, **kwargs: 0
    )
    if connector == "ECCPUConnector" and not (handle.get("peer_host") and handle.get("peer_port")):
        with pytest.raises(_Aborted) as exc:
            _ = [reply async for reply in method(servicer, request, context)]
        assert exc.value.args[0] is grpc.StatusCode.INTERNAL
        complete.assert_not_called()
    else:
        assert [reply async for reply in method(servicer, request, context)] == ["complete"]
        assert complete.call_args.kwargs["media_identity"] == identity


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode", [None, "enabled", "disabled", "adaptive", "", "{", "[]", "null", "true"]
)
async def test_reasoning_template_kwargs_reach_engine_or_fail_before_submission(mode):
    """The Python handler preserves parser state and rejects non-object kwargs."""
    request = pb.GenerateRequest(
        request_id="thinking-test", tokenized=pb.TokenizedInput(input_ids=[1, 2])
    )
    invalid = mode in ("", "{", "[]", "null", "true")
    if mode is not None:
        request.chat_template_kwargs_json = mode if invalid else json.dumps({"thinking_mode": mode})
    seen = []

    async def generate(**kwargs):
        """Record arguments accepted by the real handler without running a model."""
        seen.append(kwargs)
        if False:
            yield

    async def abort(code, message):
        """Make gRPC validation failures observable to the test."""
        raise _Aborted(code, message)

    servicer = SimpleNamespace(
        engine=SimpleNamespace(
            generate=generate,
            renderer=SimpleNamespace(process_for_engine=lambda prompt, **kwargs: prompt),
            vllm_config=SimpleNamespace(ec_transfer_config=None),
        ),
        _structured_outputs_backend="auto",
        _sampling_params_from_proto=lambda *args, **kwargs: SimpleNamespace(
            extra_args=None, logprobs=None, prompt_logprobs=None
        ),
        _tokenization_kwargs_from_proto=lambda _: {},
        _loads=Mock(),
        _notify_kv_transfer_rejected=AsyncMock(),
    )
    context = SimpleNamespace(abort=abort, invocation_metadata=lambda: ())
    if invalid:
        with pytest.raises(_Aborted) as exc:
            _ = [reply async for reply in _generate()(servicer, request, context)]
        assert exc.value.args[0] is grpc.StatusCode.INVALID_ARGUMENT
        assert not seen
    else:
        assert [reply async for reply in _generate()(servicer, request, context)] == []
        assert len(seen) == 1
        expected = {"chat_template_kwargs": {"thinking_mode": mode}} if mode else None
        assert seen[0].get("reasoning_parser_kwargs") == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_token", "constrained", "engine_takes", "handed"),
    [
        (True, True, True, True),
        (True, False, True, False),
        (False, True, True, False),
        (True, True, False, False),
    ],
)
async def test_grammar_from_first_token_reaches_engine_as_reasoning_ended(
    first_token, constrained, engine_takes, handed
):
    """A shaped grammar's start reaches an engine whose generate() takes it."""
    params = pb.SamplingParams(grammar_from_first_token=first_token)
    if constrained:
        params.json_schema = "{}"
    request = pb.GenerateRequest(
        request_id="start-test",
        tokenized=pb.TokenizedInput(input_ids=[1, 2]),
        sampling_params=params,
    )
    seen = []

    async def generate(*, reasoning_ended="unsaid", **kwargs):
        """Record the switch an engine that names the keyword is handed."""
        seen.append(reasoning_ended)
        if False:
            yield

    async def older_generate(**kwargs):
        """Record the switch an engine that does not name the keyword is handed."""
        seen.append(kwargs.get("reasoning_ended", "unsaid"))
        if False:
            yield

    async def abort(code, message):
        """Make gRPC validation failures observable to the test."""
        raise _Aborted(code, message)

    handler = _generate()
    engine = SimpleNamespace(
        generate=generate if engine_takes else older_generate,
        renderer=SimpleNamespace(process_for_engine=lambda prompt, **kwargs: prompt),
        vllm_config=SimpleNamespace(ec_transfer_config=None),
    )
    servicer = SimpleNamespace(
        engine=engine,
        # The servicer's own read, the one its constructor makes once.
        _takes_reasoning_ended=handler.__globals__["_takes_reasoning_ended"](engine),
        _structured_outputs_backend="auto",
        _sampling_params_from_proto=lambda *args, **kwargs: SimpleNamespace(
            extra_args=None, logprobs=None, prompt_logprobs=None
        ),
        _tokenization_kwargs_from_proto=lambda _: {},
        _loads=Mock(),
        _notify_kv_transfer_rejected=AsyncMock(),
    )
    context = SimpleNamespace(abort=abort, invocation_metadata=lambda: ())
    assert [reply async for reply in handler(servicer, request, context)] == []
    assert seen == [True if handed else "unsaid"]


def _converter(tagless_backend_validates=None, xgrammar_validates=None):
    """Compile the actual sampling-params conversion over plain records in
    place of the engine's parameter classes. ``tagless_backend_validates``
    stands in for the engine's own validation under each backend that
    compiles no structural tag; without it the release has none.
    ``xgrammar_validates`` stands in for the one under xgrammar
    (:func:`_xgrammar_validates` without it)."""
    path = Path(__file__).parents[1] / "smg_grpc_servicer/vllm/servicer.py"
    function = next(
        n
        for n in ast.walk(ast.parse(path.read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == "_sampling_params_from_proto"
    )
    function.decorator_list = []
    function.returns = None
    for arg in function.args.args:
        arg.annotation = None
    namespace = {
        **vars(constrained_decoding),
        "SamplingParams": SimpleNamespace,
        "StructuredOutputsParams": dict,
        "RequestOutputKind": SimpleNamespace(DELTA="delta", FINAL_ONLY="final_only"),
        "logger": logging.getLogger(__name__),
        "_XGRAMMAR_VALIDATES": xgrammar_validates or _xgrammar_validates,
        "_TAGLESS_BACKEND_VALIDATES": tagless_backend_validates or {},
        "CLIENT_ERRORS": (_Refused, ValueError),
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["_sampling_params_from_proto"]


_SCHEMAS = {
    "plain": '{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}}}',
    "lacked": '{"type":"array","items":{"type":"string"},"uniqueItems":true}',
    "unconverted": '{"type":"string","pattern":"(?=a)a"}',
}


class _Refused(Exception):
    """In place of the engine's client error class where it is no ValueError."""


def _xgrammar_validates(request):
    """In place of the engine's own validation of a request under xgrammar:
    it refuses a schema with a feature xgrammar lacks and one the conversion
    fails on, each by one of the two kinds of error it refuses by."""
    schema = request.structured_outputs["json"]
    if schema == _SCHEMAS["lacked"]:
        raise ValueError("a feature xgrammar lacks")
    if schema == _SCHEMAS["unconverted"]:
        raise _Refused("the conversion failed")


async def _the_engine_is_handed(backend, tag, **validates):
    """The constraint an engine started with ``backend`` is handed for a
    request that holds the structural tag ``tag``, through the Generate
    handler, with ``validates`` in place of the engine's validation
    (:func:`_converter`)."""
    request = pb.GenerateRequest(
        request_id="tag-test",
        tokenized=pb.TokenizedInput(input_ids=[1, 2]),
        sampling_params=pb.SamplingParams(structural_tag=tag),
    )
    seen = []

    async def generate(**kwargs):
        """Record the constraint the engine is handed."""
        seen.append(kwargs["sampling_params"].structured_outputs)
        if False:
            yield

    async def abort(code, message):
        """Make gRPC validation failures observable to the test."""
        raise _Aborted(code, message)

    handler = _generate()
    engine = SimpleNamespace(
        generate=generate,
        renderer=SimpleNamespace(process_for_engine=lambda prompt, **kwargs: prompt),
        vllm_config=SimpleNamespace(
            ec_transfer_config=None,
            structured_outputs_config=SimpleNamespace(backend=backend),
        ),
    )
    servicer = SimpleNamespace(
        engine=engine,
        # The servicer's own read, the one its constructor makes once.
        _structured_outputs_backend=handler.__globals__["_structured_outputs_backend"](engine),
        _sampling_params_from_proto=_converter(**validates),
        _tokenization_kwargs_from_proto=lambda _: {},
        _loads=Mock(),
        _notify_kv_transfer_rejected=AsyncMock(),
    )
    context = SimpleNamespace(abort=abort, invocation_metadata=lambda: ())
    assert [reply async for reply in handler(servicer, request, context)] == []
    (handed,) = seen
    return handed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backend", "schema", "bound", "sent_as"),
    [
        ("guidance", "plain", "bound", "json"),
        ("outlines", "plain", "bound", "json"),
        ("lm-format-enforcer", "plain", "bound", "json"),
        ("guidance", "lacked", "free", "json"),
        ("xgrammar", "plain", "bound", "structural_tag"),
        ("auto", "plain", "bound", "structural_tag"),
        ("xgrammar", "lacked", "bound", "json"),
        ("auto", "lacked", "bound", "json"),
        ("xgrammar", "unconverted", "bound", "json"),
        ("auto", "unconverted", "bound", "json"),
        ("xgrammar", "lacked", "free", "structural_tag"),
        ("auto", "lacked", "free", "structural_tag"),
    ],
)
async def test_an_answer_tag_reaches_another_backend_as_its_schema(backend, schema, bound, sent_as):
    """A structural tag is spelled for xgrammar: one that is a JSON answer's
    schema alone reaches an engine started with another backend as that
    schema, and stays a tag under xgrammar and the engine's default. There
    the engine validates a plain schema alone: one with a feature xgrammar
    lacks, or one it fails to convert, is refused under a pinned xgrammar
    and falls back under the default, so such a schema goes as the schema
    and is answered as before a tag carried the bound. A tag without the
    bound is not asked of the engine: it stays the tag it was before."""
    schema = _SCHEMAS[schema]
    bound = ',"max_whitespace_cnt":32' if bound == "bound" else ""
    tag = '{"format":{"type":"json_schema","json_schema":' + schema + bound + "}}"
    assert await _the_engine_is_handed(backend, tag) == {
        sent_as: schema if sent_as == "json" else tag
    }


_CALL_TAG = (
    '{"format":{"type":"triggered_tags","triggers":["<tool_call>"],"tags":[{"begin":"<tool_call>",'
    '"content":{"type":"json_schema","json_schema":{"type":"object"}},"end":"</tool_call>"}]}}'
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backend", "tag", "handed"),
    [
        # Asked about the plain schema of an answer tag that bounds its white space.
        (
            "xgrammar",
            '{"format":{"type":"json_schema","json_schema":'
            + _SCHEMAS["plain"]
            + ',"max_whitespace_cnt":32}}',
            {"json": _SCHEMAS["plain"]},
        ),
        # Asked about the tag itself, under a backend that compiles none.
        ("outlines", _CALL_TAG, {"structural_tag": _CALL_TAG}),
    ],
)
@pytest.mark.parametrize(
    ("errors", "said"),
    [
        (
            (TypeError("an argument"), TypeError("the request lacks"), AttributeError("a field")),
            ["TypeError", "AttributeError"],
        ),
        ((_Refused("refused as the caller's own"), ValueError("refused")), []),
    ],
)
async def test_a_validation_that_broke_is_said_once_and_a_refusal_never(
    backend, tag, handed, errors, said, caplog
):
    """The servicer asks the engine's own validation in two places: about the
    plain schema of an answer tag under xgrammar, and about the tag itself
    under a backend that compiles none. In both it names the errors that
    validation refuses by, the engine's client error class and a plain
    ValueError. An error of another kind is a call that broke: the engine is
    handed what a refusal hands it all the same, and a warning says so once
    for each kind of error, however many requests meet it. A refusal of
    either kind says no warning."""
    constrained_decoding.warn_not_a_refusal.cache_clear()
    raised = iter(errors)

    def validates(_request):
        raise next(raised)

    for _ in errors:
        assert handed == await _the_engine_is_handed(
            backend,
            tag,
            tagless_backend_validates={"outlines": validates},
            xgrammar_validates=validates,
        )
    assert [r.args[0] for r in caplog.records if r.levelno >= logging.WARNING] == said


def _admits_a_tag(request):
    """In place of the engine's own validation under a backend that compiles
    no structural tag, on a release whose validation names no tag: it
    returns for one."""


def _refuses_a_tag(request):
    """The same on a release whose validation refuses a tag."""
    if request.structured_outputs["structural_tag"]:
        raise ValueError("this backend takes no structural tag")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backend", "validates", "refused"),
    [
        ("outlines", _admits_a_tag, True),
        ("lm-format-enforcer", _admits_a_tag, True),
        ("outlines", _refuses_a_tag, False),
        ("lm-format-enforcer", _refuses_a_tag, False),
        ("outlines", None, False),
        ("lm-format-enforcer", None, False),
        ("guidance", _admits_a_tag, False),
        ("xgrammar", _admits_a_tag, False),
        ("auto", _admits_a_tag, False),
    ],
)
async def test_a_call_tag_is_refused_where_the_engine_admits_one_its_backend_cannot_compile(
    backend, validates, refused
):
    """``outlines`` and ``lm-format-enforcer`` compile no structural tag. An
    engine release whose own validation under the pinned one admits a call's
    tag would fail it at compile: the servicer refuses it as an invalid
    argument that names the backend, and the engine receives nothing. Where
    that validation refuses the tag the request goes on and the engine
    answers it; so it does on a release without that validation and under
    every backend that compiles a tag."""
    request = pb.GenerateRequest(
        request_id="call-tag-test",
        tokenized=pb.TokenizedInput(input_ids=[1, 2]),
        sampling_params=pb.SamplingParams(structural_tag=_CALL_TAG),
    )
    seen = []

    async def generate(**kwargs):
        """Record the constraint the engine is handed."""
        seen.append(kwargs["sampling_params"].structured_outputs)
        if False:
            yield

    async def abort(code, message):
        """Make gRPC validation failures observable to the test."""
        raise _Aborted(code, message)

    handler = _generate()
    engine = SimpleNamespace(
        generate=generate,
        renderer=SimpleNamespace(process_for_engine=lambda prompt, **kwargs: prompt),
        vllm_config=SimpleNamespace(
            ec_transfer_config=None,
            structured_outputs_config=SimpleNamespace(backend=backend),
        ),
    )
    servicer = SimpleNamespace(
        engine=engine,
        # The servicer's own read, the one its constructor makes once.
        _structured_outputs_backend=handler.__globals__["_structured_outputs_backend"](engine),
        _sampling_params_from_proto=_converter(
            validates and {"outlines": validates, "lm-format-enforcer": validates}
        ),
        _tokenization_kwargs_from_proto=lambda _: {},
        _loads=Mock(),
        _notify_kv_transfer_rejected=AsyncMock(),
    )
    context = SimpleNamespace(abort=abort, invocation_metadata=lambda: ())
    if refused:
        with pytest.raises(_Aborted) as exc:
            _ = [reply async for reply in handler(servicer, request, context)]
        code, message = exc.value.args
        assert code is grpc.StatusCode.INVALID_ARGUMENT
        assert f"`{backend}`, the structured-output backend this engine runs" in message
        assert seen == []
    else:
        assert [reply async for reply in handler(servicer, request, context)] == []
        assert seen == [{"structural_tag": _CALL_TAG}]


def test_an_engine_without_the_judge_gets_the_schema_for_an_answer_tag():
    """An engine release that holds no judge of a schema keeps the reading it
    had before a tag carried the bound: under xgrammar, pinned or the
    engine's default, every tag that is a JSON answer's schema alone goes as
    that schema; another backend is not this function's."""
    schema = '{"type":"object"}'
    tag = '{"format":{"type":"json_schema","json_schema":' + schema + ',"max_whitespace_cnt":32}}'
    for backend in ("auto", "xgrammar"):
        assert constrained_decoding.answer_schema_the_engine_judges(tag, backend, None) == schema
    assert constrained_decoding.answer_schema_the_engine_judges(tag, "guidance", None) is None


def test_the_judges_error_reaches_the_debug_log(caplog):
    """Where no error is named as the judge's refusal, an error of whatever
    kind reads as one and the schema goes as the schema; the debug log holds
    the error itself and nothing is said above it."""
    schema = '{"type":"object"}'
    tag = '{"format":{"type":"json_schema","json_schema":' + schema + ',"max_whitespace_cnt":32}}'

    def broken(_plain):
        raise TypeError("an argument the request lacks")

    with caplog.at_level(logging.DEBUG, logger=constrained_decoding.__name__):
        judged = constrained_decoding.answer_schema_the_engine_judges(tag, "xgrammar", broken)
    assert judged == schema
    assert "TypeError('an argument the request lacks')" in caplog.text
    assert [r.levelno for r in caplog.records] == [logging.DEBUG]


@pytest.mark.asyncio
@pytest.mark.parametrize("compile_failure", [False, True])
async def test_a_failed_compile_is_not_notified_as_a_request_the_engine_never_held(compile_failure):
    """The engine core held a request whose grammar it failed to compile; a frontend refusal it did not."""
    client_error = type("VLLMClientError", (Exception,), {})
    failure = client_error(
        "Invalid structured outputs: Invalid range" if compile_failure else "bad"
    )
    trailer = (("smg-constraint-refused", "worker"),)
    request = pb.GenerateRequest(
        request_id="kv",
        tokenized=pb.TokenizedInput(input_ids=[1, 2]),
        kv_transfer_params_json='{"do_remote_prefill":true}',
    )

    class Engine:
        """An engine whose generate() raises before any output."""

        renderer = SimpleNamespace(process_for_engine=lambda prompt, **kwargs: prompt)
        vllm_config = SimpleNamespace(ec_transfer_config=None)

        async def generate(self, **kwargs):
            """Raise the failure."""
            raise failure
            yield  # pragma: no cover

    async def abort(code, message, trailing_metadata=()):
        """End the RPC with an observable status."""
        raise _Aborted(code, message, trailing_metadata)

    servicer = SimpleNamespace(
        engine=Engine(),
        _takes_reasoning_ended=False,
        _structured_outputs_backend="auto",
        _sampling_params_from_proto=lambda *args, **kwargs: SimpleNamespace(
            extra_args=None, logprobs=None, prompt_logprobs=None
        ),
        _tokenization_kwargs_from_proto=lambda _: {},
        _loads=Mock(),
        _notify_kv_transfer_rejected=AsyncMock(),
    )
    context = SimpleNamespace(
        abort=abort, invocation_metadata=lambda: (), send_initial_metadata=AsyncMock()
    )
    generate = _generate(
        VLLMClientError=client_error,
        grpc_code_for=lambda error: grpc.StatusCode.INVALID_ARGUMENT,
        grpc_trailer_for=lambda error: (
            trailer if str(error).startswith("Invalid structured") else ()
        ),
    )
    with pytest.raises(_Aborted) as exc:
        _ = [reply async for reply in generate(servicer, request, context)]
    assert exc.value.args[1:] == (
        (f"grammar: {failure}", trailer) if compile_failure else (str(failure), ())
    )
    servicer._notify_kv_transfer_rejected.assert_awaited_once_with(
        "kv", {"do_remote_prefill": True}, compile_failure
    )
