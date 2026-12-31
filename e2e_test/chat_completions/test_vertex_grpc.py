"""Vertex AI's gRPC method ``PredictionService.ChatCompletions`` on the gateway's port.

The method wraps a ``/v1/chat/completions`` request: its JSON goes in ``http_body`` and the
answer comes back in ``google.api.HttpBody`` messages, one for an answer and one per server-sent
event for ``"stream": true``. A call has the HTTP route's rules and answers, so the answer and the
refusal are compared with the same request over HTTP. A request that names no model gets the
gateway's only model, a rule of the method's own. The gateway writes the events of a gRPC worker's
answer and relays those of an HTTP worker as the engine wrote them, so a class runs behind each.

The messages are written and read on the wire here: the method's request message is defined in
``google-cloud-aiplatform`` alone, and generated code for the others would have to match the
protobuf runtime that each engine's environment pins.

Usage:
    E2E_RUNTIME=sglang E2E_ENGINE=sglang pytest e2e_test/chat_completions/test_vertex_grpc.py -v
    E2E_RUNTIME=mock E2E_ENGINE=mock pytest e2e_test/chat_completions/test_vertex_grpc.py -v
"""

from __future__ import annotations

import json

import grpc
import httpx
import pytest
from infra import ConnectionMode, get_connection_mode_override

_SERVICE = "/google.cloud.aiplatform.v1beta1.PredictionService"
_ENDPOINT = b"projects/e2e/locations/local/endpoints/smg"
_QUESTION = [{"role": "user", "content": "What is the capital of France? Answer in a few words."}]
_ANSWER = "The capital of France is Paris."


def _varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _field(number: int, payload: bytes) -> bytes:
    """A length-delimited field: a string, bytes or a message."""
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def _read_varint(data: bytes, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[at]
        value |= (byte & 0x7F) << shift
        at, shift = at + 1, shift + 7
        if byte < 0x80:
            return value, at


def _fields(message: bytes) -> dict[int, list]:
    """The fields of a message by number: a varint as an int, the length-delimited as bytes."""
    found: dict[int, list] = {}
    at = 0
    while at < len(message):
        key, at = _read_varint(message, at)
        value: int | bytes
        if key & 7 == 0:
            value, at = _read_varint(message, at)
        elif key & 7 == 2:
            length, at = _read_varint(message, at)
            if length > len(message) - at:
                raise AssertionError(f"field {key >> 3} holds {length} bytes, the message fewer")
            value, at = message[at : at + length], at + length
        else:
            raise AssertionError(f"wire type {key & 7} in field {key >> 3}")
        found.setdefault(key >> 3, []).append(value)
    return found


def _first(fields: dict[int, list], number: int) -> bytes:
    """A string or bytes field; proto3 leaves an empty one off the wire."""
    return fields.get(number, [b""])[0]


def _call(gateway, body: dict, method: str = "ChatCompletions") -> list[tuple[str, bytes]]:
    """Each message of the answer as ``(content_type, data)``."""
    http_body = _field(1, b"application/json") + _field(2, json.dumps(body).encode())
    request = _field(1, _ENDPOINT) + _field(2, http_body)
    with grpc.insecure_channel(gateway.base_url.removeprefix("http://")) as channel:
        answer = channel.unary_stream(f"{_SERVICE}/{method}")(request, timeout=120)
        messages = [_fields(message) for message in answer]
    return [(_first(message, 1).decode(), _first(message, 2)) for message in messages]


def _error_info(error: grpc.RpcError) -> dict[str, str]:
    """The metadata of the ``google.rpc.ErrorInfo`` in the status of a refused call."""
    status = dict(error.trailing_metadata() or ())["grpc-status-details-bin"]
    for packed in _fields(status).get(3, []):
        detail = _fields(packed)
        if _first(detail, 1).endswith(b"/google.rpc.ErrorInfo"):
            entries = map(_fields, _fields(_first(detail, 2)).get(3, []))
            return {_first(entry, 1).decode(): _first(entry, 2).decode() for entry in entries}
    raise AssertionError(f"no ErrorInfo in the status of {error.code()}")


def _chat(gateway, body: dict) -> httpx.Response:
    return httpx.post(f"{gateway.base_url}/v1/chat/completions", json=body, timeout=120)


class _VertexChatBehavior:
    """The method answers as ``/v1/chat/completions`` does, in its envelope.

    On the mock engine each case states the model's answer before each request that reaches a
    worker (``mock_answers``, a no-op on a real engine).
    """

    def test_an_answer_is_one_message_with_the_json_of_the_route(self, setup_backend, mock_answers):
        _, model, _, gateway = setup_backend
        body = {"model": model, "messages": _QUESTION, "temperature": 0, "max_tokens": 32}
        mock_answers.enqueue(_ANSWER)
        over_http = _chat(gateway, body)
        assert over_http.status_code == 200, over_http.text
        mock_answers.enqueue(_ANSWER)
        [(content_type, data)] = _call(gateway, body)

        assert content_type.startswith("application/json")
        answer, expected = json.loads(data), over_http.json()
        assert answer["object"] == "chat.completion"
        assert answer["model"] == expected["model"]
        assert answer["choices"][0]["message"]["role"] == "assistant"
        assert answer["choices"][0]["message"]["content"]
        if mock_answers.active:
            assert answer["choices"][0]["message"]["content"] == _ANSWER
        # The same prompt, rendered and counted alike.
        assert answer["usage"]["prompt_tokens"] == expected["usage"]["prompt_tokens"]

    def test_a_stream_is_one_message_per_event_up_to_done(self, setup_backend, mock_answers):
        _, model, _, gateway = setup_backend
        body = {
            "model": model,
            "messages": _QUESTION,
            "temperature": 0,
            "max_tokens": 32,
            "stream": True,
        }
        mock_answers.enqueue(_ANSWER)
        messages = _call(gateway, body)

        assert messages, "the call ended without a message"
        events = []
        for content_type, data in messages:
            assert content_type.startswith("text/event-stream"), content_type
            event = data.decode().replace("\r\n", "\n")
            # One event a message, which its blank line ends; a keepalive is a comment alone.
            assert event.endswith("\n\n") and "\n\n" not in event[:-2], repr(event)
            if not all(line.startswith(":") for line in event[:-2].split("\n")):
                assert event.startswith("data:"), repr(event)
                events.append(event.strip())
        assert events[-1] == "data: [DONE]" == messages[-1][1].decode().strip()
        chunks = [json.loads(event.removeprefix("data:")) for event in events[:-1]]
        choices = [chunk["choices"][0] for chunk in chunks if chunk["choices"]]
        text = "".join(choice["delta"].get("content") or "" for choice in choices)
        assert text
        reasons = [choice["finish_reason"] for choice in choices if choice.get("finish_reason")]
        assert reasons and reasons[-1] in ("stop", "length"), reasons
        if mock_answers.active:
            assert text == _ANSWER

    def test_a_request_that_names_no_model_gets_the_only_one_served(
        self, setup_backend, mock_answers
    ):
        _, _, _, gateway = setup_backend
        mock_answers.enqueue(_ANSWER)
        [(_, data)] = _call(gateway, {"model": "", "messages": _QUESTION, "max_tokens": 16})

        assert json.loads(data)["choices"][0]["message"]["content"]

    def test_a_refusal_ends_the_call_with_the_status_of_the_routes(self, setup_backend):
        _, model, _, gateway = setup_backend
        body = {"model": model, "messages": _QUESTION, "temperature": 2.5}
        over_http = _chat(gateway, body)
        assert over_http.status_code == 400, over_http.text
        with pytest.raises(grpc.RpcError) as refused:
            _call(gateway, body)

        assert refused.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        info = _error_info(refused.value)
        assert info["http_status"] == "400"
        assert info.get("param") == over_http.json()["error"].get("param")

    def test_another_method_of_the_service_is_unimplemented(self, setup_backend):
        _, model, _, gateway = setup_backend
        with pytest.raises(grpc.RpcError) as refused:
            _call(gateway, {"model": model, "messages": _QUESTION}, method="RawPredict")

        assert refused.value.code() == grpc.StatusCode.UNIMPLEMENTED
        # A path the gateway does not route is a 404, which grpcio reads as UNIMPLEMENTED too.
        assert refused.value.details() == "RawPredict is not served"


@pytest.mark.engine("sglang", "vllm", "trtllm", "tokenspeed", "mock")
@pytest.mark.gpu(1)
@pytest.mark.model(
    "meta-llama/Llama-3.1-8B-Instruct", mock="RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8"
)
@pytest.mark.gateway(reuse=True, extra_args=["--history-backend", "memory"])
@pytest.mark.parametrize("setup_backend", ["grpc"], indirect=True)
class TestVertexChatCompletions(_VertexChatBehavior):
    """Behind gRPC workers, whose answers the gateway writes."""


@pytest.mark.engine("sglang", "vllm", "mock")
@pytest.mark.gpu(1)
@pytest.mark.model("meta-llama/Llama-3.2-1B-Instruct", mock="RedHatAI/Llama-3.2-1B-Instruct-FP8")
@pytest.mark.skipif(
    get_connection_mode_override() not in (None, ConnectionMode.HTTP),
    reason="an HTTP worker's events have no counterpart on another wire",
)
@pytest.mark.parametrize("setup_backend", ["http"], indirect=True)
class TestVertexChatCompletionsHttpWorkers(_VertexChatBehavior):
    """Behind HTTP workers, whose events the gateway relays as the engine wrote them."""
