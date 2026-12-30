# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Exercise the vLLM servicer's sampling-params conversion with real protobufs.

The conversion body executes unchanged, extracted from the servicer source so
the GPU engine is never imported; the engine's parameter constructors are
replaced by capture objects. Missing protobuf dependencies fail collection
instead of skipping.
"""

import ast
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import grpc
import pytest
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from google.protobuf.unknown_fields import UnknownFieldSet
from smg_grpc_proto.generated import vllm_engine_pb2 as proto
from test_vllm_ec_handoff import _Aborted, _generate


class Capture(dict):
    """The keyword arguments a constructor was given."""

    def __init__(self, **kwargs):
        super().__init__(kwargs)


@pytest.fixture(scope="module")
def convert_sampling_params():
    source = (
        Path(__file__).resolve().parents[1] / "smg_grpc_servicer/vllm/servicer.py"
    ).read_text()
    tree = ast.parse(source)
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_sampling_params_from_proto"
    ]
    assert len(matches) == 1
    function = matches[0]
    function.decorator_list = []
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            function,
        ],
        type_ignores=[],
    )
    namespace = {
        "UnknownFieldSet": UnknownFieldSet,
        "SamplingParams": Capture,
        "StructuredOutputsParams": Capture,
        "RequestOutputKind": SimpleNamespace(DELTA="delta", FINAL_ONLY="final_only"),
    }
    exec(compile(ast.fix_missing_locations(module), "vllm-servicer", "exec"), namespace)
    return namespace["_sampling_params_from_proto"]


@pytest.fixture
def convert(convert_sampling_params):
    return partial(convert_sampling_params, SimpleNamespace(_supports_thinking_token_budget=True))


def sampling(seed, n):
    params = proto.SamplingParams(temperature=1.0, max_tokens=256, n=n)
    if seed is not None:
        params.seed = seed
    return params


@pytest.mark.parametrize(
    ("seed", "engine_seed"),
    [
        (0, 0),
        (42, 42),
        (2**31 - 1, 2**31 - 1),
        (-1, 2**32 - 1),
        (-2, 2**32 - 2),
        (-(2**31), 2**31),
    ],
)
def test_seed_reaches_the_engine_as_the_unsigned_word(convert, seed, engine_seed):
    """The engine reads a seed of -1 as "no seed" and, for n > 1, derives each
    child's seed as the base plus the child's index, so a negative base in
    [-n, -2] left one child unseeded: the base reaches the engine in its
    unsigned form, never negative, and no child's seed can be -1."""
    result = convert(sampling(seed, n=2))
    assert result["seed"] == engine_seed
    assert result["n"] == 2
    assert all(result["seed"] + index != -1 for index in range(result["n"]))


def test_no_seed_stays_none(convert):
    result = convert(sampling(None, n=1))
    assert result["seed"] is None


@pytest.mark.parametrize(
    ("supported", "budget"), [(False, None), (True, None), (True, 0), (True, 7)]
)
def test_thinking_token_budget_preserves_presence(convert_sampling_params, supported, budget):
    params = sampling(None, n=1)
    if budget is not None:
        params.thinking_token_budget = budget
    args = convert_sampling_params(
        SimpleNamespace(_supports_thinking_token_budget=supported), params
    )
    if budget is None:
        assert "thinking_token_budget" not in args
    else:
        assert args["thinking_token_budget"] == budget


@pytest.mark.parametrize("budget", [None, 0, 64])
def test_legacy_sampling_params_refuse_only_an_explicit_budget(convert, budget):
    file = descriptor_pb2.FileDescriptorProto.FromString(proto.DESCRIPTOR.serialized_pb)
    params = next(msg for msg in file.message_type if msg.name == "SamplingParams")
    field = next(f for f in params.field if f.name == "thinking_token_budget")
    # Keep the synthetic oneof so the other fields keep their indices.
    field.name = "future_option"
    field.number = 1000
    pool = descriptor_pool.DescriptorPool()
    for dependency in proto.DESCRIPTOR.dependencies:
        pool.AddSerializedFile(dependency.serialized_pb)
    pool.Add(file)
    legacy = message_factory.GetMessageClass(
        pool.FindMessageTypeByName(proto.SamplingParams.DESCRIPTOR.full_name)
    )
    sent = sampling(None, n=1)
    if budget is not None:
        sent.thinking_token_budget = budget
    # Another unknown varint (field 31) is harmless.
    received = legacy.FromString(sent.SerializeToString() + bytes.fromhex("f8 01 01"))
    if budget is None:
        assert "thinking_token_budget" not in convert(received)
    else:
        with pytest.raises(ValueError, match="thinking_token_budget"):
            convert(received)


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", [0, 7])
async def test_generate_refuses_unsupported_thinking_budget_before_submit(
    convert_sampling_params, budget
):
    engine = SimpleNamespace(
        generate=Mock(), renderer=SimpleNamespace(process_for_engine=lambda prompt, **_: prompt)
    )
    servicer = SimpleNamespace(
        engine=engine,
        _structured_outputs_backend="auto",
        _supports_thinking_token_budget=False,
        _notify_kv_transfer_rejected=AsyncMock(),
        _loads=Mock(),
    )
    servicer._sampling_params_from_proto = partial(convert_sampling_params, servicer)
    request = proto.GenerateRequest(
        request_id="budget",
        tokenized=proto.TokenizedInput(input_ids=[1, 2]),
        sampling_params=proto.SamplingParams(thinking_token_budget=budget),
    )
    context = SimpleNamespace(abort=AsyncMock(side_effect=_Aborted))
    with pytest.raises(_Aborted):
        _ = [reply async for reply in _generate()(servicer, request, context)]
    context.abort.assert_awaited_once_with(
        grpc.StatusCode.INVALID_ARGUMENT,
        "thinking_token_budget is unsupported by the configured vLLM sampler",
    )
    engine.generate.assert_not_called()
    servicer._loads.submitted.assert_not_called()
    servicer._loads.finished.assert_not_called()
