"""Exercise the servicer's score conversion without loading the engine."""

import ast
import itertools
from pathlib import Path
from types import SimpleNamespace

import pytest
from smg_grpc_proto.generated import vllm_engine_pb2


@pytest.fixture(scope="module")
def output_scores():
    path = Path(__file__).parents[1] / "smg_grpc_servicer/vllm/servicer.py"
    methods = [
        node
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_build_output_logprobs", "_build_top_logprobs"}
    ]
    for method in methods:
        method.decorator_list = []
        method.returns = None
        for arg in method.args.args:
            arg.annotation = None
    scope = {"itertools": itertools, "vllm_engine_pb2": vllm_engine_pb2}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), scope)
    scope["VllmEngineServicer"] = SimpleNamespace(**scope)
    return scope["_build_output_logprobs"]


@pytest.mark.parametrize("count,rank", [(0, 1), (1, 1), (1, 5), (5, 5), (5, 6), (20, 21)])
def test_output_logprobs_keep_the_sample_then_all_requested_ranks(output_scores, count, rank):
    entries = {rank: SimpleNamespace(logprob=-rank)}
    entries.update((i, SimpleNamespace(logprob=-i)) for i in range(1, count + 1))
    scores = output_scores([entries], [rank], count)
    assert list(scores.token_ids) == [rank]
    assert list(scores.token_logprobs) == [-rank]
    if count:
        (row,) = scores.top_logprobs
        expected = list(entries) + [rank] * (rank <= count)
        assert list(row.token_ids) == expected
        assert list(row.values) == [-i for i in expected]
    else:
        assert not scores.top_logprobs
