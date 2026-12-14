"""Exercise the servicer's score conversion without loading the engine."""

import ast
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
        and node.name == "_build_output_logprobs"
    ]
    for method in methods:
        method.decorator_list = []
        method.returns = None
        for arg in method.args.args:
            arg.annotation = None
    scope = {"vllm_engine_pb2": vllm_engine_pb2}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), scope)
    return scope["_build_output_logprobs"]


@pytest.mark.parametrize(
    "count,rank,filled",
    [(0, 1, 0), (1, 1, 1), (1, 5, 1), (5, 5, 5), (5, 6, 5), (20, 21, 20), (2, 1, 1), (5, 6, 2)],
)
def test_output_logprobs_keep_each_returned_rank_once(output_scores, count, rank, filled):
    entries = {rank: SimpleNamespace(logprob=-rank, rank=rank)}
    entries.update((i, SimpleNamespace(logprob=-i, rank=i)) for i in range(1, filled + 1))
    scores = output_scores([entries], [rank], count)
    assert list(scores.token_ids) == [rank]
    assert list(scores.token_logprobs) == [-rank]
    if count:
        (row,) = scores.top_logprobs
        expected = list(range(1, filled + 1))
        assert list(row.token_ids) == expected
        assert list(row.values) == [-i for i in expected]
    else:
        assert not scores.top_logprobs


def test_an_outside_sample_tied_at_rank_one_keeps_both_ranks(output_scores):
    entries = {
        3: SimpleNamespace(logprob=-1, rank=1),
        1: SimpleNamespace(logprob=-1, rank=1),
        2: SimpleNamespace(logprob=-1, rank=2),
    }
    scores = output_scores([entries], [3], 2)
    assert list(scores.token_ids) == [3]
    (row,) = scores.top_logprobs
    assert list(row.token_ids) == [1, 2]
