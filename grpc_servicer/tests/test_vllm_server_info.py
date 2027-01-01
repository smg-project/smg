"""Exercise the actual metadata handler without importing vLLM or torch."""

import ast
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from smg_grpc_proto import vllm_engine_pb2
from smg_grpc_proto.generated import common_pb2
from smg_grpc_servicer import constrained_decoding
from smg_grpc_servicer.vllm import model_info
from smg_grpc_servicer.vllm.scheduler_loads import build_loads_response, managed_ranks

_SERVICER = Path(__file__).parents[1] / "smg_grpc_servicer" / "vllm" / "servicer.py"


def _server_info_method(response_type):
    # Execute the real RPC body, as in test_sglang_kv_events, so removing its
    # response assignment fails this test even if server_facts stays correct.
    tree = ast.parse(_SERVICER.read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "VllmEngineServicer"
    )
    method = next(
        n for n in cls.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "GetServerInfo"
    )
    method.returns = None
    for arg in method.args.args:
        arg.annotation = None
    namespace = {
        "vllm_engine_pb2": SimpleNamespace(GetServerInfoResponse=response_type),
        "server_facts": model_info.server_facts,
        "managed_ranks": managed_ranks,
        "mm_device_do_normalize": model_info.mm_device_do_normalize,
        "mm_item_limits": model_info.mm_item_limits,
        "engine_reasoning_parser": model_info.engine_reasoning_parser,
        "constrained_decoding_start": model_info.constrained_decoding_start,
        "tag_vocabulary": model_info.tag_vocabulary,
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(_SERVICER), "exec"), namespace)
    return namespace["GetServerInfo"]


def _response_type(legacy):
    """Build either wire schema regardless of the installed proto version."""
    descriptor = descriptor_pb2.FileDescriptorProto.FromString(
        vllm_engine_pb2.DESCRIPTOR.serialized_pb
    )
    response = next(m for m in descriptor.message_type if m.name == "GetServerInfoResponse")
    field = next((f for f in response.field if f.name == "multimodal_encoder_dtype"), None)
    if legacy and field is not None:
        response.field.remove(field)
    elif not legacy and field is None:
        response.field.add(
            name="multimodal_encoder_dtype",
            number=22,
            label=descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL,
            type=descriptor_pb2.FieldDescriptorProto.TYPE_STRING,
        )
    pool = descriptor_pool.DescriptorPool()
    pool.AddSerializedFile(common_pb2.DESCRIPTOR.serialized_pb)
    pool.Add(descriptor)
    return message_factory.GetMessageClass(
        pool.FindMessageTypeByName("vllm.grpc.engine.GetServerInfoResponse")
    )


@pytest.mark.parametrize("installed_legacy", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        ("torch.bfloat16", "bfloat16"),
        ("torch.float16", "float16"),
        ("torch.float32", "float32"),
        ("torch.float64", ""),
        (None, ""),
    ],
)
def test_get_server_info_reports_encoder_dtype_with_current_and_legacy_protos(
    monkeypatch, installed_legacy, legacy, dtype, expected
):
    """The handler works with both schemas, even when only old stubs are installed."""
    if installed_legacy:
        monkeypatch.setattr(vllm_engine_pb2, "DESCRIPTOR", _response_type(True).DESCRIPTOR.file)
    response_type = _response_type(legacy)
    model_config = SimpleNamespace(dtype=dtype, is_multimodal_model=False)
    config = SimpleNamespace(
        model_config=model_config, parallel_config=SimpleNamespace(data_parallel_size=1)
    )
    servicer = SimpleNamespace(
        engine=SimpleNamespace(vllm_config=config), _mm_processor=None, _mm_encoder_budget=0
    )
    info = asyncio.run(_server_info_method(response_type)(servicer, None, None))
    assert info.model_dtype == (dtype or "")
    if legacy:
        assert "multimodal_encoder_dtype" not in info.DESCRIPTOR.fields_by_name
    else:
        assert info.multimodal_encoder_dtype == expected


def _response_type_without(*names):
    """The installed wire schema minus the named fields (an older servicer package)."""
    descriptor = descriptor_pb2.FileDescriptorProto.FromString(
        vllm_engine_pb2.DESCRIPTOR.serialized_pb
    )
    response = next(m for m in descriptor.message_type if m.name == "GetServerInfoResponse")
    for name in names:
        field = next((f for f in response.field if f.name == name), None)
        if field is not None:
            response.field.remove(field)
    pool = descriptor_pool.DescriptorPool()
    pool.AddSerializedFile(common_pb2.DESCRIPTOR.serialized_pb)
    pool.Add(descriptor)
    return message_factory.GetMessageClass(
        pool.FindMessageTypeByName("vllm.grpc.engine.GetServerInfoResponse")
    )


@pytest.mark.parametrize("legacy", [False, True])
def test_get_server_info_reports_where_the_engine_starts_a_grammar(legacy):
    """The handler sets the reasoning-parser facts off the structured-outputs config when the
    schema carries the fields, and leaves them alone (no error) under an older schema."""
    response_type = (
        _response_type_without("engine_reasoning_parser", "constrained_decoding_start")
        if legacy
        else _response_type(False)
    )
    model_config = SimpleNamespace(dtype="torch.bfloat16", is_multimodal_model=False)
    config = SimpleNamespace(
        model_config=model_config,
        parallel_config=SimpleNamespace(data_parallel_size=1),
        structured_outputs_config=SimpleNamespace(
            reasoning_parser="deepseek_r1", enable_in_reasoning=False
        ),
    )
    servicer = SimpleNamespace(
        engine=SimpleNamespace(vllm_config=config), _mm_processor=None, _mm_encoder_budget=0
    )
    info = asyncio.run(_server_info_method(response_type)(servicer, None, None))
    if legacy:
        assert "constrained_decoding_start" not in info.DESCRIPTOR.fields_by_name
    else:
        assert info.engine_reasoning_parser == "deepseek_r1"
        assert info.constrained_decoding_start == "after_reasoning"


@pytest.mark.parametrize(
    ("backend", "installed", "label"),
    [
        ("xgrammar", "0.1.32", "older"),
        ("xgrammar", "0.1.33", "older"),
        ("xgrammar", "0.1.34", ""),
        ("xgrammar", "0.2.7", "xgrammar-0.2.7"),
        ("guidance", "0.1.32", ""),
        ("auto", "0.1.32", "older"),
        ("auto", "0.2.7", ""),
    ],
)
def test_get_server_info_reports_the_structural_tag_vocabulary(
    monkeypatch, backend, installed, label
):
    """The handler reports the vocabulary the engine's xgrammar takes, as the Rust launcher does,
    and nothing for a backend that runs no xgrammar or, under `auto`, may run none."""
    monkeypatch.setattr(constrained_decoding, "installed_xgrammar_version", lambda: installed)
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype="torch.bfloat16", is_multimodal_model=False),
        parallel_config=SimpleNamespace(data_parallel_size=1),
        structured_outputs_config=SimpleNamespace(
            backend=backend, reasoning_parser="", enable_in_reasoning=False
        ),
    )
    servicer = SimpleNamespace(
        engine=SimpleNamespace(vllm_config=config), _mm_processor=None, _mm_encoder_budget=0
    )
    info = asyncio.run(_server_info_method(_response_type(False))(servicer, None, None))
    assert info.structural_tag_vocabulary == label


@pytest.mark.parametrize("legacy", [False, True])
def test_get_server_info_reports_the_engines_encoder_budget(legacy):
    """The handler advertises the encoder budget the servicer derived at start when the
    schema carries the field, leaves it alone (no error) under an older schema, and sets
    nothing for an engine without one (a text model)."""
    response_type = _response_type_without("mm_encoder_budget") if legacy else _response_type(False)
    model_config = SimpleNamespace(dtype="torch.bfloat16", is_multimodal_model=False)
    config = SimpleNamespace(
        model_config=model_config, parallel_config=SimpleNamespace(data_parallel_size=1)
    )
    servicer = SimpleNamespace(
        engine=SimpleNamespace(vllm_config=config), _mm_processor=None, _mm_encoder_budget=192000
    )
    info = asyncio.run(_server_info_method(response_type)(servicer, None, None))
    if legacy:
        assert "mm_encoder_budget" not in info.DESCRIPTOR.fields_by_name
        return
    assert info.mm_encoder_budget == 192000
    servicer._mm_encoder_budget = 0
    info = asyncio.run(_server_info_method(response_type)(servicer, None, None))
    assert info.mm_encoder_budget == 0


@pytest.mark.parametrize("legacy", [False, True])
def test_get_server_info_reports_the_cache_partition_fields(legacy):
    """The handler names the field Generate reads, and leaves an older schema alone."""
    missing = ("cache_partition_fields",) if legacy else ()
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype="torch.bfloat16", is_multimodal_model=False),
        parallel_config=SimpleNamespace(data_parallel_size=1),
    )
    servicer = SimpleNamespace(
        engine=SimpleNamespace(vllm_config=config), _mm_processor=None, _mm_encoder_budget=0
    )
    handler = _server_info_method(_response_type_without(*missing))
    info = asyncio.run(handler(servicer, None, None))
    assert getattr(info, "cache_partition_fields", None) == (None if legacy else "cache_salt")


@pytest.mark.parametrize("ranks", [[0], [1], [0, 1], []])
def test_ec_addresses_preserve_managed_global_rank_slots(monkeypatch, ranks):
    """External DP advertises only its own rank without renumbering DP-aware slots."""
    monkeypatch.setitem(
        sys.modules,
        "vllm.utils.network_utils",
        SimpleNamespace(make_zmq_path=lambda scheme, host, port: f"{scheme}://{host}:{port}"),
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype="torch.float16", is_multimodal_model=False),
        parallel_config=SimpleNamespace(data_parallel_size=2, tensor_parallel_size=4),
        ec_transfer_config=SimpleNamespace(
            is_ec_consumer=True,
            ec_connector="ECMooncakeConnector",
            ec_role="ec_consumer",
            ec_ip="127.0.0.1",
            ec_port=9000,
        ),
    )
    servicer = SimpleNamespace(
        engine=SimpleNamespace(
            vllm_config=config, logger_manager=SimpleNamespace(engine_indexes=ranks)
        ),
        _mm_processor=None,
        _mm_encoder_budget=0,
    )
    info = asyncio.run(
        _server_info_method(vllm_engine_pb2.GetServerInfoResponse)(servicer, None, None)
    )
    assert info.ec_connector == "ECMooncakeConnector"
    assert info.ec_role == "ec_consumer"
    assert list(info.ec_zmq_addrs) == [
        f"tcp://127.0.0.1:{9000 + rank * 4}" if rank in ranks else "" for rank in range(2)
    ]


@pytest.mark.parametrize(
    ("ranks", "via_core", "expected_managed", "expected_verified"),
    [
        ([0, 1], False, 2, True),
        ([2, 3], True, 2, True),
        ([0, 1, 2, 3], False, 4, True),
        ([3], False, 1, True),
        (None, False, 0, False),
    ],
)
def test_multi_frontend_server_info_keeps_cluster_dp_and_loads_reports_managed_ranks(
    ranks, via_core, expected_managed, expected_verified
):
    """GetServerInfo keeps cluster DP width for KV engine IDs; GetLoads reports local ranks."""
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype="torch.bfloat16", is_multimodal_model=False),
        parallel_config=SimpleNamespace(data_parallel_size=4),
        scheduler_config=SimpleNamespace(max_num_seqs=64),
        kv_transfer_config=SimpleNamespace(
            kv_connector="MooncakeConnector",
            kv_role="kv_producer",
            engine_id="eng-1",
        ),
    )
    engine = SimpleNamespace(vllm_config=config)
    if ranks is not None:
        if via_core:
            engine.engine_core = SimpleNamespace(engine_ranks_managed=ranks)
        else:
            engine.logger_manager = SimpleNamespace(engine_indexes=ranks)
    servicer = SimpleNamespace(engine=engine, _mm_processor=None, _mm_encoder_budget=0)
    info = asyncio.run(
        _server_info_method(vllm_engine_pb2.GetServerInfoResponse)(servicer, None, None)
    )
    assert info.data_parallel_size == 4
    assert info.max_num_seqs == 64
    assert info.kv_engine_id == "eng-1"
    loads = build_loads_response(engine, vllm_engine_pb2.GetLoadsRequest())
    assert loads.dp_rank_count == expected_managed
    assert loads.dp_rank_count_verified is expected_verified
