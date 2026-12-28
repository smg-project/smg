"""A release without the encode-dispatch failure notice (SGLang 0.5.19)."""

import sys
from types import ModuleType

import pytest

msgspec = pytest.importorskip("msgspec")
pytest.importorskip("zmq")
from smg_grpc_servicer.sglang import compat  # noqa: E402
from smg_grpc_servicer.sglang import zmq_msgpack as wire  # noqa: E402


class TokenizedGenerateReqInput(msgspec.Struct, tag=True, array_like=True):
    rid: str
    cache_salt: str | None = None


class TokenizedEmbeddingReqInput(msgspec.Struct, tag=True, array_like=True):
    rid: str
    dimensions: int | None = None


class SamplingParams(msgspec.Struct, array_like=True):
    max_new_tokens: int | None = None


class MultimodalDataItem(msgspec.Struct, array_like=True):
    modality: str = ""


class MultimodalProcessorOutput(msgspec.Struct, array_like=True):
    mm_items: list = []


@pytest.fixture
def release_without_the_notice(monkeypatch):
    """SGLang 0.5.19's modules, as far as the plugin reads them."""

    def module(name, **attributes):
        fake = ModuleType(name)
        fake.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, fake)

    module(
        "sglang.srt.managers.io_struct",
        TokenizedGenerateReqInput=TokenizedGenerateReqInput,
        TokenizedEmbeddingReqInput=TokenizedEmbeddingReqInput,
    )
    module("sglang.srt.sampling.sampling_params", SamplingParams=SamplingParams)
    module(
        "sglang.srt.utils.msgpack_utils",
        dec_hook=lambda tp, obj: obj,
        ext_hook=lambda code, data: data,
    )
    module("torch")
    monkeypatch.setattr(wire, "_DEC_ADD", None)
    monkeypatch.setattr(
        compat,
        "get_multimodal_types",
        lambda: (None, MultimodalDataItem, MultimodalProcessorOutput),
    )


@pytest.mark.usefixtures("release_without_the_notice")
def test_the_ready_response_leaves_out_a_notice_the_release_lacks():
    layouts = wire.request_layouts()
    assert "EncoderDispatchErrorReq" not in layouts
    assert layouts["TokenizedGenerateReqInput"] == ["rid", "cache_salt"]
    assert layouts["TokenizedEmbeddingReqInput"] == ["rid", "dimensions"]


@pytest.mark.usefixtures("release_without_the_notice")
def test_the_add_decoder_reads_both_requests_without_the_notice():
    decoder = wire._RequestDecoder()
    for request in [TokenizedGenerateReqInput("r1", "salt"), TokenizedEmbeddingReqInput("e1", 8)]:
        assert decoder.decode([b"\x00", msgspec.msgpack.encode(request)]) == request
