# smg-grpc-proto

[![PyPI](https://img.shields.io/pypi/v/smg-grpc-proto)](https://pypi.org/project/smg-grpc-proto/)
[![Python](https://img.shields.io/pypi/pyversions/smg-grpc-proto)](https://pypi.org/project/smg-grpc-proto/)

Protocol Buffer definitions for [SMG](https://github.com/smg-project/smg) (Shepherd Model Gateway) gRPC services.

This package provides pre-compiled Python gRPC stubs for:
- **SGLang** scheduler service (`sglang_scheduler.proto`)
- **SGLang** encoder service (`sglang_encoder.proto`)
- **vLLM** engine service (`vllm_engine.proto`)
- **TensorRT-LLM** service (`trtllm_service.proto`)
- **Realtime** optional bidirectional service (`realtime.proto`)

## Installation

```bash
pip install smg-grpc-proto
```

Requires `grpcio>=1.81.1` and `protobuf>=6.33.5`: the versions the generated modules were
built with (an older protobuf runtime refuses to import them).

## Usage

```python
from smg_grpc_proto import sglang_scheduler_pb2, sglang_scheduler_pb2_grpc
from smg_grpc_proto import sglang_encoder_pb2, sglang_encoder_pb2_grpc
from smg_grpc_proto import vllm_engine_pb2, vllm_engine_pb2_grpc
from smg_grpc_proto import trtllm_service_pb2, trtllm_service_pb2_grpc
```

## Proto Source

The proto source files live in [`crates/grpc_client/proto/`](https://github.com/smg-project/smg/tree/main/crates/grpc_client/proto) in the SMG repository, and the messages every engine shares (`common.proto`) in [`crates/worker/proto/`](https://github.com/smg-project/smg/tree/main/crates/worker/proto). Python stubs are generated at build time using `grpcio-tools` and shipped in the wheel.

## Development

To install in editable mode from the repo root:

```bash
pip install -e crates/grpc_client/python/
```

For CI or environments where symlinks don't work:

```bash
rm -rf crates/grpc_client/python/smg_grpc_proto/proto
mkdir -p crates/grpc_client/python/smg_grpc_proto/proto
cp crates/grpc_client/proto/*.proto crates/worker/proto/*.proto crates/grpc_client/python/smg_grpc_proto/proto/
pip install -e crates/grpc_client/python/
```

### Testing proto changes on a remote GPU machine

After editing `.proto` files locally, build a wheel and install it in the remote environment (e.g. vLLM):

```bash
# 1. Build wheel (regenerates Python stubs from latest .proto files)
cd crates/grpc_client/python
# Copy proto files into the package tree (the repo uses symlinks, which
# won't survive wheel packaging)
rm -rf smg_grpc_proto/proto
mkdir -p smg_grpc_proto/proto
cp ../proto/*.proto ../../worker/proto/*.proto smg_grpc_proto/proto/
pip wheel . --no-deps -w dist/

# 2. Copy to remote
scp dist/smg_grpc_proto-*.whl remote-gpu:/tmp/

# 3. Install on remote (into vLLM's env or whichever env needs it)
pip install --force-reinstall /tmp/smg_grpc_proto-*.whl
```

No import changes are needed on the remote side — vLLM already imports from `smg_grpc_proto`.

## License

[MITNC-1.0](LICENSE). NVIDIA's `trtllm_service.proto` retains its
[Apache 2.0 license](LICENSE-APACHE).
