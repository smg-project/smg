# 17. A Kubernetes deployment's argument list: cache-aware with a 256-token block size

Dialect: launcher argv (Kubernetes `args:` list).

## Input

```
- --port
- "30000"
- --prometheus-port
- "29090"
- --policy
- cache_aware
- --block-size
- "256"
- --reasoning-parser
- qwen3
- --tool-call-parser
- qwen3
- --model-alias
- alias=canonical
- --service-discovery
- --selector
- app=engine
- --service-discovery-port
- "8000"
- --worker-startup-timeout-secs
- "1800"
- --enable-trace
- --otlp-traces-endpoint
- http://collector:4317
- --log-json
```

## Expected spec

```yaml
apiVersion: smg.policy/v1
generation: 1
view:
  block_size: 256
profiles:
  encode:
    filter: [healthy, not-overloaded, not-tried]
    score:
      - consistent-hash:
          session_key_keeps_overloaded_owner: true
    pick: best
  prefill:
    filter: [healthy, not-overloaded, has-capacity, not-tried]
    score:
      - warmup-slice: { weight: 8 }
      - prefix-affinity: { weight: 4 }
      - kv-pressure
      - least-load
    pick:
      best: { sample: 16 }
  decode:
    filter: [healthy, not-overloaded, has-room, not-tried]
    score:
      - warmup-slice: { weight: 8 }
      - prefix-affinity: { weight: 4 }
      - kv-pressure
      - least-load
    pick:
      best: { sample: 16 }
  cache_aware:
    filter: [healthy, not-overloaded, not-tried]
    score:
      - warmup-slice: { weight: 8 }
      - prefix-affinity: { weight: 4 }
      - kv-pressure
      - least-load
    pick:
      best: { sample: 16 }
bindings:
  - match: { model: "*" }
    plan: epd
    profile: { encode: encode, prefill: prefill, decode: decode }
  - match: { model: "*" }
    profile: cache_aware
```
