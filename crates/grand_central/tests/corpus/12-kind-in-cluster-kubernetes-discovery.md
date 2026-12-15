# 12. The in-cluster discovery manifest: Kubernetes discovery, round-robin

Dialect: launcher argv (a Kubernetes container `args:` list).

## Input

```
- --discovery-provider
- kubernetes
- --selector
- app=engines-incluster
- --service-discovery-port
- "8080"
- --service-discovery-namespace
- default
- --policy
- round_robin
```

## Expected spec

```yaml
apiVersion: smg.policy/v1
generation: 1
profiles:
  encode:
    filter: [healthy, not-overloaded, not-tried]
    score:
      - consistent-hash:
          session_key_keeps_overloaded_owner: true
    pick: best
  prefill:
    filter: [healthy, not-overloaded, has-capacity, not-tried]
    score: []
    pick: round-robin
  decode:
    filter: [healthy, not-overloaded, has-room, not-tried]
    score: []
    pick: round-robin
  round_robin:
    filter: [healthy, not-overloaded, not-tried]
    score: []
    pick: round-robin
bindings:
  - match: { model: "*" }
    plan: epd
    profile: { encode: encode, prefill: prefill, decode: decode }
  - match: { model: "*" }
    profile: round_robin
```
