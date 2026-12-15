# 26. Consistent hashing

Dialect: CLI argv.

## Input

```
smg launch --worker-urls http://worker-a:8000 http://worker-b:8000 http://worker-c:8000 --policy consistent_hashing
```

## Expected spec

```yaml
apiVersion: smg.policy/v1
generation: 1
view:
  routing_key:
    sources:
      - header: x-smg-routing-key
      - header: x-forwarded-for
        client: true
      - header: cookie
        client: true
      - header: x-smg-target-worker
        target: true
profiles:
  consistent_hashing:
    filter: [healthy, not-overloaded, not-tried]
    score:
      - consistent-hash:
          session_key_keeps_overloaded_owner: true
    pick: best
bindings:
  - match: { model: "*" }
    profile: consistent_hashing
```
