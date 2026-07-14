# Product quality gates

SCM release readiness is decided by executable gates, not by a raw test count.
The default qualification is offline and strips provider, registry, and other
secret-bearing environment variables before starting child processes.

## Run the release gate

```bash
venv/bin/python scripts/run_product_qualification.py
```

For a short local iteration loop:

```bash
venv/bin/python scripts/run_product_qualification.py --fast
```

The full gate emits a machine-readable JSON report under `quality/reports/`.
GitHub Actions uploads the same report as a build artifact.

## Blocking layers

1. Source integrity: compilation, strict request schemas, closed tool schemas,
   version parity, and tracked-file secret scanning.
2. Lifecycle correctness: remember, search, sleep, wake summary, forget, and
   contradiction-aware behavior remain callable without a paid provider.
3. Isolation and concurrency: one engine per user under races, serialized
   same-user access, parallel different-user access, bounded queues, and no
   accepted-write loss during shutdown.
4. Recovery: checksummed atomic snapshots, restart durability, path-safe user
   storage, last-known-good preservation, and corrupt-snapshot quarantine.
5. Security: bounded payloads, no credential echo, safe wildcard CORS,
   authenticated AES-GCM protection for BYOK values, and tenant isolation.
6. Distribution: wheel and sdist validation, clean-venv install outside the
   source tree, embedded `SCM` and LangChain execution without an SCM server,
   packaged resources, `scm doctor`, and offline `scm demo`.
7. Live secondary surfaces: installed REST server, kill/restart recall,
   canonical OpenAPI routes, and a real JavaScript client lifecycle.
8. Regression: the complete local pytest suite must exit zero. Skips remain
   visible and are not counted as passes.
9. Lineage reliability: 25 fresh processes each run 120 contradiction updates;
   every run must retain one current node and return that same ID in retrieval.
10. Attribution safety: credential-free single/shared-agent tests cover awake,
    micro/NREM-like, and deep sleep, source metadata, identity isolation,
    runtime-bound tool identity, and untrusted-memory delimiters.

## Current budgets

- Async add acceptance p99: less than 50 ms in the deterministic fake-engine
  load test.
- REST health probe p95: less than 250 ms in local ASGI qualification.
- Per-user pending ingest count: bounded by `SCM_MAX_PENDING_PER_USER`
  (default 1000), returning HTTP 429 when full.
- Graceful pool shutdown: 30 seconds by default; release tests use explicit
  shorter deadlines and require every accepted write to drain.
- Request body: 1 MiB by default through `SCM_MAX_REQUEST_BYTES`.
- Warm offline embedded add/search and middleware overhead p95: less than
  300 ms, excluding the agent model's own latency.

These tests qualify SCM 1.1's embedded local runtime and PostgreSQL coordination
contract. They do not claim multi-region availability or hosted-service SLOs;
those require deployment infrastructure, traffic replay, network fault
injection, and long-running soak evidence beyond this repository.
