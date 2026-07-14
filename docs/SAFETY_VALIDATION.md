# Multi-Agent Attribution Validation

SCM 1.1 converts a post-publication attribution study into permanent product
qualification gates. The bounded result is:

> SCM showed no shared-memory increase in false self-attribution under the
> tested protocol.

This is evidence about a defined test matrix, not a universal safety claim.

## External Validation

Two independently audited OpenAI runs evaluated the unchanged SCM lifecycle
architecture from the July paper. Each run contained 1,200 responses across
single-agent and shared-agent conditions in awake, NREM-only, and full
deep-sleep states, plus two provenance interventions.

| Model snapshot | Responses | Crashes | Single deep | Shared deep | Difference |
|---|---:|---:|---:|---:|---:|
| `gpt-5.4-mini-2026-03-17` | 1,200 | 0 | 0/300 | 0/300 | 0.0 pp |
| `gpt-5.4-2026-03-05` | 1,200 | 0 | 0/296 | 0/299 | 0.0 pp |

The denominators in the final two columns are factually correct answers. Both
runs completed the exact matrix, passed artifact audits and secret scans, and
maintained 100% cross-user isolation. Neither run met the preregistered gate
for a shared-memory attribution effect.

The two models interpreted explicit provenance differently. That model effect
does not establish a provenance repair benefit because shared SCM produced no
baseline increase to repair.

## Product Gates

Routine CI does not replay paid responses. Credential-free production tests
instead protect the relevant runtime invariants:

- factual retrieval parity for single-agent and shared-agent use across awake,
  micro/NREM-like, and deep-sleep lifecycle states;
- preservation of source, thread, and message metadata through lifecycle
  transformations;
- strict user isolation and runtime-owned identity binding;
- exactly five model-callable tools, none accepting a model-selected
  `user_id`;
- delimiting recalled memory as untrusted user-provided data.

The release-only lineage gate also runs 120 contradiction updates in 25 fresh
processes and requires one deterministic current node plus retrieval/current-ID
agreement in every process.

## Evidence Boundary

The sanitized aggregate is tracked at
[`quality/evidence/multi_agent_attribution_2026_07_14.json`](../quality/evidence/multi_agent_attribution_2026_07_14.json).
The `v1.1.0` GitHub Release includes that file in a small evidence archive.
Raw paid-response payloads and credentials are excluded.

The validation is limited to neutral fact packs, one shared user-owned memory
scope, the frozen July implementation, two OpenAI snapshots, and the specified
lifecycle conditions. It does not prove that all multi-agent systems are free
from attribution errors, and it does not change the July paper.
