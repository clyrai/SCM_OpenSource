# SCM Memory Product Adoption Plan

SCM Memory will move from a research-backed runtime to a broadly usable
lifecycle-memory product in three controlled phases. The product is for Python
developers building persistent assistants, support agents, research agents,
and autonomous workflows. Ease of adoption must not remove SCM's defining
behavior: consolidation, contradiction handling, adaptive forgetting, schema
discovery, and wake summaries.

## Phase 1: Release the Product Core

Target: days 1-7.

- Ship the embedded Python runtime as `scm-memory==1.0.0`.
- Make `SCM` and `SCMContext` the first-use APIs while keeping existing remote
  and advanced APIs compatible.
- Keep installation local-first: no server, account, SCM URL, or provider key.
- Align the README, package metadata, release notes, paper DOI, artifacts, and
  Docker image with the 1.0 product.
- Publish wheel, source distribution, checksums, and qualification evidence
  through trusted release automation.

Exit gate: a clean environment can install the published wheel and complete
add, search, sleep, wake-summary, forget, and restart-recovery workflows. The
full product qualification report and hosted Python 3.10-3.12 checks pass.

## Phase 2: Integrations and Developer Proof

Target: weeks 2-4.

- Publish focused documentation for embedded Python, LangChain/LangGraph,
  OpenAI Agents, MCP, and remote JavaScript.
- Add a native OpenAI Agents integration while hardening the existing
  LangChain middleware for sync, async, streaming, retry, and concurrency.
- Ship three installed-package reference applications: personal assistant,
  multi-user support agent, and long-running research or coding agent.
- Validate MCP setup for major agent clients and publish the JavaScript REST
  client only after registry access and independent package tests pass.
- Recruit at least three external design partners and capture integration
  failures as product issues and tests.

Exit gate: three external applications complete real add-recall-sleep-wake
workflows without repository-level assistance. Primary examples do not require
localhost or an SCM base URL.

## Phase 3: Lean Managed Cloud Beta

Target: weeks 5-8.

- Deploy a single-region Render stack with a web service, lifecycle worker,
  PostgreSQL, and Valkey under `scm.clyrai.com` and `api.scm.clyrai.com`.
- Move accounts, API keys, encrypted BYOK configuration, usage, quotas, rate
  limits, and sleep scheduling to production shared stores.
- Keep normal cloud code URL-free: `SCMClient(api_key=...)` uses the production
  endpoint, while `base_url` remains an advanced self-hosting override.
- Launch an invite-only pilot for 5-10 developers before public registration.
- Keep model costs BYOK or offline and infrastructure near $50 per month during
  beta. Billing, multi-region deployment, and enterprise SLAs remain out of
  scope.

Exit gate: tenant isolation, key lifecycle, rate limiting, sleep deduplication,
restart recovery, backup restoration, export, deletion, and a 24-hour soak test
pass. Public signup opens after seven pilot days without unresolved P0 or P1
incidents.

## Product Invariants

- The five canonical operations remain `add_memory`, `search_memory`, `sleep`,
  `wake_summary`, and `forget`; `consolidate` is only an alias.
- The model never chooses the application user's identity.
- Retrieved memory is bounded and treated as untrusted data.
- SCM remains useful offline; paid provider credentials are optional.
- The paper is scientific proof, while product messaging leads with usable
  lifecycle outcomes.
