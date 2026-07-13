# SCM Documentation

SCM has two public paths:

1. Product path: install SCM and attach lifecycle memory to an agent.
2. Research path: inspect the Phase 1-7 system and reproduce the paper evidence.

## Start Here

- [Getting Started](GETTING_STARTED.md): install, demo, Python SDK, REST/MCP.
- [Product Thesis](PRODUCT.md): what makes SCM different from retrieval memory.
- [Product Adoption Plan](PRODUCT_ADOPTION_PLAN.md): the three-phase path from
  embedded release to integrations and managed cloud beta.
- [Architecture](ARCHITECTURE.md): product-level runtime model.
- [Phases](PHASES.md): Phase 1-7 map from the paper to code behavior.
- [Integrations](INTEGRATIONS.md): REST, MCP, SDK, LangChain, and tool schemas.
- [Deployment](DEPLOYMENT.md): local profiles and provider choices.
- [Reproducibility](REPRODUCIBILITY.md): how the July 2026 paper evidence is checked.
- [Artifacts](ARTIFACTS.md): artifact hashes, row counts, and release packaging.

## Advanced

- [API auth](API_AUTH.md): optional hosted/cloud auth mode.
- [Postgres + pgvector](POSTGRES_PGVECTOR.md): production-scale vector backend.
- [Publish runbook](PUBLISH.md): package release checklist.

Older research notes and product brainstorming documents may remain in this
repository for traceability, but the files above are the maintained public
documentation surface for the product-grade SCM release.
