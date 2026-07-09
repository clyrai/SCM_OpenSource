# Publish Runbook

This runbook publishes the Python and JavaScript product packages after CI and
fresh-install smoke tests pass.

## Current Package Targets

| Registry | Package | Target version |
|---|---|---|
| PyPI | `scm-memory` | `0.9.1` |
| npm | `scm-memory` | `0.9.1` |

Never publish a version until the branch has passed CI, installed-wheel smoke,
REST smoke, JS tests, and tracked-file secret scan.

## PyPI

The GitHub workflow is manual because trusted publishing must match:

- repository: `clyrai/SCM_OpenSource`
- workflow: `.github/workflows/release.yml`
- environment: `pypi-release`

If trusted publishing is configured, run the manual workflow for the target
tag/version. If using local `twine`, keep the token outside the repo.

Local verification before upload:

```bash
rm -rf dist build *.egg-info
python -m build --wheel --sdist
twine check dist/*

rm -rf /tmp/scm-pypi-smoke
python -m venv /tmp/scm-pypi-smoke
/tmp/scm-pypi-smoke/bin/pip install dist/scm_memory-*.whl
cd /tmp
/tmp/scm-pypi-smoke/bin/scm doctor
/tmp/scm-pypi-smoke/bin/scm demo --dry-run
/tmp/scm-pypi-smoke/bin/python - <<'PY'
from scm import SCMClient, SCMEngine
engine = SCMEngine(session_id="publish-smoke", sandbox=True, offline=True)
assert engine.add_memory("Alice is allergic to peanuts.")["ok"]
assert engine.search_memory("what should Alice avoid?")["ok"]
assert SCMClient(user_id="publish-smoke").user_id == "publish-smoke"
PY
```

Publish only after the smoke passes:

```bash
twine upload dist/*
```

Verify from the registry:

```bash
rm -rf /tmp/scm-registry-smoke
python -m venv /tmp/scm-registry-smoke
/tmp/scm-registry-smoke/bin/pip install scm-memory==0.9.1
/tmp/scm-registry-smoke/bin/scm doctor
```

## npm

First verify the package contents:

```bash
cd sdk/js
npm test
npm pack --dry-run
```

Publish:

```bash
npm publish --access=public
```

Verify:

```bash
rm -rf /tmp/scm-npm-smoke
mkdir -p /tmp/scm-npm-smoke
cd /tmp/scm-npm-smoke
npm init -y
npm install scm-memory
node --input-type=module -e 'import { SCM } from "scm-memory"; console.log(new SCM({ userId: "smoke" }).userId)'
```

## Release Checklist

- [ ] Version bumped in `pyproject.toml`.
- [ ] Version bumped in `sdk/js/package.json`.
- [ ] CHANGELOG entry added.
- [ ] `git diff --check` passes.
- [ ] Focused Python tests pass.
- [ ] Wheel and sdist build.
- [ ] Installed-wheel smoke passes outside the repo.
- [ ] REST five-tool smoke passes.
- [ ] JS tests and `npm pack --dry-run` pass.
- [ ] Tracked-file secret scan passes.
- [ ] GitHub release/tag created.
- [ ] PyPI package installed from registry.
- [ ] npm package installed from registry.

The paper push remains gated until the product front door, install paths, and
demo flow are real.
