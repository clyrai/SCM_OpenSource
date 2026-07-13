# Publishing SCM

SCM publishes only from a clean release commit after the product qualification
report says `ready_for_release: true`. Registry credentials must never be
passed as CLI arguments, committed to the repository, pasted into chat, or
included in screenshots.

## Target Version

| Registry | Package | Version |
|---|---|---|
| PyPI | `scm-memory` | `1.0.0` |
| npm | `scm-memory` | `1.0.0` (publish only after registry access is fixed) |

The following values must match before a tag is created:

- `pyproject.toml`
- `sdk/js/package.json`
- `src/version.py`
- `CHANGELOG.md`
- Git tag `v1.0.0`

## Qualification Gate

```bash
venv/bin/python scripts/run_product_qualification.py \
  --output /tmp/scm-v1.0.0-qualification.json
```

Do not publish if this exits nonzero, reports blockers, or skips a required
step. The gate runs the full test suite, builds wheel and sdist artifacts,
installs the wheel in a clean environment, proves plain Python and LangChain
work without an SCM server, verifies lifecycle restart durability, exercises
the secondary REST/JavaScript path, audits dependencies, and scans tracked
files for secrets.

## PyPI

The release workflow uses PyPI trusted publishing. Configure PyPI to trust:

- repository: `clyrai/SCM_OpenSource`
- workflow: `.github/workflows/release.yml`
- environment: `pypi-release`

After the merged release commit passes qualification and CI:

```bash
git tag v1.0.0
git push public v1.0.0
```

The tag workflow reruns qualification, validates tag/version parity, builds
fresh artifacts, runs `twine check`, and publishes only after those gates pass.
The GitHub Release receives the wheel, source distribution, and `SHA256SUMS`.
Release reruns first check whether the exact package version already exists on
PyPI. An existing version skips only the immutable upload; new versions still
require the configured trusted publisher.

Verify the registry package from a new environment:

```bash
python3 -m venv /tmp/scm-pypi-check
/tmp/scm-pypi-check/bin/pip install "scm-memory[langchain]==1.0.0"
SCM_DATA_DIR=/tmp/scm-pypi-data /tmp/scm-pypi-check/bin/scm doctor
/tmp/scm-pypi-check/bin/python -c \
  "from scm import SCM; m=SCM(user_id='release-check'); m.add_memory('SCM is embedded.'); print(m.search_memory('embedded')['ok']); m.close()"
```

## npm

The npm package is not part of the Phase 1 installation promise. Do not add
`npm install scm-memory` to public quickstarts until the independent registry
verification below succeeds.

Before publishing the JavaScript SDK from the same release commit:

```bash
cd sdk/js
npm test
npm pack --dry-run --json
npm publish --access=public
```

Verify it independently:

```bash
mkdir -p /tmp/scm-npm-check
cd /tmp/scm-npm-check
npm init -y
npm install scm-memory@1.0.0
node --input-type=module -e \
  "import { SCM } from 'scm-memory'; console.log(typeof SCM)"
```

The JavaScript package remains a remote REST client in 1.0.0. Do not describe
it as an embedded lifecycle runtime.

## Incident Rule

If a credential appears outside its intended secret store, revoke it before
attempting a release. A published package version cannot be overwritten; yank
or deprecate it, increment the patch version, rerun qualification, and publish
the corrected build.
