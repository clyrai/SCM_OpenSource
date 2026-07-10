# Publishing SCM

SCM publishes only from a clean release commit after the product qualification
report says `ready_for_release: true`. Registry credentials must never be
passed as CLI arguments, committed to the repository, pasted into chat, or
included in screenshots.

## Target Version

| Registry | Package | Version |
|---|---|---|
| PyPI | `scm-memory` | `0.9.2` |
| npm | `scm-memory` | `0.9.2` |

The following values must match before a tag is created:

- `pyproject.toml`
- `sdk/js/package.json`
- `src/version.py`
- `CHANGELOG.md`
- Git tag `v0.9.2`

## Qualification Gate

```bash
venv/bin/python scripts/run_product_qualification.py \
  --output /tmp/scm-v0.9.2-qualification.json
```

Do not publish if this exits nonzero, reports blockers, or skips a required
step. The gate runs the full test suite, builds wheel and sdist artifacts,
installs the wheel in a clean environment, verifies server-restart durability,
exercises the live JavaScript SDK, audits dependencies, and scans tracked
files for secrets.

## PyPI

The release workflow uses PyPI trusted publishing. Configure PyPI to trust:

- repository: `clyrai/SCM_OpenSource`
- workflow: `.github/workflows/release.yml`
- environment: `pypi-release`

After the merged release commit passes qualification and CI:

```bash
git tag v0.9.2
git push public v0.9.2
```

The tag workflow reruns qualification, validates tag/version parity, builds
fresh artifacts, runs `twine check`, and publishes only after those gates pass.

Verify the registry package from a new environment:

```bash
python3 -m venv /tmp/scm-pypi-check
/tmp/scm-pypi-check/bin/pip install scm-memory==0.9.2
SCM_DATA_DIR=/tmp/scm-pypi-data /tmp/scm-pypi-check/bin/scm doctor
SCM_DATA_DIR=/tmp/scm-pypi-data /tmp/scm-pypi-check/bin/scm demo --dry-run
```

## npm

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
npm install scm-memory@0.9.2
node --input-type=module -e \
  "import { SCM } from 'scm-memory'; console.log(new SCM().baseUrl)"
```

## Incident Rule

If a credential appears outside its intended secret store, revoke it before
attempting a release. A published package version cannot be overwritten; yank
or deprecate it, increment the patch version, rerun qualification, and publish
the corrected build.
