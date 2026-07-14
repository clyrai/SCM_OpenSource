# Publishing SCM

SCM publishes only from a clean release commit after the product qualification
report says `ready_for_release: true`. Registry credentials must never be
passed as CLI arguments, committed to the repository, pasted into chat, or
included in screenshots.

## Target Version

| Registry | Package | Version |
|---|---|---|
| PyPI | `scm-memory` | `1.1.0` |
| npm | `scm-memory` | `1.1.0` metadata only; registry publishing excluded |

The following values must match before a tag is created:

- `pyproject.toml`
- `sdk/js/package.json`
- `src/version.py`
- `CHANGELOG.md`
- Git tag `v1.1.0`

## Qualification Gate

```bash
venv/bin/python scripts/run_product_qualification.py \
  --output /tmp/scm-v1.1.0-qualification.json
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
git tag -a v1.1.0 -m "SCM v1.1.0 reliability release"
git push public v1.1.0
```

The tag workflow reruns qualification, validates tag/version parity, builds
fresh artifacts, runs `twine check`, and publishes only after those gates pass.
The GitHub Release receives the wheel, source distribution, portable
`SHA256SUMS`, qualification JSON, and aggregate attribution-evidence archive.
Release reruns first check whether the exact package version already exists on
PyPI. An existing version skips only the immutable upload; new versions still
require the configured trusted publisher.

Verify the registry package from a new environment:

```bash
python3 -m venv /tmp/scm-pypi-check
/tmp/scm-pypi-check/bin/pip install "scm-memory[langchain]==1.1.0"
SCM_DATA_DIR=/tmp/scm-pypi-data /tmp/scm-pypi-check/bin/scm doctor
/tmp/scm-pypi-check/bin/python -c \
  "from scm import SCM; m=SCM(user_id='release-check'); m.add_memory('SCM is embedded.'); print(m.search_memory('embedded')['ok']); m.close()"
```

## npm

The npm package is excluded from V1.1 because `scm-memory` is not currently
available through the npm registry. Version metadata remains aligned so the
remote JavaScript source client can be tested against the local REST contract:

```bash
cd sdk/js
npm test
npm pack --dry-run --json
```

Do not run `npm publish` or add an npm install command to public quickstarts.
The JavaScript source remains a remote REST client, not an embedded lifecycle
runtime.

## Incident Rule

If a credential appears outside its intended secret store, revoke it before
attempting a release. A published package version cannot be overwritten; yank
or deprecate it, increment the patch version, rerun qualification, and publish
the corrected build.
