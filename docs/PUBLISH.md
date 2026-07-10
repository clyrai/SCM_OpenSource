# Publishing SCM

SCM publishes only after the product qualification report says
`ready_for_release: true`. Registry credentials must never be passed as CLI
arguments, committed to the repository, pasted into chat, or included in
screenshots.

## Release gate

```bash
source venv/bin/activate
python scripts/run_product_qualification.py \
  --output quality/reports/v0.9.1.json
```

Do not publish when the command exits nonzero, when the report has blockers,
or when a required step is skipped. The gate includes the complete regression
suite, wheel/sdist build, clean-wheel installation, server restart durability,
and a live JavaScript SDK cycle.

## Version check

The following values must match exactly:

- `pyproject.toml` project version
- `sdk/js/package.json` version
- `src/version.py` runtime version
- `CHANGELOG.md` release heading
- Git tag, using the form `v0.9.1`

Version parity is enforced by tests and by the tag release workflow.

## PyPI

The recommended path is the repository's GitHub Actions trusted-publishing
workflow in `.github/workflows/release.yml`. Configure the `pypi-release`
GitHub environment and the matching trusted publisher in PyPI once. The
workflow requests an OIDC identity token and does not require a long-lived
PyPI token in the repository.

After qualification passes:

```bash
git tag v0.9.1
git push public v0.9.1
```

The workflow validates the tag/version match, reruns the full product gate,
builds fresh artifacts, runs `twine check`, and only then publishes.

Verify from a clean environment:

```bash
python3 -m venv /tmp/scm-pypi-check
/tmp/scm-pypi-check/bin/pip install scm-memory==0.9.1
SCM_DATA_DIR=/tmp/scm-pypi-data /tmp/scm-pypi-check/bin/scm doctor
SCM_DATA_DIR=/tmp/scm-pypi-data /tmp/scm-pypi-check/bin/scm demo --dry-run
```

## npm

Use an npm account that satisfies the registry's current publication-security
policy. Keep any granular automation token in the CI secret store, scope it to
`scm-memory`, and give it the minimum publication permission. Do not put it in
`.npmrc` inside this repository.

Before the registry operation:

```bash
cd sdk/js
npm test
npm pack --dry-run --json
```

Publish interactively only from the clean release commit:

```bash
npm publish --access=public
```

Verify in a new directory using an ESM import:

```bash
mkdir -p /tmp/scm-npm-check
cd /tmp/scm-npm-check
npm init -y
npm install scm-memory@0.9.1
node --input-type=module -e \
  "import { SCM } from 'scm-memory'; console.log(new SCM().baseUrl)"
```

## Incident rule

If a token appears in chat, a terminal screenshot, shell history, or a file
outside the intended credential store, revoke it before doing anything else.
Deleting the message or file does not make the credential private again.

If a broken package is published, do not overwrite the version. Yank or
deprecate it in the registry, increment the patch version, rerun the complete
qualification, and publish the fixed build.
