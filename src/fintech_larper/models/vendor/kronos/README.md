# Vendored: Kronos model code

Kronos is not distributed as a Python package (its README installs
`requirements.txt` and imports `from model import ...`), so its inference
code is vendored here **unmodified**.

| Item | Value |
|---|---|
| Source | https://github.com/shiyu-coder/Kronos |
| Commit | `67b630e67f6a18c9e9be918d9b4337c960db1e9a` (2026-04-13) |
| Files | `LICENSE`, `model/__init__.py`, `model/kronos.py`, `model/module.py` |
| License | MIT (see `LICENSE`); the Hugging Face weights are MIT as well |

`tests/test_kronos.py` checks the sha256 of every file, so an accidental
edit fails CI. To update: download the files at a new commit, update the
commit here and the hashes in `fintech_larper.models.kronos.VENDORED_SHA256`,
and bump the model version.

The code imports itself as a top-level package named `model`
(`from model.module import *`) and appends `"../"` to `sys.path`.
`fintech_larper.models.kronos` therefore imports it with this directory on
`sys.path` only for the duration of the import, restores `sys.path`
afterwards, and checks that `model` resolved to this copy. The files are
excluded from ruff so they stay byte-identical to upstream.
