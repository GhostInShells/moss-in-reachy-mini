# Contributing

Start with [README.md](README.md) and [INSTALL.md](INSTALL.md). Use Python 3.12
and `uv.lock`; keep dependency changes separate from hardware behavior changes.

```bash
uv sync --locked --python 3.12 --extra hardware
uv run --locked --no-sync pytest -q
```

Without system media libraries, install without `--extra hardware` and run only
`tests/test_matrix_smoke.py`. It exercises real local mesh transport with offline
models. The full test suite uses mocks for physical devices; a passing suite does
not establish that motors, microphones or cameras work on your robot.

Use English for new comments, docstrings, logs and developer documentation. Keep
Chinese/Unicode language fixtures when they test speech or text behavior. Treat
translations of MOSS Ghost prompts as behavior changes: preserve command names,
units, constraints, scheduling rules and multilingual tests. Keep the English and
Chinese README navigation and capabilities in sync.

Preserve the thin `main.py`, one root channel, and the `body` command subtree.
Resolve host mesh aliases rather than hard-coding a universal CTML address. Do not
add private Lynn imports or replace locked dependencies with local wheels.

A pull request should explain the problem, the change and the checks actually
run. For hardware changes, attach a redacted result using
[the acceptance template](docs/HARDWARE_TESTING.md). Keep device tests opt-in and
separate from offline CI. Add regression tests for meaningful behavior changes;
document changes need link/command verification instead of artificial tests.

Never commit `.env`, cookies, recordings, real faces, user journals, host-specific
network profiles or generated runtime files. Review `git diff` before submission.
Report security issues using [SECURITY.md](SECURITY.md), without public secrets.
Contributions must be yours to submit under the project MIT license; retain
original notices for third-party material and disclose its provenance.
