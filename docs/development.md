# Development

Install the source checkout with the `dev` extra, `pip install -c constraints.txt -e ".[dev]"`, and run `scripts/check.sh` from the repo root. It runs the checks CI runs on Linux:

| Check | Passes when |
|---|---|
| `ruff check .` | there are no findings |
| `mypy` | `fewshot` passes `--strict`; `tests` has relaxed annotation rules |
| `pylint fewshot tests` | the score is 10.00/10 |
| `pytest --cov` | every line and branch not marked `no cover` is covered |
| `npm run typecheck`, `lint` and `build` in `web/` | `tsc`, ESLint and Stylelint report zero warnings and the build succeeds |
| `npm test` and `npm run check:api` in `web/` | the UI's unit tests pass and `src/api-schema.ts` matches the server's OpenAPI schema |

## Tests

The Python tests download no models. They use fake embedders registered with `register_embedder`, and mock open_clip, timm and CUDA. Tests are grouped by topic in `tests/test_<topic>.py`, with shared fixtures in `tests/conftest.py`.

The tests marked `model` load every preset and embed an image or clip and a text with each. They download every preset's weights and are skipped unless you ask for them:

```bash
FEWSHOT_TEST_MODELS=1 pytest -m model
```

CI also runs the tests marked `posix_fs` on macOS. These cover the locking, syncs, renames and hard links that keep a shared workspace consistent. A test module that touches them must carry the marker, and `tests/test_packaging.py` checks that it does. Another CI job builds the Docker image, starts it and checks that `/healthz` answers and `/` serves the UI.

A weekly workflow runs the checks against the newest release of every dependency, and runs the model tests with both the pinned and the newest versions.

## Web UI

Run `fewshot serve`, then `npm run dev` in `web/`. Vite proxies `/api` to port 8000. After changing the API, `npm run gen:api` regenerates the UI's types from the OpenAPI schema.

## Dependencies

`pyproject.toml` gives loose version ranges, with lower bounds where the code needs them, such as open_clip 3.0 for the PE Core presets. `constraints.txt` pins the exact version of every dependency the checks pass with. CI and the Dockerfile install with `-c constraints.txt`, and a new upstream release can't break them. The weekly workflow shows when one would.

torch is pinned without its local version label: `torch==2.11.0` matches `2.11.0+cpu`, `+cu128` and the macOS build. CUDA-only packages that a GPU build of torch pulls in are left out, and the file works with the CPU wheel index too.

To refresh the pins, in a fresh environment:

```bash
pip install --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,siglip,audio]"
scripts/check.sh
python scripts/freeze_constraints.py > constraints.txt
```

Changes between releases are listed in [CHANGELOG.md](../CHANGELOG.md).
