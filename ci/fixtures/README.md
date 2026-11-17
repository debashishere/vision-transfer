# Retrieval Smoke Gate Fixtures

> **Smoke Gate Only — Not a Production Benchmark**
>
> The checked-in files in this directory (`smoke-manifest.json`, `images/{blue,red,green}.png`, and `fast-evaluation.json`) form a deterministic **smoke gate** for wiring, ranking order, metadata filtering, group rollup, and repeatability.
>
> Passing this smoke gate **does not** measure or guarantee production retrieval quality on real-world catalogs.

## Running the Offline Retrieval Evaluator

```bash
./venv/bin/python -m service.evaluator \
  --manifest ci/fixtures/smoke-manifest.json \
  --output artifacts/smoke-evaluation.json
```

Or via `./run.sh`:

```bash
./run.sh eval --manifest ci/fixtures/smoke-manifest.json --output artifacts/smoke-evaluation.json
```

## Running the CI Quality Gate

Evaluate `smoke-manifest.json` against the checked-in expected results in `fast-evaluation.json` and publish `artifacts/quality-gate.json`:

```bash
./venv/bin/python -m service.quality_gate \
  --manifest ci/fixtures/smoke-manifest.json \
  --expected ci/fixtures/fast-evaluation.json \
  --output artifacts/quality-gate.json \
  --evaluation-output artifacts/smoke-evaluation.json
```

Or via `./run.sh`:

```bash
./run.sh gate
```
