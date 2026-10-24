# empirical-generalization

* What's the difference between a good and a bad minimum?
* Why do optimizers find good minima?

Asked of LLM post-training: what do SFT, DPO and RL do to the loss landscape
around a pretrained model, and does RL's update live somewhere flatter than
SFT's? Literature and motivation: `docs/research/2026-10-14-loss-landscapes-post-training.md`.

## Studies

| family | stages | topology |
|---|---|---|
| `olmo2-1b` | base (stage-2 soup) → SFT → DPO → RLVR1 → Instruct | chain |
| `qwen2.5-math-1.5b` | base → R1-Distill (SFT), Oat-Zero (RL), One-Shot RLVR π1 (RL) | star |

Every measurement is teacher-forced NLL on fixed probe text (web, GSM8K, MATH-500,
Tulu chat), identical token ids for every stage of a family.

## Run

Everything runs on one 8GB M1: weights stream from disk one tensor at a time and
random directions are regenerated rather than stored.

```sh
uv sync
uv run src/catalog.py --family olmo2-1b          # fetch checkpoints (~18GB)
uv run src/experiments.py all --family olmo2-1b  # geometry, path, curvature, slices, plane
uv run src/figures.py                            # results/ -> figures/
```

`JAX_MPS_ASYNC_DISPATCH=1` in the shell is worth a little more on Apple Silicon.

## Tests

```sh
uv run pytest
```

Tiny random models pin the streaming maths against a dense forward and exact
curvature against finite differences. `tests/test_real_models.py` checks the
architectures against the published weights and skips unless they are fetched.
