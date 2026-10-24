import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from absl import app
from jax import lax
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Float, Float64, Int, PRNGKeyArray
from ml_collections import ConfigDict, config_flags
from scipy.optimize import Bounds, minimize

import networks
import runs
import tracking
from networks import NETWORKS, Model

Space = Literal["full", "random"]


@dataclass(frozen=True)
class Result:
    value: float
    loss: float
    worst: float


@dataclass(frozen=True)
class SharpnessConfig:
    run: str
    epsilon: float
    space: Space
    iterate: int | None


EPSILONS = (1e-3, 5e-4)
SUBSPACE = 100
MAX_ITERATIONS = 10
# The random n x 100 matrix A is regenerated from its key ROWS at a time, never stored:
# 2^16 x 100 fp32 is 26MB, where all of the CIFAR convnet's A would be 700MB.
ROWS = 1 << 16


def block_count(n: int) -> int:
    return -(-n // ROWS)


def random_block(key: PRNGKeyArray, index: Int[Array, ""], n: int, p: int) -> Float[Array, "r p"]:
    rows = jax.random.normal(jax.random.fold_in(key, index), (ROWS, p))
    valid = index * ROWS + jnp.arange(ROWS) < n
    return jnp.where(valid[:, None], rows, 0.0)


@partial(jax.jit, static_argnums=(1, 2))
def random_project(key: PRNGKeyArray, n: int, p: int, v: Float[Array, " n"]) -> Float[Array, " p"]:
    padded = jnp.pad(v, (0, block_count(n) * ROWS - n))

    def body(i, total):
        return total + random_block(key, i, n, p).T @ lax.dynamic_slice(
            padded, (i * ROWS,), (ROWS,)
        )

    return lax.fori_loop(0, block_count(n), body, jnp.zeros(p))


@partial(jax.jit, static_argnums=(1, 2))
def random_expand(key: PRNGKeyArray, n: int, p: int, y: Float[Array, " p"]) -> Float[Array, " n"]:
    def body(i, out):
        return lax.dynamic_update_slice(out, random_block(key, i, n, p) @ y, (i * ROWS,))

    return lax.fori_loop(0, block_count(n), body, jnp.zeros(block_count(n) * ROWS))[:n]


@partial(jax.jit, static_argnums=(1, 2))
def random_gram(key: PRNGKeyArray, n: int, p: int) -> Float[Array, "p p"]:
    def body(i, total):
        block = random_block(key, i, n, p)
        return total + block.T @ block

    return lax.fori_loop(0, block_count(n), body, jnp.zeros((p, p)))


def sharpness(
    value_and_grad: Callable[[Model], tuple[float, Model]],
    model: Model,
    epsilon: float,
    space: Space,
    key: PRNGKeyArray,
) -> Result:
    params, static = eqx.partition(model, eqx.is_inexact_array)
    x, unravel = ravel_pytree(params)
    if space == "full":
        expand = project = jnp.asarray
        bound = epsilon * (np.abs(np.asarray(x, np.float64)) + 1)
    else:
        if x.size <= SUBSPACE:
            # A^T A would be singular, and solve() returns garbage instead of raising.
            raise ValueError(f"a {SUBSPACE}-dimensional subspace needs more than {x.size} weights")
        expand = partial(random_expand, key, x.size, SUBSPACE)
        project = partial(random_project, key, x.size, SUBSPACE)
        gram = np.asarray(random_gram(key, x.size, SUBSPACE), np.float64)
        coordinates = np.linalg.solve(gram, np.asarray(project(x), np.float64))
        bound = epsilon * (np.abs(coordinates) + 1)
    seen: list[float] = []

    def negative(y: Float64[np.ndarray, " p"]) -> tuple[float, Float64[np.ndarray, " p"]]:
        moved = eqx.combine(unravel(x + expand(jnp.asarray(y, jnp.float32))), static)
        value, grad = value_and_grad(moved)
        seen.append(value)
        return -value, -np.asarray(project(ravel_pytree(grad)[0]), np.float64)

    # scipy evaluates the starting point y = 0 first, so seen[0] is the loss at x.
    minimize(
        negative,
        np.zeros(bound.size),
        jac=True,
        method="L-BFGS-B",
        bounds=Bounds(-bound, bound),
        options={"maxiter": MAX_ITERATIONS},
    )
    at_weights, worst = seen[0], max(seen)
    return Result(100 * (worst - at_weights) / (1 + at_weights), at_weights, worst)


def run(config: SharpnessConfig) -> str:
    def work(folder: Path) -> None:
        trained = runs.load_config(config.run)
        file = "final" if config.iterate is None else runs.iterate_file(config.iterate)
        model = runs.load_model(config.run, file)
        split = runs.train_split(trained)
        value_and_grad = partial(networks.value_and_grad, NETWORKS[trained.network], split=split)
        key = runs.seed_keys(trained.seed).subspace
        result = sharpness(value_and_grad, model, config.epsilon, config.space, key)
        tracking.log({"sharpness": result.value, "loss": result.loss, "worst": result.worst})
        (folder / "result.json").write_text(json.dumps(asdict(result)))

    return tracking.execute("sharpness", asdict(config), work)


def read(config: SharpnessConfig) -> Result:
    name = tracking.unit_id(asdict(config))
    tracking.stored_config("sharpness", name)
    return Result(**json.loads((tracking.directory("sharpness", name) / "result.json").read_text()))


def main(config: ConfigDict) -> None:
    fields = config.to_dict()
    print(run(SharpnessConfig(run=runs.run_id(fields.pop("train")), **fields)))


if __name__ == "__main__":
    flag = config_flags.DEFINE_config_file("config", f"{tracking.ROOT}/configs/sharpness.py")
    app.run(lambda _: main(flag.value))
