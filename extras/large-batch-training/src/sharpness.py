from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import lax
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Float, Float64, Int, PRNGKeyArray
from scipy.optimize import Bounds, minimize

from src.datasets import Dataset, chunks
from src.loss import chunk_loss

Space = Literal["full", "random"]

SUBSPACE = 100
MAX_ITERATIONS = 10
ROWS = 1 << 16

chunk_loss_and_grad = nnx.jit(nnx.value_and_grad(chunk_loss, has_aux=True))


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


# Metric 2.1 of Keskar et al.: the largest rise in training loss within the box C_eps
# around the weights, searched by 10 iterations of L-BFGS-B, as a percentage of 1 + loss.
# One value per epsilon: the box's shape (and in the random space, A's gram and the
# weights' coordinates, a full pass over A each) doesn't depend on epsilon, so it's built
# once.
def sharpness(
    model: nnx.Module,
    dataset: Dataset,
    eval_chunk: int,
    epsilons: tuple[float, ...],
    space: Space,
    key: PRNGKeyArray,
) -> list[float]:
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    x, unravel = ravel_pytree(params)
    if space == "full":
        expand = project = jnp.asarray
        box = np.abs(np.asarray(x, np.float64)) + 1
    else:
        if x.size <= SUBSPACE:
            # A^T A would be singular, and solve() returns garbage instead of raising.
            raise ValueError(f"a {SUBSPACE}-dimensional subspace needs more than {x.size} weights")
        expand = partial(random_expand, key, x.size, SUBSPACE)
        project = partial(random_project, key, x.size, SUBSPACE)
        gram = np.asarray(random_gram(key, x.size, SUBSPACE), np.float64)
        coordinates = np.linalg.solve(gram, np.asarray(project(x), np.float64))
        box = np.abs(coordinates) + 1
    losses: list[float] = []

    def negated_loss(y: Float64[np.ndarray, " p"]) -> tuple[float, Float64[np.ndarray, " p"]]:
        moved = nnx.merge(graphdef, unravel(x + expand(jnp.asarray(y, jnp.float32))), rest)
        results = [chunk_loss_and_grad(moved, *chunk) for chunk in chunks(dataset, eval_chunk)]
        value = float(sum(loss for (loss, _), _ in results) / len(results))
        grad = jax.tree.map(lambda *g: sum(g) / len(results), *(g for _, g in results))
        losses.append(value)
        return -value, -np.asarray(project(ravel_pytree(grad)[0]), np.float64)

    values = []
    for epsilon in epsilons:
        losses.clear()
        minimize(
            negated_loss,
            np.zeros(box.size),
            jac=True,
            method="L-BFGS-B",
            bounds=Bounds(-epsilon * box, epsilon * box),
            options={"maxiter": MAX_ITERATIONS},
        )
        values.append(100 * (max(losses) - losses[0]) / (1 + losses[0]))
    return values
