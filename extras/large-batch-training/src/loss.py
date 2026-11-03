import jax.numpy as jnp
import optax
from flax import nnx
from jaxtyping import Array, Float, Int, UInt8

from src.datasets import Dataset, chunks, to_unit
from src.models import Logits


def cross_entropy(logits: Logits, labels: Int[Array, " n"]) -> Float[Array, ""]:
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()


def accuracy(logits: Logits, labels: Int[Array, " n"]) -> Float[Array, ""]:
    return (logits.argmax(-1) == labels).mean()


@nnx.jit
def chunk_loss(
    model: nnx.Module, images: UInt8[Array, "n h w c"], labels: Int[Array, " n"]
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    logits = model(to_unit(images))
    return cross_entropy(logits, labels), accuracy(logits, labels)


def evaluate(model: nnx.Module, dataset: Dataset, eval_chunk: int) -> tuple[float, float]:
    results = [chunk_loss(model, x, y) for x, y in chunks(dataset, eval_chunk)]
    losses, accuracies = zip(*results, strict=True)
    return float(jnp.mean(jnp.stack(losses))), float(jnp.mean(jnp.stack(accuracies)))
