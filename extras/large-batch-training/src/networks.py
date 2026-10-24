import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, Int, PRNGKeyArray, UInt8

import datasets
from datasets import DatasetName

NetworkName = Literal[
    "mlp-mnist", "convnet-cifar10", "convnet-cifar100", "vgg-cifar10", "vgg-cifar100"
]
Image = Float[Array, "h w c"]
Logits = Float[Array, "n k"]
type Model = MLP | ConvNet | VGG


@dataclass(frozen=True)
class Network:
    dataset: DatasetName
    module: Callable[[PRNGKeyArray], Model]


# Every BatchNorm call passes inference=False: Keras 1's mode=2 normalises by batch
# statistics in evaluation too, so the running ones are never read.
BN_EPSILON = 1e-3
# BatchNorm normalises per chunk, so the chunk size is part of what the loss means. 5000
# divides every split: 60000, 50000, 10000.
EVAL_CHUNK = 5000
# equinox stores kernels output axis first.
glorot = jax.nn.initializers.glorot_uniform(in_axis=1, out_axis=0)
# (filters, convolutions, dropout rate) per stack, from the reference code's
# `network_zoo.deepnet`.
VGG_STACKS = ((64, 2, 0.3), (128, 2, 0.4), (256, 3, 0.4), (512, 3, 0.4), (512, 3, 0.4))


def glorot_linear(inputs: int, features: int, key: PRNGKeyArray) -> eqx.nn.Linear:
    linear = eqx.nn.Linear(inputs, features, key=key)
    weights = (glorot(key, linear.weight.shape), jnp.zeros(features))
    return eqx.tree_at(lambda m: (m.weight, m.bias), linear, weights)


def batch_norm(features: int) -> eqx.nn.BatchNorm:
    return eqx.nn.BatchNorm(features, axis_name="batch", eps=BN_EPSILON, mode="batch")


class DenseBlock(eqx.Module):
    linear: eqx.nn.Linear
    norm: eqx.nn.BatchNorm

    def __init__(self, inputs: int, features: int, key: PRNGKeyArray) -> None:
        self.linear = glorot_linear(inputs, features, key)
        self.norm = batch_norm(features)

    def __call__(
        self, x: Float[Array, " i"], state: eqx.nn.State
    ) -> tuple[Float[Array, " f"], eqx.nn.State]:
        x, state = self.norm(self.linear(x), state, inference=False)
        return jax.nn.relu(x), state


class ConvBlock(eqx.Module):
    conv: eqx.nn.Conv2d
    norm: eqx.nn.BatchNorm

    def __init__(self, inputs: int, features: int, size: int, key: PRNGKeyArray) -> None:
        conv = eqx.nn.Conv2d(inputs, features, size, padding="SAME", key=key)
        weights = (glorot(key, conv.weight.shape), jnp.zeros_like(conv.bias))
        self.conv = eqx.tree_at(lambda m: (m.weight, m.bias), conv, weights)
        self.norm = batch_norm(features)

    def __call__(
        self, x: Float[Array, "c h w"], state: eqx.nn.State
    ) -> tuple[Float[Array, "f h w"], eqx.nn.State]:
        x, state = self.norm(self.conv(x), state, inference=False)
        return jax.nn.relu(x), state


class MLP(eqx.Module):
    hidden: tuple[DenseBlock, ...]
    out: eqx.nn.Linear

    def __init__(self, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 6)
        widths = (28 * 28, 512, 512, 512, 512)
        self.hidden = tuple(DenseBlock(w, 512, k) for w, k in zip(widths, keys[:-1], strict=True))
        self.out = glorot_linear(512, 10, keys[-1])

    def __call__(
        self, image: Image, state: eqx.nn.State, key: PRNGKeyArray | None = None
    ) -> tuple[Float[Array, " k"], eqx.nn.State]:
        x = jnp.ravel(image)
        for block in self.hidden:
            x, state = block(x, state)
        return self.out(x), state


class ConvNet(eqx.Module):
    # The reference code's `shallownet`, which convolves at stride 1 and downsamples only in
    # the pools, though the paper's text says stride 2.
    convs: tuple[ConvBlock, ConvBlock]
    pool: eqx.nn.MaxPool2d
    hidden: tuple[DenseBlock, DenseBlock]
    dropout: eqx.nn.Dropout
    out: eqx.nn.Linear

    def __init__(self, classes: int, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 5)
        self.convs = (ConvBlock(3, 64, 5, keys[0]), ConvBlock(64, 64, 5, keys[1]))
        # With use_ceil the windows are lax's "SAME" ones: the extra right padding is -inf.
        self.pool = eqx.nn.MaxPool2d(3, 2, use_ceil=True)
        # Two stride-2 pools leave 8 x 8 of the 32 x 32 image.
        self.hidden = (DenseBlock(64 * 8 * 8, 384, keys[2]), DenseBlock(384, 192, keys[3]))
        self.dropout = eqx.nn.Dropout(0.5)
        self.out = glorot_linear(192, classes, keys[4])

    def __call__(
        self, image: Image, state: eqx.nn.State, key: PRNGKeyArray | None = None
    ) -> tuple[Float[Array, " k"], eqx.nn.State]:
        x = jnp.moveaxis(image, -1, 0)
        for block in self.convs:
            x, state = block(x, state)
            x = self.pool(x)
        x = jnp.ravel(x)
        keys = [None, None] if key is None else jax.random.split(key, 2)
        for block, k in zip(self.hidden, keys, strict=True):
            x, state = block(x, state)
            x = self.dropout(x, key=k)
        return self.out(x), state


class VGG(eqx.Module):
    stacks: tuple[tuple[ConvBlock, ...], ...]
    dropouts: tuple[eqx.nn.Dropout, ...]
    pool: eqx.nn.MaxPool2d
    hidden: DenseBlock
    dropout: eqx.nn.Dropout
    out: eqx.nn.Linear

    def __init__(self, classes: int, key: PRNGKeyArray) -> None:
        keys = iter(jax.random.split(key, sum(depth for _, depth, _ in VGG_STACKS) + 2))
        stacks, inputs = [], 3
        for features, depth, _ in VGG_STACKS:
            widths = (inputs, *(features,) * (depth - 1))
            stacks.append(tuple(ConvBlock(w, features, 3, next(keys)) for w in widths))
            inputs = features
        self.stacks = tuple(stacks)
        self.dropouts = tuple(eqx.nn.Dropout(rate) for _, _, rate in VGG_STACKS)
        self.pool = eqx.nn.MaxPool2d(2, 2)
        # Five stride-2 pools leave 1 x 1 of the 32 x 32 image.
        self.hidden = DenseBlock(512, 512, next(keys))
        self.dropout = eqx.nn.Dropout(0.5)
        self.out = glorot_linear(512, classes, next(keys))

    def __call__(
        self, image: Image, state: eqx.nn.State, key: PRNGKeyArray | None = None
    ) -> tuple[Float[Array, " k"], eqx.nn.State]:
        count = sum(len(stack) - 1 for stack in self.stacks) + 2
        keys = iter([None] * count if key is None else jax.random.split(key, count))
        x = jnp.moveaxis(image, -1, 0)
        for stack, dropout in zip(self.stacks, self.dropouts, strict=True):
            *inner, last = stack
            for block in inner:
                x, state = block(x, state)
                x = dropout(x, key=next(keys))
            x, state = last(x, state)
            x = self.pool(x)
        x = self.dropout(jnp.ravel(x), key=next(keys))
        x, state = self.hidden(x, state)
        return self.out(self.dropout(x, key=next(keys))), state


NETWORKS: dict[NetworkName, Network] = {
    "mlp-mnist": Network("mnist", MLP),
    "convnet-cifar10": Network("cifar10", functools.partial(ConvNet, 10)),
    "convnet-cifar100": Network("cifar100", functools.partial(ConvNet, 100)),
    "vgg-cifar10": Network("cifar10", functools.partial(VGG, 10)),
    "vgg-cifar100": Network("cifar100", functools.partial(VGG, 100)),
}


def forward(
    model: Model, state: eqx.nn.State, images: Float[Array, "n h w c"], key: PRNGKeyArray | None
) -> tuple[Logits, eqx.nn.State]:
    if key is None:
        model, keys = eqx.nn.inference_mode(model), None
    else:
        keys = jax.random.split(key, len(images))
    batched = jax.vmap(
        model,
        axis_name="batch",
        in_axes=(0, None, None if keys is None else 0),
        out_axes=(0, None),
    )
    return batched(images, state, keys)


def cross_entropy(logits: Logits, labels: Int[Array, " n"]) -> Float[Array, ""]:
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()


def accuracy(logits: Logits, labels: Int[Array, " n"]) -> Float[Array, ""]:
    return (logits.argmax(-1) == labels).mean()


@functools.cache
def template(network: Network) -> tuple[Model, eqx.nn.State]:
    return eqx.nn.make_with_state(network.module)(jax.random.key(0))


def initial_state(network: Network) -> eqx.nn.State:
    return template(network)[1]


@eqx.filter_jit
def chunk_loss(
    model: Model, state: eqx.nn.State, images: UInt8[Array, "n h w c"], labels: Int[Array, " n"]
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    logits, _ = forward(model, state, datasets.to_unit(images), None)
    return cross_entropy(logits, labels), accuracy(logits, labels)


chunk_loss_and_grad = eqx.filter_jit(eqx.filter_value_and_grad(chunk_loss, has_aux=True))


def evaluate(network: Network, model: Model, split: datasets.Split) -> tuple[float, float]:
    state = initial_state(network)
    results = [chunk_loss(model, state, x, y) for x, y in datasets.chunks(split, EVAL_CHUNK)]
    losses, accuracies = zip(*results, strict=True)
    return float(jnp.mean(jnp.stack(losses))), float(jnp.mean(jnp.stack(accuracies)))


def value_and_grad(network: Network, model: Model, split: datasets.Split) -> tuple[float, Model]:
    state = initial_state(network)
    chunks = datasets.chunks(split, EVAL_CHUNK)
    results = [chunk_loss_and_grad(model, state, x, y) for x, y in chunks]
    # Summed on the device and synced once: a float() per chunk stalls the host.
    value = sum(loss for (loss, _), _ in results) / len(results)
    grad = jax.tree.map(lambda *g: sum(g) / len(results), *(g for _, g in results))
    return float(value), grad
