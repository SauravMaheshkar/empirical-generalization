from pathlib import Path

import jax
import orbax.checkpoint as ocp
from flax import nnx
from jaxtyping import Array, Float, PRNGKeyArray
from ml_collections import ConfigDict

from src.datasets import NUM_CLASSES

Images = Float[Array, "n h w c"]
Logits = Float[Array, "n k"]
Stacks = tuple[tuple[int, int, float], ...]

# Keras 1's default: glorot_uniform kernels, zero biases.
glorot = nnx.initializers.glorot_uniform()


class DenseBlock(nnx.Module):
    def __init__(self, inputs: int, features: int, bn_epsilon: float, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(inputs, features, kernel_init=glorot, rngs=rngs)
        self.norm = nnx.BatchNorm(features, epsilon=bn_epsilon, rngs=rngs)

    def __call__(self, x: Float[Array, "n i"]) -> Float[Array, "n f"]:
        return nnx.relu(self.norm(self.linear(x), use_running_average=False))


class ConvBlock(nnx.Module):
    def __init__(
        self, inputs: int, features: int, size: int, bn_epsilon: float, rngs: nnx.Rngs
    ) -> None:
        self.conv = nnx.Conv(
            inputs, features, (size, size), padding="SAME", kernel_init=glorot, rngs=rngs
        )
        self.norm = nnx.BatchNorm(features, epsilon=bn_epsilon, rngs=rngs)

    def __call__(self, x: Float[Array, "n h w c"]) -> Float[Array, "n h w f"]:
        return nnx.relu(self.norm(self.conv(x), use_running_average=False))


class MLP(nnx.Module):
    def __init__(self, num_classes: int, bn_epsilon: float, rngs: nnx.Rngs) -> None:
        widths = (28 * 28, 512, 512, 512, 512)
        self.hidden = nnx.List(DenseBlock(w, 512, bn_epsilon, rngs) for w in widths)
        self.out = nnx.Linear(512, num_classes, kernel_init=glorot, rngs=rngs)

    def __call__(self, images: Images, rngs: nnx.Rngs | None = None) -> Logits:
        x = images.reshape(len(images), -1)
        for block in self.hidden:
            x = block(x)
        return self.out(x)


class ConvNet(nnx.Module):
    def __init__(self, num_classes: int, bn_epsilon: float, rngs: nnx.Rngs) -> None:
        self.convs = nnx.List(
            [ConvBlock(3, 64, 5, bn_epsilon, rngs), ConvBlock(64, 64, 5, bn_epsilon, rngs)]
        )
        # Two stride-2 pools leave 8 x 8 of the 32 x 32 image.
        self.hidden = nnx.List(
            [DenseBlock(64 * 8 * 8, 384, bn_epsilon, rngs), DenseBlock(384, 192, bn_epsilon, rngs)]
        )
        self.dropout = nnx.Dropout(0.5)
        self.out = nnx.Linear(192, num_classes, kernel_init=glorot, rngs=rngs)

    def __call__(self, images: Images, rngs: nnx.Rngs | None = None) -> Logits:
        x = images
        for block in self.convs:
            x = nnx.max_pool(block(x), (3, 3), strides=(2, 2), padding="SAME")
        x = x.reshape(len(x), -1)
        for block in self.hidden:
            x = self.dropout(block(x), deterministic=rngs is None, rngs=rngs)
        return self.out(x)


class VGG(nnx.Module):
    def __init__(self, num_classes: int, bn_epsilon: float, stacks: Stacks, rngs: nnx.Rngs) -> None:
        blocks, inputs = [], 3
        for features, depth, _ in stacks:
            widths = (inputs, *(features,) * (depth - 1))
            blocks.append(nnx.List(ConvBlock(w, features, 3, bn_epsilon, rngs) for w in widths))
            inputs = features
        self.stacks = nnx.List(blocks)
        self.dropouts = nnx.List(nnx.Dropout(rate) for _, _, rate in stacks)
        # Five stride-2 pools leave 1 x 1 of the 32 x 32 image.
        self.hidden = DenseBlock(inputs, 512, bn_epsilon, rngs)
        self.dropout = nnx.Dropout(0.5)
        self.out = nnx.Linear(512, num_classes, kernel_init=glorot, rngs=rngs)

    def __call__(self, images: Images, rngs: nnx.Rngs | None = None) -> Logits:
        deterministic = rngs is None
        x = images
        for stack, dropout in zip(self.stacks, self.dropouts, strict=True):
            *inner, last = stack
            for block in inner:
                x = dropout(block(x), deterministic=deterministic, rngs=rngs)
            x = nnx.max_pool(last(x), (2, 2), strides=(2, 2))
        x = self.dropout(x.reshape(len(x), -1), deterministic=deterministic, rngs=rngs)
        x = self.hidden(x)
        return self.out(self.dropout(x, deterministic=deterministic, rngs=rngs))


def build(name: str, num_classes: int, key: PRNGKeyArray, **model_config: object) -> nnx.Module:
    match name:
        case "mlp":
            model = MLP
        case "convnet":
            model = ConvNet
        case "vgg":
            model = VGG
        case _:
            raise ValueError(f"unknown model {name!r}; one of mlp, convnet, vgg")
    return model(num_classes, rngs=nnx.Rngs(key), **model_config)


def load_config(run: Path) -> ConfigDict:
    with ocp.CheckpointManager(run.absolute()) as manager:
        return ConfigDict(manager.metadata().custom_metadata)


def load_model(run: Path, epoch: int | None = None) -> nnx.Module:
    with ocp.CheckpointManager(run.absolute()) as manager:
        config = ConfigDict(manager.metadata().custom_metadata)
        num_classes = NUM_CLASSES[config.dataset]
        model = build(config.model_name, num_classes, jax.random.key(0), **config.model_config)
        step = manager.latest_step() if epoch is None else epoch
        target = ocp.args.StandardRestore(nnx.state(model, nnx.Param))
        nnx.update(model, manager.restore(step, args=target))
    return model
