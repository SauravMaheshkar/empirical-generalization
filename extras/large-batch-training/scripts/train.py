import itertools
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp
import trackio
from absl import app, flags
from flax import nnx
from jaxtyping import Array, Float, Int, UInt8
from ml_collections import config_flags

from src.datasets import NUM_CLASSES, augment_batch, epoch, load, to_unit
from src.loss import cross_entropy, evaluate
from src.models import build, load_config, load_model
from src.sharpness import Space, sharpness

CONFIG = config_flags.DEFINE_config_file("config", "configs/common.py")
WORKDIR = flags.DEFINE_string("workdir", "artifacts", "Folder holding the runs.")


def train(
    workdir: Path,
    manager: ocp.CheckpointManager,
    model_name: str,
    model_config: dict[str, object],
    dataset: str,
    batch_size: int,
    seed: int,
    epochs: int | None,
    patience: int,
    optimizer: str,
    learning_rate: float,
    proximal: bool,
    proximal_steps: int,
    proximal_weight: float,
    augment: bool,
    augment_config: dict[str, float],
    keep_iterates: bool,
    warm_start_run: str | None,
    warm_start_epoch: int | None,
    eval_chunk: int,
    sharpness_epsilons: tuple[float, ...],
    sharpness_spaces: tuple[Space, ...],
    sharpness_every: int,
) -> list[dict[str, float]]:
    init_key, train_key, subspace_key = jax.random.split(jax.random.key(seed), 3)
    if warm_start_run is None:
        model = build(model_name, NUM_CLASSES[dataset], init_key, **model_config)
    else:
        model = load_model(workdir / warm_start_run, warm_start_epoch)
    start = nnx.clone(model)
    manager.save(0, args=ocp.args.StandardSave(nnx.state(model, nnx.Param)))
    train_dataset, test_dataset = load(dataset)
    shuffle_key, augment_key, dropout_key = jax.random.split(train_key, 3)
    # grain shuffles from an int seed, so the shuffle stream hands it one.
    shuffle_seed = int(jax.random.randint(shuffle_key, (), 0, jnp.iinfo(jnp.int32).max))
    rngs = nnx.Rngs(augment=augment_key, dropout=dropout_key)
    optimizer = nnx.Optimizer(model, getattr(optax, optimizer)(learning_rate), wrt=nnx.Param)
    steps = proximal_steps if proximal else 1
    weight = proximal_weight if proximal else 0.0

    @nnx.jit
    def step(
        model: nnx.Module,
        optimizer: nnx.Optimizer,
        rngs: nnx.Rngs,
        images: UInt8[Array, "b h w c"],
        labels: Int[Array, " b"],
    ) -> None:
        x = augment_batch(rngs.augment(), images, **augment_config) if augment else to_unit(images)
        anchor = nnx.clone(nnx.state(model, nnx.Param))

        def objective(model: nnx.Module, rngs: nnx.Rngs) -> Float[Array, ""]:
            value = cross_entropy(model(x, rngs), labels)
            if weight:
                moved = optax.tree.sub(nnx.state(model, nnx.Param), anchor)
                value += weight / 2 * optax.tree.norm(moved, squared=True)
            return value

        for _ in range(steps):
            optimizer.update(model, nnx.grad(objective)(model, rngs))

    def measure() -> dict[str, float]:
        record = {}
        for space in sharpness_spaces:
            values = sharpness(
                model, train_dataset, eval_chunk, sharpness_epsilons, space, subspace_key
            )
            for epsilon, value in zip(sharpness_epsilons, values, strict=True):
                record[f"sharpness/{space}/eps{epsilon:g}"] = value
        return record

    best, stale = float("inf"), 0
    history: list[dict[str, float]] = []
    for index in itertools.count() if epochs is None else range(epochs):
        began = time.perf_counter()
        for images, labels in epoch(train_dataset, batch_size, shuffle_seed, index):
            step(model, optimizer, rngs, images, labels)
        train_loss, train_accuracy = evaluate(model, train_dataset, eval_chunk)
        test_loss, test_accuracy = evaluate(model, test_dataset, eval_chunk)
        record = {
            "epoch": index + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "seconds": time.perf_counter() - began,
        }
        if sharpness_every and (index + 1) % sharpness_every == 0:
            record |= measure()
        trackio.log(record, step=index + 1)
        history.append(record)
        if keep_iterates:
            manager.save(index + 1, args=ocp.args.StandardSave(nnx.state(model, nnx.Param)))
        if train_loss < best:
            best, stale = train_loss, 0
        else:
            stale += 1
        if epochs is None and stale >= patience:
            break
    if not keep_iterates:
        manager.save(len(history), args=ocp.args.StandardSave(nnx.state(model, nnx.Param)))
    final = {
        "distance_from_start": float(
            optax.tree.norm(
                optax.tree.sub(nnx.state(model, nnx.Param), nnx.state(start, nnx.Param))
            )
        )
    }
    if not sharpness_every or len(history) % sharpness_every:
        final |= measure()
    trackio.log(final, step=len(history))
    history[-1] |= final
    return history


def main(argv: list[str]) -> None:
    config = CONFIG.value
    workdir = Path(WORKDIR.value)

    assert not config.augment or config.dataset in ("cifar10", "cifar100"), (
        f"augmentation is for CIFAR only, not {config.dataset}"
    )
    assert (config.warm_start_run is None) == (config.warm_start_epoch is None), (
        "warm_start_run and warm_start_epoch go together"
    )
    if config.warm_start_run is not None:
        source = load_config(workdir / config.warm_start_run)
        for field in ("model_name", "dataset", "model_config"):
            ours, theirs = (json.loads(json.dumps(c.to_dict()[field])) for c in (config, source))
            assert ours == theirs, f"{field} is {ours}, but the warm-start source has {theirs}"

    run = trackio.init(
        project=config.project,
        space_id=config.space_id or None,
        config=config.to_dict(),
        embed=False,
    )
    folder = workdir / run.name
    folder.mkdir(parents=True)
    hyperparameters = config.to_dict()
    hyperparameters.pop("project")
    hyperparameters.pop("space_id")

    with ocp.CheckpointManager(folder.absolute(), metadata=config.to_dict()) as manager:
        history = train(workdir, manager, **hyperparameters)
    trackio.finish()

    # Written last: a folder with history.json is a finished run.
    (folder / "history.json").write_text(json.dumps(history))
    print(run.name)


if __name__ == "__main__":
    app.run(main)
