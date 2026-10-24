import time
from dataclasses import asdict
from pathlib import Path

import equinox as eqx
import jax
import optax
from absl import app
from jaxtyping import Array, Float, Int, PRNGKeyArray, UInt8
from ml_collections import ConfigDict, config_flags

import datasets
import networks
import runs
import tracking
from networks import NETWORKS, Model, cross_entropy, forward
from runs import TrainConfig, seed_keys


@eqx.filter_jit
def step(
    model: Model,
    state: eqx.nn.State,
    opt_state: optax.OptState,
    images: UInt8[Array, "b h w c"],
    labels: Int[Array, " b"],
    key: PRNGKeyArray,
    optimizer: optax.GradientTransformation,
    augment: bool,
    steps: int,
    proximal_weight: float,
) -> tuple[Model, eqx.nn.State, optax.OptState]:
    augment_key, dropout_key = jax.random.split(key)
    x = datasets.augment(augment_key, images) if augment else datasets.to_unit(images)
    anchor = eqx.filter(model, eqx.is_inexact_array)

    def loss(
        m: Model, state: eqx.nn.State, k: PRNGKeyArray
    ) -> tuple[Float[Array, ""], eqx.nn.State]:
        logits, state = forward(m, state, x, k)
        value = cross_entropy(logits, labels)
        if proximal_weight:
            moved = optax.tree.sub(eqx.filter(m, eqx.is_inexact_array), anchor)
            value += proximal_weight / 2 * optax.tree.norm(moved, squared=True)
        return value, state

    for i in range(steps):
        k = jax.random.fold_in(dropout_key, i)
        grads, state = eqx.filter_grad(loss, has_aux=True)(model, state, k)
        weights = eqx.filter(model, eqx.is_inexact_array)
        updates, opt_state = optimizer.update(grads, opt_state, weights)
        model = eqx.apply_updates(model, updates)
    return model, state, opt_state


def train(config: TrainConfig, start: Model) -> tuple[Model, list[dict[str, float]], list[Model]]:
    network = NETWORKS[config.network]
    split, test = runs.train_split(config), datasets.load(network.dataset).test
    model, state = start, networks.initial_state(network)
    optimizer = getattr(optax, config.optimizer)(config.learning_rate)
    opt_state = optimizer.init(eqx.filter(start, eqx.is_inexact_array))
    steps = config.proximal_steps if config.proximal else 1
    proximal_weight = config.proximal_weight if config.proximal else 0.0
    key = seed_keys(config.seed).train
    best, stale = float("inf"), 0
    history: list[dict[str, float]] = []
    iterates: list[Model] = []
    for index in range(config.max_epochs):
        began = time.perf_counter()
        epoch_key = jax.random.fold_in(key, index)
        batches = datasets.epoch(split, config.batch_size, config.seed, index)
        for i, (images, labels) in enumerate(batches):
            batch_key = jax.random.fold_in(epoch_key, i)
            model, state, opt_state = step(
                model,
                state,
                opt_state,
                images,
                labels,
                batch_key,
                optimizer,
                config.augment,
                steps,
                proximal_weight,
            )
        train_loss, train_accuracy = networks.evaluate(network, model, split)
        test_loss, test_accuracy = networks.evaluate(network, model, test)
        record = {
            "epoch": index + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "seconds": time.perf_counter() - began,
        }
        tracking.log(record, step=index + 1)
        history.append(record)
        if config.keep_iterates:
            iterates.append(jax.device_get(model))
        if train_loss < best:
            best, stale = train_loss, 0
        else:
            stale += 1
        if config.early_stopping and stale >= config.patience:
            break
    return model, history, iterates


def run(config: TrainConfig) -> str:
    def work(folder: Path) -> None:
        if config.warm_start_run is None:
            module = NETWORKS[config.network].module
            start, _ = eqx.nn.make_with_state(module)(seed_keys(config.seed).init)
        else:
            iterate = runs.iterate_file(config.warm_start_epoch)
            start = runs.load_model(config.warm_start_run, iterate)
        final, history, iterates = train(config, start)
        tracking.log(
            {"distance_from_start": runs.distance(final, start), "epochs": len(history)},
            step=len(history),
        )
        runs.write(folder, start, final, history, iterates)

    return tracking.execute("train", asdict(config), work)


def main(config: ConfigDict) -> None:
    print(run(TrainConfig(**config.to_dict())))


if __name__ == "__main__":
    flag = config_flags.DEFINE_config_file("config", f"{tracking.ROOT}/configs/train.py")
    app.run(lambda _: main(flag.value))
