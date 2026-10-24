from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from absl import app
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Float
from ml_collections import ConfigDict, config_flags

import datasets
import networks
import runs
import tracking
from networks import NETWORKS, Model, Network

Curve = Literal["linear", "curvilinear"]
Table = Float[np.ndarray, "5 a"]


@dataclass(frozen=True)
class InterpolationConfig:
    small: str
    large: str


CURVES: tuple[Curve, ...] = ("linear", "curvilinear")
ALPHAS = np.linspace(-1.0, 2.0, 25)


def point(
    small: Float[Array, " n"], large: Float[Array, " n"], alpha: float, curve: Curve
) -> Float[Array, " n"]:
    if curve == "linear":
        return alpha * large + (1 - alpha) * small
    return jnp.sin(alpha * jnp.pi / 2) * large + jnp.cos(alpha * jnp.pi / 2) * small


def trace(
    curve: Curve,
    network: Network,
    small: Model,
    large: Model,
    train: datasets.Split,
    test: datasets.Split,
) -> Table:
    params, static = eqx.partition(small, eqx.is_inexact_array)
    xs, unravel = ravel_pytree(params)
    xl, _ = ravel_pytree(eqx.filter(large, eqx.is_inexact_array))
    rows = []
    for alpha in ALPHAS:
        model = eqx.combine(unravel(point(xs, xl, float(alpha), curve)), static)
        rows.append(
            (
                alpha,
                *networks.evaluate(network, model, train),
                *networks.evaluate(network, model, test),
            )
        )
    return np.array(rows).T


def run(config: InterpolationConfig) -> str:
    def work(folder: Path) -> None:
        small, large = runs.load_config(config.small), runs.load_config(config.large)
        if small.network != large.network:
            raise ValueError(
                f"{config.small} is {small.network} but {config.large} is {large.network}"
            )
        network = NETWORKS[small.network]
        train, test = runs.train_split(small), datasets.load(network.dataset).test
        models = runs.load_model(config.small), runs.load_model(config.large)
        for curve in CURVES:
            np.save(folder / f"{curve}.npy", trace(curve, network, *models, train, test))

    return tracking.execute("interpolation", asdict(config), work)


def tables(config: InterpolationConfig) -> dict[Curve, Table]:
    name = tracking.unit_id(asdict(config))
    tracking.stored_config("interpolation", name)
    folder = tracking.directory("interpolation", name)
    return {curve: np.load(folder / f"{curve}.npy") for curve in CURVES}


def main(config: ConfigDict) -> None:
    print(
        run(
            InterpolationConfig(
                runs.run_id(config.small.to_dict()), runs.run_id(config.large.to_dict())
            )
        )
    )


if __name__ == "__main__":
    flag = config_flags.DEFINE_config_file("config", f"{tracking.ROOT}/configs/interpolation.py")
    app.run(lambda _: main(flag.value))
