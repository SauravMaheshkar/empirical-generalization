import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import equinox as eqx
import jax
import numpy as np
import optax
from jaxtyping import Float, Int, PRNGKeyArray
from ml_collections import ConfigDict, config_dict

import datasets
import networks
import tracking
from networks import NETWORKS, Model, NetworkName


@dataclass(frozen=True)
class TrainConfig:
    network: NetworkName
    batch_size: int
    seed: int
    max_epochs: int
    early_stopping: bool
    patience: int
    optimizer: str
    learning_rate: float
    proximal: bool
    proximal_steps: int
    proximal_weight: float
    augment: bool
    keep_iterates: bool
    warm_start_run: str | None
    warm_start_epoch: int | None
    train_subset: int | None


# Split streams, not one seed key with indices folded in: that would hand init's layer i,
# training's epoch i and the subspace's block i the same key.
class SeedKeys(NamedTuple):
    init: PRNGKeyArray
    train: PRNGKeyArray
    subspace: PRNGKeyArray


@dataclass(frozen=True)
class History:
    epoch: Int[np.ndarray, " epochs"]
    train_loss: Float[np.ndarray, " epochs"]
    train_accuracy: Float[np.ndarray, " epochs"]
    test_loss: Float[np.ndarray, " epochs"]
    test_accuracy: Float[np.ndarray, " epochs"]
    seconds: Float[np.ndarray, " epochs"]


def train_config() -> ConfigDict:
    config = ConfigDict()
    config.network = config_dict.placeholder(str)
    config.batch_size = config_dict.placeholder(int)
    config.seed = 0
    config.max_epochs = 100
    config.early_stopping = True
    config.patience = 10
    config.optimizer = "adam"
    config.learning_rate = 1e-3
    config.proximal = False
    config.proximal_steps = 3
    config.proximal_weight = 1e-3
    config.augment = False
    config.keep_iterates = False
    config.warm_start_run = config_dict.placeholder(str)
    config.warm_start_epoch = config_dict.placeholder(int)
    config.train_subset = config_dict.placeholder(int)
    return config


def run_id(fields: dict[str, object]) -> str:
    return tracking.unit_id(asdict(TrainConfig(**fields)))


def select(fields: dict[str, object], vary: str) -> list[str]:
    wanted = json.loads(json.dumps(asdict(TrainConfig(**fields))))
    matches = []
    for path in (tracking.ARTIFACTS / "train").glob("*/config.json"):
        stored = json.loads(path.read_text())
        if all(stored[k] == v for k, v in wanted.items() if k != vary):
            matches.append((stored[vary], path.parent.name))
    if not matches:
        raise LookupError(f"no finished training run matches {wanted} with {vary} free")
    return [name for _, name in sorted(matches)]


def seed_keys(seed: int) -> SeedKeys:
    return SeedKeys(*jax.random.split(jax.random.key(seed), 3))


def train_split(config: TrainConfig) -> datasets.Split:
    train = datasets.load(NETWORKS[config.network].dataset).train
    return train if config.train_subset is None else train.subset(config.train_subset, seed=0)


def iterate_file(epoch: int) -> str:
    return f"iterate-{epoch}"


def load_config(name: str) -> TrainConfig:
    return TrainConfig(**tracking.stored_config("train", name))


def load_model(name: str, file: str = "final") -> Model:
    network = NETWORKS[load_config(name).network]
    path = tracking.directory("train", name) / f"{file}.eqx"
    return eqx.tree_deserialise_leaves(path, networks.template(network)[0])


def load_history(name: str) -> History:
    rows = json.loads((tracking.directory("train", name) / "history.json").read_text())
    return History(**{column: np.array([row[column] for row in rows]) for column in rows[0]})


def distance(a: Model, b: Model) -> float:
    weights = (eqx.filter(a, eqx.is_inexact_array), eqx.filter(b, eqx.is_inexact_array))
    return float(optax.tree.norm(optax.tree.sub(*weights)))


def write(
    folder: Path,
    start: Model,
    final: Model,
    history: list[dict[str, float]],
    iterates: list[Model],
) -> None:
    models = {"start": start, "final": final}
    models |= {iterate_file(epoch): m for epoch, m in enumerate(iterates, start=1)}
    for file, model in models.items():
        eqx.tree_serialise_leaves(folder / f"{file}.eqx", model)
    (folder / "history.json").write_text(json.dumps(history))
