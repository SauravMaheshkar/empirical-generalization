import json
from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from absl import app, flags
from flax import nnx
from jax.flatten_util import ravel_pytree
from jaxtyping import Float
from matplotlib.figure import Figure
from ml_collections import ConfigDict

from src.datasets import load
from src.loss import evaluate
from src.models import load_config, load_model


@dataclass(frozen=True)
class Run:
    folder: Path
    config: ConfigDict
    metrics: dict[str, Float[np.ndarray, " epochs"]]

    def final(self, metric: str) -> float:
        return float(self.metrics[metric][-1])


FIGURE = flags.DEFINE_enum(
    "figure",
    None,
    [
        "results",
        "training-curves",
        "interpolation",
        "batch-sweep",
        "warm-start",
        "sharpness-vs-loss",
    ],
    "The figure to draw, or results to fill the README's results tables.",
)
RUNS = flags.DEFINE_list("runs", None, "Names of the finished runs it draws from.")
WORKDIR = flags.DEFINE_string("workdir", "artifacts", "Folder holding the runs.")
README = flags.DEFINE_string("readme", "README.md", "The README whose results tables to fill.")
flags.mark_flags_as_required(["figure", "runs"])

ALPHAS = np.linspace(-1.0, 2.0, 25)

REMEDY = {
    "test, ours": "test_accuracy",
    "ε=1e-3 sharpness, ours": "sharpness/full/eps0.001",
    "ε=5e-4 sharpness, ours": "sharpness/full/eps0.0005",
}
TABLES = {
    "generalization": {
        "train, ours": "train_accuracy",
        "test, ours": "test_accuracy",
        "distance, ours": "distance_from_start",
    },
    "sharpness-full": {
        "ε=1e-3, ours": "sharpness/full/eps0.001",
        "ε=5e-4, ours": "sharpness/full/eps0.0005",
    },
    "sharpness-random": {
        "ε=1e-3, ours": "sharpness/random/eps0.001",
        "ε=5e-4, ours": "sharpness/random/eps0.0005",
    },
    "augmentation": REMEDY,
    "proximal": REMEDY,
}
# The paper's small batch, and its large batch of 10% of the training set.
BATCH_SIZES = {"mnist": (256, 6000), "cifar10": (256, 5000), "cifar100": (256, 5000)}


# history.json is written last, so a killed run is refused.
def load_runs(workdir: Path, names: list[str]) -> list[Run]:
    runs = []
    for name in names:
        folder = workdir / name
        if not (folder / "history.json").exists():
            raise LookupError(f"{folder} is not a finished run")
        rows = json.loads((folder / "history.json").read_text())
        columns = dict.fromkeys(column for row in rows for column in row)
        metrics = {c: np.array([row.get(c, np.nan) for row in rows]) for c in columns}
        runs.append(Run(folder, load_config(folder), metrics))
    setups = {(run.config.model_name, run.config.dataset) for run in runs}
    if len(setups) != 1:
        raise ValueError(f"runs span {sorted(setups)}; draw one model and dataset at a time")
    return runs


# Every comparison in the paper is a small batch (SB) against a large one (LB), so runs
# split on batch size, each side ordered by seed so a seed's two runs pair up.
def split(runs: list[Run]) -> tuple[list[Run], list[Run]]:
    sizes = sorted({run.config.batch_size for run in runs})
    if len(sizes) != 2:
        raise ValueError(f"expected one small and one large batch size, got {sizes}")
    small, large = (
        sorted((r for r in runs if r.config.batch_size == size), key=lambda r: r.config.seed)
        for size in sizes
    )
    return small, large


def pair(runs: list[Run]) -> tuple[Run, Run]:
    small, large = split(runs)
    if len(small) != 1 or len(large) != 1:
        raise ValueError("draws one small- and one large-batch run")
    return small[0], large[0]


def label(runs: list[Run]) -> str:
    return f"{runs[0].config.model_name}-{runs[0].config.dataset}"


def publish_figure(workdir: Path, name: str, figure: Figure) -> None:
    path = workdir / "figures" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    print(path)


# Rows are keyed by model, dataset and batch alone, so a run from any other experiment
# would overwrite the paper-comparison rows unnoticed: every check below guards that.
def results(readme: Path, runs: list[Run]) -> None:
    small, large = split(runs)
    for run in runs:
        if run.config.epochs is not None:
            raise ValueError(f"{run.folder.name} trained a fixed {run.config.epochs} epochs")
        if run.config.warm_start_run is not None:
            raise ValueError(f"{run.folder.name} is warm-started")
    setup = (runs[0].config.model_name, runs[0].config.dataset)
    batches = (small[0].config.batch_size, large[0].config.batch_size)
    if batches != BATCH_SIZES[setup[1]]:
        raise ValueError(f"{setup[1]} is compared at {BATCH_SIZES[setup[1]]}, not {batches}")
    seeds = [[r.config.seed for r in side] for side in (small, large)]
    if seeds[0] != seeds[1] or len(set(seeds[0])) != len(seeds[0]):
        raise ValueError(f"both batch sizes need the same distinct seeds, got {seeds}")
    remedies = [{(r.config.augment, r.config.proximal) for r in side} for side in (small, large)]
    if any(len(side) != 1 for side in remedies):
        raise ValueError(f"each batch size mixes (augment, proximal) runs: {remedies}")
    match remedies[0].pop(), remedies[1].pop():
        case (False, False), (False, False):
            tables = ["generalization", "sharpness-full", "sharpness-random"]
        case (True, False), (True, False):
            tables = ["augmentation"]
        case (False, False), (False, True):
            tables = ["proximal"]
        case remedy:
            raise ValueError(f"no results table for (augment, proximal) = {remedy} (small, large)")
    lines = readme.read_text().splitlines()
    for table in tables:
        start = lines.index(f"<!-- results: {table} -->") + 1
        header = [cell.strip() for cell in lines[start].strip().strip("|").split("|")]
        filled = 0
        index = start + 2
        while index < len(lines) and lines[index].startswith("|"):
            cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
            model, dataset, batch = (cells[header.index(c)] for c in ("model", "dataset", "batch"))
            if (model.strip("`"), dataset.strip("`")) == setup:
                side = {"small": small, "large": large}[batch]
                for column, metric in TABLES[table].items():
                    scale = 100 if metric.endswith("accuracy") else 1
                    values = [scale * r.final(metric) for r in side]
                    std = np.std(values, ddof=1) if len(values) > 1 else 0.0
                    cells[header.index(column)] = f"{np.mean(values):.2f} ± {std:.2f}"
                lines[index] = "| " + " | ".join(cells) + " |"
                filled += 1
            index += 1
        if not filled:
            raise LookupError(f"{readme} has no {table} rows for {setup}")
    readme.write_text("\n".join(lines) + "\n")


def training_curves(workdir: Path, runs: list[Run]) -> None:
    figure = Figure(figsize=(5, 3.5))
    ax = figure.subplots()
    for batch, run in zip(("small batch", "large batch"), pair(runs), strict=True):
        epochs = run.metrics["epoch"]
        ax.plot(epochs, 100 * run.metrics["train_accuracy"], "-", label=f"{batch}, train")
        ax.plot(epochs, 100 * run.metrics["test_accuracy"], "--", label=f"{batch}, test")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Training curves: {label(runs)}")
    ax.legend()
    publish_figure(workdir, f"training-curves-{label(runs)}", figure)


def interpolation_curves(workdir: Path, runs: list[Run]) -> None:
    small, large = pair(runs)
    config = small.config
    train_dataset, test_dataset = load(config.dataset)
    graphdef, weights, rest = nnx.split(load_model(small.folder), nnx.Param, ...)
    small_weights, unravel = ravel_pytree(weights)
    large_weights, _ = ravel_pytree(nnx.state(load_model(large.folder), nnx.Param))
    paths = {
        "linear": lambda a: a * large_weights + (1 - a) * small_weights,
        "curvilinear": lambda a: (
            jnp.sin(a * jnp.pi / 2) * large_weights + jnp.cos(a * jnp.pi / 2) * small_weights
        ),
    }
    for curve, path in paths.items():
        rows = []
        for alpha in ALPHAS:
            model = nnx.merge(graphdef, unravel(path(float(alpha))), rest)
            rows.append(
                (
                    *evaluate(model, train_dataset, config.eval_chunk),
                    *evaluate(model, test_dataset, config.eval_chunk),
                )
            )
        train_loss, train_accuracy, test_loss, test_accuracy = np.array(rows).T
        figure = Figure(figsize=(5, 3.5))
        loss_ax = figure.subplots()
        accuracy_ax = loss_ax.twinx()
        loss_ax.plot(ALPHAS, train_loss, "b-", label="Train")
        loss_ax.plot(ALPHAS, test_loss, "b--", label="Test")
        accuracy_ax.plot(ALPHAS, 100 * train_accuracy, "r-")
        accuracy_ax.plot(ALPHAS, 100 * test_accuracy, "r--")
        loss_ax.set_xlabel("alpha (0 = small batch, 1 = large batch)")
        loss_ax.set_ylabel("Cross Entropy", color="b")
        accuracy_ax.set_ylabel("Accuracy", color="r")
        loss_ax.legend(loc="upper left")
        loss_ax.set_title(f"{curve.capitalize()} interpolation: {label(runs)}")
        publish_figure(workdir, f"interpolation-{curve}-{label(runs)}", figure)


def batch_sweep(workdir: Path, runs: list[Run]) -> None:
    runs = sorted(runs, key=lambda r: r.config.batch_size)
    batches = [r.config.batch_size for r in runs]
    figure = Figure(figsize=(5, 3.5))
    accuracy_ax = figure.subplots()
    sharp_ax = accuracy_ax.twinx()
    accuracy_ax.plot(batches, [100 * r.final("test_accuracy") for r in runs], "b-o")
    for epsilon, style in zip(runs[0].config.sharpness_epsilons, ("r-", "r--"), strict=False):
        values = [r.final(f"sharpness/full/eps{epsilon:g}") for r in runs]
        sharp_ax.plot(batches, values, style, label=f"{epsilon:.0E}")
    accuracy_ax.set_xlabel("Batch Size")
    accuracy_ax.set_ylabel("Testing Accuracy", color="b")
    sharp_ax.set_ylabel("Sharpness", color="r")
    sharp_ax.legend()
    accuracy_ax.set_title(f"Batch-size sweep: {label(runs)}")
    publish_figure(workdir, f"batch-sweep-{label(runs)}", figure)


def warm_starts(workdir: Path, runs: list[Run]) -> None:
    runs = sorted(runs, key=lambda r: r.config.warm_start_epoch)
    sources = {r.config.warm_start_run for r in runs}
    if len(sources) != 1:
        raise ValueError(f"warm starts from {sorted(map(str, sources))}; draw one source")
    (source,) = load_runs(workdir, list(sources))
    switch_epochs = np.array([r.config.warm_start_epoch for r in runs])
    # Looked up by epoch, not index: epoch 0 is the initial weights, which history.json has
    # no row for, and an early-stopped source has no rows past its last epoch.
    by_epoch = dict(zip(source.metrics["epoch"], source.metrics["test_accuracy"], strict=True))
    source_test = [100 * by_epoch.get(epoch, np.nan) for epoch in switch_epochs]
    figure = Figure(figsize=(5, 6))
    accuracy_ax, sharp_ax = figure.subplots(2, 1, sharex=True)
    accuracy_ax.plot(switch_epochs, source_test, "b-", label="small batch")
    warm_test = [100 * r.final("test_accuracy") for r in runs]
    accuracy_ax.plot(switch_epochs, warm_test, "r-", label="large batch, warm-started")
    accuracy_ax.set_ylabel("Testing Accuracy")
    accuracy_ax.legend()
    for epsilon, style in zip(runs[0].config.sharpness_epsilons, ("-", "--"), strict=False):
        values = [r.final(f"sharpness/full/eps{epsilon:g}") for r in runs]
        sharp_ax.semilogy(switch_epochs, values, style, label=f"{epsilon:.0E}")
    sharp_ax.set_xlabel("Small-batch epochs before switching")
    sharp_ax.set_ylabel("Sharpness")
    sharp_ax.legend()
    accuracy_ax.set_title(f"Warm starts: {label(runs)}")
    publish_figure(workdir, f"warm-start-{label(runs)}", figure)


def sharpness_vs_loss(workdir: Path, runs: list[Run]) -> None:
    figure = Figure(figsize=(5, 3.5))
    ax = figure.subplots()
    for batch, run in zip(("small batch", "large batch"), pair(runs), strict=True):
        for epsilon, style in zip(run.config.sharpness_epsilons, ("-", "--"), strict=False):
            values = run.metrics[f"sharpness/full/eps{epsilon:g}"]
            measured = ~np.isnan(values)
            ax.loglog(
                run.metrics["train_loss"][measured],
                values[measured],
                style,
                marker="o",
                label=f"{batch}, {epsilon:.0E}",
            )
    ax.set_xlabel("Cross Entropy")
    ax.set_ylabel("Sharpness")
    ax.legend()
    ax.set_title(f"Sharpness along training: {label(runs)}")
    publish_figure(workdir, f"sharpness-vs-loss-{label(runs)}", figure)


def main(argv: list[str]) -> None:
    workdir = Path(WORKDIR.value)
    runs = load_runs(workdir, RUNS.value)
    match FIGURE.value:
        case "results":
            results(Path(README.value), runs)
        case "training-curves":
            training_curves(workdir, runs)
        case "interpolation":
            interpolation_curves(workdir, runs)
        case "batch-sweep":
            batch_sweep(workdir, runs)
        case "warm-start":
            warm_starts(workdir, runs)
        case "sharpness-vs-loss":
            sharpness_vs_loss(workdir, runs)


if __name__ == "__main__":
    app.run(main)
