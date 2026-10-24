import numpy as np
from absl import app, flags
from matplotlib.figure import Figure
from ml_collections import ConfigDict, config_flags

import sharpness
import tracking
from interpolation import InterpolationConfig, tables
from networks import NetworkName
from runs import distance, load_config, load_history, load_model, run_id, select
from sharpness import EPSILONS, Result, SharpnessConfig, Space

Selector = dict[str, object]

BATCHES = ("small batch", "large batch")


def network_of(*runs: str) -> NetworkName:
    networks = {load_config(run).network for run in runs}
    if len(networks) != 1:
        raise ValueError(f"runs span networks {sorted(networks)}; draw one network at a time")
    return networks.pop()


def mean_std(values: list[float]) -> str:
    std = np.std(values, ddof=1) if len(values) > 1 else 0.0
    return f"{np.mean(values):.2f} ± {std:.2f}"


def sharpness_of(
    runs: list[str],
    epsilon: float,
    space: Space = "full",
    iterates: tuple[int | None, ...] = (None,),
) -> list[Result]:
    return [
        sharpness.read(SharpnessConfig(run, epsilon, space, i)) for run in runs for i in iterates
    ]


def publish_table(row: dict[str, str]) -> None:
    print("| " + " | ".join(row) + " |")
    print("|" + "---|" * len(row))
    print("| " + " | ".join(row.values()) + " |")


def publish_figure(name: str, figure: Figure) -> None:
    path = tracking.FIGURES / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    print(path)


def generalization_table(small: Selector, large: Selector) -> None:
    small_runs, large_runs = select(small, "seed"), select(large, "seed")
    network = network_of(*small_runs, *large_runs)
    row = {"network": network}
    for batch, group in zip(BATCHES, (small_runs, large_runs), strict=True):
        histories = [load_history(run) for run in group]
        row[f"train accuracy, {batch}"] = mean_std(
            [100 * float(h.train_accuracy[-1]) for h in histories]
        )
        row[f"test accuracy, {batch}"] = mean_std(
            [100 * float(h.test_accuracy[-1]) for h in histories]
        )
    travelled = {
        run: distance(load_model(run), load_model(run, "start"))
        for run in (*small_runs, *large_runs)
    }
    pairs = zip(small_runs, large_runs, strict=True)
    row["distance travelled, small / large"] = mean_std(
        [travelled[a] / travelled[b] for a, b in pairs]
    )
    publish_table(row)


def sharpness_table(small: Selector, large: Selector, space: Space) -> None:
    small_runs, large_runs = select(small, "seed"), select(large, "seed")
    network = network_of(*small_runs, *large_runs)
    row = {"network": network}
    for batch, group in zip(BATCHES, (small_runs, large_runs), strict=True):
        for epsilon in EPSILONS:
            values = [r.value for r in sharpness_of(group, epsilon, space)]
            row[f"{batch}, eps={epsilon:g}"] = mean_std(values)
    publish_table(row)


def remedy_table(small: Selector, large: Selector) -> None:
    small_runs, large_runs = select(small, "seed"), select(large, "seed")
    network = network_of(*small_runs, *large_runs)
    row = {"network": network}
    for batch, group in zip(BATCHES, (small_runs, large_runs), strict=True):
        row[f"test accuracy, {batch}"] = mean_std(
            [100 * float(load_history(run).test_accuracy[-1]) for run in group]
        )
    for epsilon in EPSILONS:
        values = [r.value for r in sharpness_of(large_runs, epsilon)]
        row[f"large-batch sharpness, eps={epsilon:g}"] = mean_std(values)
    publish_table(row)


def training_curves(small: Selector, large: Selector) -> None:
    small_run, large_run = run_id(small), run_id(large)
    network = network_of(small_run, large_run)
    figure = Figure(figsize=(5, 3.5))
    ax = figure.subplots()
    for batch, run in zip(BATCHES, (small_run, large_run), strict=True):
        history = load_history(run)
        ax.plot(history.epoch, 100 * history.train_accuracy, "-", label=f"{batch}, train")
        ax.plot(history.epoch, 100 * history.test_accuracy, "--", label=f"{batch}, test")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Training curves: {network}")
    ax.legend()
    publish_figure(f"training-curves-{network}", figure)


def interpolation_curves(small: Selector, large: Selector) -> None:
    small_run, large_run = run_id(small), run_id(large)
    network = network_of(small_run, large_run)
    for curve, table in tables(InterpolationConfig(small_run, large_run)).items():
        alphas, train_loss, train_accuracy, test_loss, test_accuracy = table
        figure = Figure(figsize=(5, 3.5))
        loss_ax = figure.subplots()
        accuracy_ax = loss_ax.twinx()
        loss_ax.plot(alphas, train_loss, "b-", label="Train")
        loss_ax.plot(alphas, test_loss, "b--", label="Test")
        accuracy_ax.plot(alphas, 100 * train_accuracy, "r-")
        accuracy_ax.plot(alphas, 100 * test_accuracy, "r--")
        loss_ax.set_xlabel("alpha (0 = small batch, 1 = large batch)")
        loss_ax.set_ylabel("Cross Entropy", color="b")
        accuracy_ax.set_ylabel("Accuracy", color="r")
        loss_ax.legend(loc="upper left")
        loss_ax.set_title(f"{curve.capitalize()} interpolation: {network}")
        publish_figure(f"interpolation-{curve}-{network}", figure)


def batch_sweep(runs: Selector) -> None:
    order = select(runs, "batch_size")
    network = network_of(*order)
    batches = [load_config(run).batch_size for run in order]
    figure = Figure(figsize=(5, 3.5))
    accuracy_ax = figure.subplots()
    sharp_ax = accuracy_ax.twinx()
    accuracy_ax.plot(
        batches, [100 * float(load_history(run).test_accuracy[-1]) for run in order], "b-o"
    )
    for epsilon, style in zip(EPSILONS, ("r-", "r--"), strict=True):
        values = [r.value for r in sharpness_of(order, epsilon)]
        sharp_ax.plot(batches, values, style, label=f"{epsilon:.0E}")
    accuracy_ax.set_xlabel("Batch Size")
    accuracy_ax.set_ylabel("Testing Accuracy", color="b")
    sharp_ax.set_ylabel("Sharpness", color="r")
    sharp_ax.legend()
    accuracy_ax.set_title(f"Batch-size sweep: {network}")
    publish_figure(f"batch-sweep-{network}", figure)


def warm_starts(source: Selector, runs: Selector) -> None:
    source_run = run_id(source)
    order = select({**runs, "warm_start_run": source_run}, "warm_start_epoch")
    network = network_of(source_run, *order)
    at = np.array([load_config(run).warm_start_epoch for run in order])
    figure = Figure(figsize=(5, 6))
    accuracy_ax, sharp_ax = figure.subplots(2, 1, sharex=True)
    small_test = 100 * load_history(source_run).test_accuracy[at - 1]
    accuracy_ax.plot(at, small_test, "b-", label="small batch")
    warm_test = [100 * float(load_history(run).test_accuracy[-1]) for run in order]
    accuracy_ax.plot(at, warm_test, "r-", label="large batch, warm-started")
    accuracy_ax.set_ylabel("Testing Accuracy")
    accuracy_ax.legend()
    for epsilon, style in zip(EPSILONS, ("-", "--"), strict=True):
        values = [r.value for r in sharpness_of(order, epsilon)]
        sharp_ax.semilogy(at, values, style, label=f"{epsilon:.0E}")
    sharp_ax.set_xlabel("Small-batch epochs before switching")
    sharp_ax.set_ylabel("Sharpness")
    sharp_ax.legend()
    accuracy_ax.set_title(f"Warm starts: {network}")
    publish_figure(f"warm-start-{network}", figure)


def sharpness_vs_loss(small: Selector, large: Selector, stride: int) -> None:
    small_run, large_run = run_id(small), run_id(large)
    network = network_of(small_run, large_run)
    figure = Figure(figsize=(5, 3.5))
    ax = figure.subplots()
    for batch, run in zip(BATCHES, (small_run, large_run), strict=True):
        # A run with patience can stop before max_epochs; it has iterates up to here.
        epochs = int(load_history(run).epoch[-1])
        iterates = tuple(range(stride, epochs + 1, stride))
        for epsilon, style in zip(EPSILONS, ("-", "--"), strict=True):
            results = sharpness_of([run], epsilon, "full", iterates)
            losses, values = [r.loss for r in results], [r.value for r in results]
            ax.loglog(losses, values, style, label=f"{batch}, {epsilon:.0E}")
    ax.set_xlabel("Cross Entropy")
    ax.set_ylabel("Sharpness")
    ax.legend()
    ax.set_title(f"Sharpness along training: {network}")
    publish_figure(f"sharpness-vs-loss-{network}", figure)


FIGURES = {
    "generalization": generalization_table,
    "sharpness": sharpness_table,
    "remedy": remedy_table,
    "training-curves": training_curves,
    "interpolation": interpolation_curves,
    "batch-sweep": batch_sweep,
    "warm-start": warm_starts,
    "sharpness-vs-loss": sharpness_vs_loss,
}


def main(config: ConfigDict) -> None:
    fields = config.to_dict()
    FIGURES[fields.pop("figure")](**fields)


if __name__ == "__main__":
    flag = config_flags.DEFINE_config_file("config")
    flags.mark_flag_as_required("config")
    app.run(lambda _: main(flag.value))
