# Reproduces one result of Keskar et al. 2017 (arXiv:1609.04836) on one network, C1 on CIFAR-10.
# Don't add other models, datasets or experiments, or split this into modules.
#
# Large batches are exact: never use gradient accumulation or ghost batch norm, or split a batch
# across GPUs. Each makes BatchNorm normalise over fewer examples than the batch size.

import argparse
import copy
import io
import itertools
import json
import time
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Literal, NamedTuple, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import snapshot_download
from jaxtyping import Float, Float64, Int64, UInt8
from matplotlib.figure import Figure
from PIL import Image
from safetensors.torch import save_file
from scipy.optimize import Bounds, minimize
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

Space = Literal["full", "random"]


class Dataset(NamedTuple):
    images: UInt8[Tensor, "n 3 32 32"]
    labels: Int64[Tensor, " n"]


DEVICE = torch.accelerator.current_accelerator(check_available=True) or torch.device("cpu")
SPACES: tuple[Space, ...] = ("full", "random")
EPSILONS = (1e-3, 5e-4)
SUBSPACE = 100
SEARCH_ITERATIONS = 10
SUBSPACE_ROWS = 1 << 16
# BatchNorm normalises per chunk, so the chunk size is part of what the loss means.
EVAL_CHUNK = 5000
PATIENCE = 5
MIN_DELTA = 1e-4


# 180MB as uint8, so both splits live on the device whole.
def load() -> tuple[Dataset, Dataset]:
    repo = snapshot_download("uoft-cs/cifar10", repo_type="dataset", allow_patterns="*.parquet")
    splits = []
    for split in ("train", "test"):
        files = sorted(Path(repo).glob(f"*/{split}-*.parquet"))
        table = pa.concat_tables(pq.read_table(f, columns=["img", "label"]) for f in files)
        pngs = table.column("img").combine_chunks().field("bytes").to_pylist()
        images = np.stack([np.asarray(Image.open(io.BytesIO(png))) for png in pngs])
        labels = table.column("label").to_numpy().astype(np.int64)
        splits.append(
            Dataset(
                torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().to(DEVICE),
                torch.from_numpy(labels).to(DEVICE),
            )
        )
    train_set, test_set = splits
    return train_set, test_set


# The paper's C1, as `shallownet` in the authors' network_zoo.py (Keras 1.0.8 on Theano).
# Where the paper's text disagrees, their code wins: its convolutions have stride 1, not 2.
def convnet(seed: int) -> nn.Sequential:
    # track_running_stats=False is Keras 1's mode=2: BatchNorm uses batch statistics in eval
    # mode too, so the loss depends on the weights alone.
    norm1d = partial(nn.BatchNorm1d, eps=1e-5, track_running_stats=False)
    norm2d = partial(nn.BatchNorm2d, eps=1e-5, track_running_stats=False)
    # padding=1 is border_mode="same" on Theano; TensorFlow's pads only the bottom and right.
    # Two pools leave 8 x 8 of the 32 x 32 image.
    model = nn.Sequential(
        *(nn.Conv2d(3, 64, 5, padding="same"), norm2d(64), nn.ReLU(inplace=True)),
        nn.MaxPool2d(3, stride=2, padding=1),
        *(nn.Conv2d(64, 64, 5, padding="same"), norm2d(64), nn.ReLU(inplace=True)),
        nn.MaxPool2d(3, stride=2, padding=1),
        nn.Flatten(),
        *(
            nn.Linear(64 * 8 * 8, 384),
            norm1d(384),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        ),
        *(nn.Linear(384, 192), norm1d(192), nn.ReLU(inplace=True), nn.Dropout(0.5)),
        nn.Linear(192, 10),
    )
    generator = torch.Generator().manual_seed(seed)
    for module in model:
        if isinstance(module, nn.Linear | nn.Conv2d):
            nn.init.xavier_uniform_(module.weight, generator=generator)
            nn.init.zeros_(cast(Tensor, module.bias))
    return model.to(DEVICE)


def chunk_losses(
    model: nn.Module, dataset: Dataset, size: int
) -> Iterator[tuple[Float[Tensor, ""], Float[Tensor, ""]]]:
    if len(dataset.labels) % size:
        raise ValueError(f"{len(dataset.labels)} examples are not a multiple of {size}")
    for images, labels in zip(dataset.images.split(size), dataset.labels.split(size), strict=True):
        logits = model(images.float() / 255)
        accuracy = (logits.argmax(-1) == labels).float().mean()
        yield F.cross_entropy(logits, labels), accuracy


@torch.no_grad()
def evaluate(model: nn.Module, dataset: Dataset, eval_chunk: int) -> tuple[float, float]:
    model.eval()
    results = [torch.stack(pair) for pair in chunk_losses(model, dataset, eval_chunk)]
    loss, accuracy = torch.stack(results).mean(0).tolist()
    return loss, accuracy


# The random n x 100 matrix A, a block of rows at a time and regenerated on every pass: the
# whole A is 700MB.
def random_blocks(
    seed: int, n: int, device: torch.device
) -> Iterator[tuple[slice, Float[Tensor, "r p"]]]:
    generator = torch.Generator(device).manual_seed(seed)
    for start in range(0, n, SUBSPACE_ROWS):
        rows = slice(start, min(start + SUBSPACE_ROWS, n))
        shape = (rows.stop - rows.start, SUBSPACE)
        yield rows, torch.randn(shape, generator=generator, device=device)


# Metric 2.1: the largest rise in training loss within the box C_eps around the weights, found
# by 10 iterations of L-BFGS-B, as a percentage of 1 + loss. One value per epsilon.
def sharpness(
    model: nn.Module, dataset: Dataset, eval_chunk: int, space: Space, seed: int
) -> list[float]:
    # The search moves the weights, so it works on a copy.
    model = copy.deepcopy(model).eval()
    x = parameters_to_vector(model.parameters()).detach().clone()

    def project(v: Float[Tensor, " n"]) -> Float64[np.ndarray, " p"]:
        if space == "random":
            blocks = random_blocks(seed, len(x), x.device)
            v = cast(Tensor, sum(block.T @ v[rows] for rows, block in blocks))
        return v.cpu().numpy().astype(np.float64)

    if space == "full":
        coordinates = project(x)
    else:
        blocks = random_blocks(seed, len(x), x.device)
        gram = cast(Tensor, sum(block.T @ block for _, block in blocks))
        coordinates = np.linalg.solve(gram.cpu().numpy().astype(np.float64), project(x))
    box = np.abs(coordinates) + 1
    pieces = len(dataset.labels) // eval_chunk
    losses: list[float] = []
    scale = 1.0

    def negated_loss(y: Float64[np.ndarray, " p"]) -> tuple[float, Float64[np.ndarray, " p"]]:
        step = torch.from_numpy(y.astype(np.float32)).to(x.device)
        if space == "random":
            blocks = random_blocks(seed, len(x), x.device)
            step = torch.cat([block @ step for _, block in blocks])
        vector_to_parameters(x + step, model.parameters())
        model.zero_grad()
        value = 0.0
        for loss, _ in chunk_losses(model, dataset, eval_chunk):
            (loss / pieces).backward()
            value += loss.item() / pieces
        losses.append(value)
        grad = parameters_to_vector(cast(Tensor, p.grad) for p in model.parameters())
        return -value / scale, -project(grad) / scale

    # Inside a box, L-BFGS-B's steps scale with the objective, and at a minimum the gradient is
    # tiny: unscaled, 10 iterations cover a sliver of the box. Dividing by the gradient norm at
    # x makes the first step unit length, as L-BFGS-B does unboxed.
    scale = float(np.linalg.norm(negated_loss(np.zeros(box.size))[1])) or 1.0

    values = []
    for epsilon in EPSILONS:
        losses.clear()
        minimize(
            negated_loss,
            np.zeros(box.size),
            jac=True,
            method="L-BFGS-B",
            bounds=Bounds(-epsilon * box, epsilon * box),
            options={"maxiter": SEARCH_ITERATIONS},
        )
        values.append(100 * (max(losses) - losses[0]) / (1 + losses[0]))
    return values


def train(
    workdir: Path,
    train_set: Dataset,
    test_set: Dataset,
    batch_size: int,
    seed: int,
    epochs: int | None = None,
    spaces: tuple[Space, ...] = SPACES,
    trace: bool = False,
    eval_chunk: int = EVAL_CHUNK,
) -> Path:
    folder = workdir / f"convnet-cifar10-{batch_size}-{seed}-{time.time_ns() // 10**6}"
    folder.mkdir(parents=True)
    config = {"batch_size": batch_size, "seed": seed, "epochs": epochs}
    (folder / "config.json").write_text(json.dumps(config))

    # Runs of one seed share the initial weights whatever their batch size.
    init_seed, shuffle_seed, dropout_seed, subspace_seed = (
        int(state) for state in np.random.SeedSequence(seed).generate_state(4)
    )
    model = convnet(init_seed)
    start = parameters_to_vector(model.parameters()).detach().clone()
    shuffle = torch.Generator().manual_seed(shuffle_seed)
    torch.manual_seed(dropout_seed)
    adam = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, stale = float("inf"), 0
    history: list[dict[str, float]] = []
    for epoch in itertools.count(1):
        model.train()
        # Keras trains on the short last batch too.
        order = torch.randperm(len(train_set.labels), generator=shuffle).to(DEVICE)
        for batch in order.split(batch_size):
            loss = F.cross_entropy(
                model(train_set.images[batch].float() / 255), train_set.labels[batch]
            )
            adam.zero_grad()
            loss.backward()
            adam.step()
        train_loss, train_accuracy = evaluate(model, train_set, eval_chunk)
        test_loss, test_accuracy = evaluate(model, test_set, eval_chunk)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
        }
        if train_loss < best - MIN_DELTA:
            best, stale = train_loss, 0
        else:
            stale += 1
        last = epoch == epochs if epochs else stale >= PATIENCE
        if trace or last:
            for space in spaces:
                values = sharpness(model, train_set, eval_chunk, space, subspace_seed)
                for epsilon, value in zip(EPSILONS, values, strict=True):
                    record[f"sharpness/{space}/eps{epsilon:g}"] = value
        history.append(record)
        line = json.dumps(record)
        print(line, flush=True)
        with (folder / "log.jsonl").open("a") as log:
            log.write(f"{line}\n")
        if last:
            break
    save_file(model.state_dict(), folder / "weights.safetensors")

    title = f"Batch {batch_size}, seed {seed}"
    figure = Figure(figsize=(5, 3.5))
    ax = figure.subplots()
    for split in ("train", "test"):
        accuracy = [100 * record[f"{split}_accuracy"] for record in history]
        ax.plot(range(1, len(history) + 1), accuracy, label=split)
    ax.set(xlabel="Epoch", ylabel="Accuracy (%)", title=title)
    ax.legend()
    figure.savefig(folder / "training-curves.png", dpi=150, bbox_inches="tight")

    if trace and spaces:
        figure = Figure(figsize=(5, 3.5))
        ax = figure.subplots()
        for index, space in enumerate(spaces):
            for epsilon, style in zip(EPSILONS, ("-", "--"), strict=True):
                ax.loglog(
                    [record["train_loss"] for record in history],
                    [record[f"sharpness/{space}/eps{epsilon:g}"] for record in history],
                    style,
                    color=f"C{index}",
                    label=f"{space} space, ε={epsilon:g}",
                )
        ax.set(xlabel="Train cross entropy", ylabel="Sharpness", title=title)
        # Training runs left to right, as in the paper's Figure 6.
        ax.invert_xaxis()
        ax.legend(fontsize="small")
        figure.savefig(folder / "sharpness-vs-loss.png", dpi=150, bbox_inches="tight")

    end = parameters_to_vector(model.parameters()).detach()
    results = history[-1] | {"distance_from_start": (end - start).norm().item()}
    # Written last: a folder with results.json is a finished run.
    (folder / "results.json").write_text(json.dumps(results, indent=2))
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, help="default: until the train loss stalls")
    parser.add_argument("--spaces", nargs="+", choices=SPACES, default=SPACES)
    parser.add_argument("--trace", action="store_true", help="measure sharpness every epoch")
    parser.add_argument("--workdir", type=Path, default=Path(__file__).parent / "artifacts")
    options = vars(parser.parse_args())
    print(train(options.pop("workdir"), *load(), **options))
