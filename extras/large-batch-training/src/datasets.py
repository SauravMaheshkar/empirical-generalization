import functools
import io
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import grain
import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from jax.scipy.ndimage import map_coordinates
from jaxtyping import Array, Float, Int32, PRNGKeyArray, UInt8
from PIL import Image

DatasetName = Literal["mnist", "cifar10", "cifar100"]
Images = UInt8[np.ndarray, "n h w c"]
Labels = Int32[np.ndarray, " n"]
Batch = tuple[Images, Labels]


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    image: str
    label: str


@dataclass(frozen=True)
class Split:
    images: Images
    labels: Labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[UInt8[np.ndarray, "h w c"], np.int32]:
        return self.images[index], self.labels[index]

    def subset(self, n: int, seed: int) -> "Split":
        if n > len(self):
            raise ValueError(f"cannot take {n} examples from a split of {len(self)}")
        indices = np.sort(np.random.default_rng(seed).permutation(len(self))[:n])
        return Split(self.images[indices], self.labels[indices])


@dataclass(frozen=True)
class Dataset:
    train: Split
    test: Split


SOURCES: dict[DatasetName, Source] = {
    "mnist": Source("ylecun/mnist", "77f3279092a1c1579b2250db8eafed0ad422088c", "image", "label"),
    "cifar10": Source(
        "uoft-cs/cifar10", "0b2714987fa478483af9968de7c934580d0bb9a2", "img", "label"
    ),
    "cifar100": Source(
        "uoft-cs/cifar100", "aadb3af77e9048adbea6b47c21a81e47dd092ae5", "img", "fine_label"
    ),
}


@functools.cache
def load(name: DatasetName) -> Dataset:
    source = SOURCES[name]
    root = Path(
        snapshot_download(
            source.repo, repo_type="dataset", revision=source.revision, allow_patterns="*.parquet"
        )
    )
    return Dataset(read_split(root, "train", source), read_split(root, "test", source))


def read_split(root: Path, split: str, source: Source) -> Split:
    files = sorted(root.glob(f"*/{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"{source.repo}@{source.revision} has no {split} parquet")
    table = pa.concat_tables(pq.read_table(f, columns=[source.image, source.label]) for f in files)
    pngs = table.column(source.image).combine_chunks().field("bytes").to_pylist()
    images = np.stack([np.asarray(Image.open(io.BytesIO(png))) for png in pngs])
    if images.ndim == 3:
        images = images[..., None]  # greyscale PNGs decode without one
    return Split(images, table.column(source.label).to_numpy().astype(np.int32))


def epoch(split: Split, batch_size: int, seed: int, index: int) -> Iterator[Batch]:
    n = len(split)
    stream = grain.MapDataset.source(split).shuffle(seed=seed).repeat()
    return iter(stream[index * n : (index + 1) * n].batch(batch_size, drop_remainder=True))


# Equal sizes: BN statistics are per chunk.
def chunks(split: Split, size: int) -> Iterator[Batch]:
    if len(split) % size:
        raise ValueError(f"a split of {len(split)} examples is not a multiple of {size}")
    return iter(grain.MapDataset.source(split).batch(size))


def to_unit(images: UInt8[Array, "*b h w c"]) -> Float[Array, "*b h w c"]:
    return images.astype(jnp.float32) / 255.0


# The paper's Keras ImageDataGenerator(rotation_range=10, width_shift_range=0.2,
# height_shift_range=0.2, horizontal_flip=True), fill_mode="nearest".
ROTATION_DEGREES = 10.0
SHIFT_FRACTION = 0.2


def augment_image(key: PRNGKeyArray, image: Float[Array, "h w c"]) -> Float[Array, "h w c"]:
    rotation_key, shift_key, flip_key = jax.random.split(key, 3)
    degrees = jax.random.uniform(
        rotation_key, (), minval=-ROTATION_DEGREES, maxval=ROTATION_DEGREES
    )
    angle = jnp.deg2rad(degrees)
    height, width = image.shape[:2]
    shift = jax.random.uniform(shift_key, (2,), minval=-SHIFT_FRACTION, maxval=SHIFT_FRACTION)
    shift = shift * jnp.array([height, width])
    rows, cols = jnp.meshgrid(
        jnp.arange(height, dtype=jnp.float32), jnp.arange(width, dtype=jnp.float32), indexing="ij"
    )
    centre_row, centre_col = (height - 1) / 2, (width - 1) / 2
    r, c = rows - centre_row, cols - centre_col
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    # Inverse map: where in the input each output pixel comes from.
    source = [
        cos * r - sin * c + centre_row - shift[0],
        sin * r + cos * c + centre_col - shift[1],
    ]
    # order=0: Keras 1 calls scipy's affine_transform with nearest-neighbour sampling.
    moved = jnp.stack(
        [
            map_coordinates(image[..., ch], source, order=0, mode="nearest")
            for ch in range(image.shape[-1])
        ],
        axis=-1,
    )
    return jnp.where(jax.random.bernoulli(flip_key), moved[:, ::-1], moved)


@jax.jit
def augment(key: PRNGKeyArray, images: UInt8[Array, "n h w c"]) -> Float[Array, "n h w c"]:
    unit = to_unit(images)
    return jax.vmap(augment_image)(jax.random.split(key, unit.shape[0]), unit)
