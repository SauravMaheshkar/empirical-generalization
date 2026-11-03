import functools
import io
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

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

Images = UInt8[np.ndarray, "n h w c"]
Labels = Int32[np.ndarray, " n"]
Batch = tuple[Images, Labels]


DATASETS = {
    "mnist": ("ylecun/mnist", "image", "label"),
    "cifar10": ("uoft-cs/cifar10", "img", "label"),
    "cifar100": ("uoft-cs/cifar100", "img", "fine_label"),
}
NUM_CLASSES = {"mnist": 10, "cifar10": 10, "cifar100": 100}


@dataclass(frozen=True)
class Dataset:
    images: Images
    labels: Labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[UInt8[np.ndarray, "h w c"], np.int32]:
        return self.images[index], self.labels[index]


@functools.cache
def load(name: str) -> tuple[Dataset, Dataset]:
    repo, image, label = DATASETS[name]
    root = Path(snapshot_download(repo, repo_type="dataset", allow_patterns="*.parquet"))
    splits = []
    for split in ("train", "test"):
        files = sorted(root.glob(f"*/{split}-*.parquet"))
        if not files:
            raise FileNotFoundError(f"{root} has no {split} parquet")
        table = pa.concat_tables(pq.read_table(f, columns=[image, label]) for f in files)
        pngs = table.column(image).combine_chunks().field("bytes").to_pylist()
        images = np.stack([np.asarray(Image.open(io.BytesIO(png))) for png in pngs])
        if images.ndim == 3:
            images = images[..., None]  # greyscale PNGs decode without one
        splits.append(Dataset(images, table.column(label).to_numpy().astype(np.int32)))
    train_dataset, test_dataset = splits
    return train_dataset, test_dataset


def epoch(dataset: Dataset, batch_size: int, seed: int, index: int) -> Iterator[Batch]:
    n = len(dataset)
    stream = grain.MapDataset.source(dataset).shuffle(seed=seed).repeat()
    return iter(stream[index * n : (index + 1) * n].batch(batch_size, drop_remainder=True))


# Equal sizes: BN statistics are per chunk.
def chunks(dataset: Dataset, size: int) -> Iterator[Batch]:
    if len(dataset) % size:
        raise ValueError(f"a dataset of {len(dataset)} examples is not a multiple of {size}")
    return iter(grain.MapDataset.source(dataset).batch(size))


def to_unit(images: UInt8[Array, "*b h w c"]) -> Float[Array, "*b h w c"]:
    return images.astype(jnp.float32) / 255.0


def augment_image(
    key: PRNGKeyArray, image: Float[Array, "h w c"], rotation_degrees: float, shift_fraction: float
) -> Float[Array, "h w c"]:
    rotation_key, shift_key, flip_key = jax.random.split(key, 3)
    degrees = jax.random.uniform(
        rotation_key, (), minval=-rotation_degrees, maxval=rotation_degrees
    )
    angle = jnp.deg2rad(degrees)
    height, width = image.shape[:2]
    shift = jax.random.uniform(shift_key, (2,), minval=-shift_fraction, maxval=shift_fraction)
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
def augment_batch(
    key: PRNGKeyArray,
    images: UInt8[Array, "n h w c"],
    rotation_degrees: float,
    shift_fraction: float,
) -> Float[Array, "n h w c"]:
    unit = to_unit(images)
    keys = jax.random.split(key, unit.shape[0])
    return jax.vmap(augment_image, in_axes=(0, 0, None, None))(
        keys, unit, rotation_degrees, shift_fraction
    )
