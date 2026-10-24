# Large-batch training

Does training with large batches find sharper minima that generalize worse? This
recreates the experiments of Keskar et al., *On Large-Batch Training for Deep Learning:
Generalization Gap and Sharp Minima* (ICLR 2017,
[arXiv:1609.04836](https://arxiv.org/abs/1609.04836)), in JAX. Everything trains from
scratch: the [reference repo](https://github.com/keskarnitish/large-batch-training)
publishes no weights.

## Scripts

Four scripts, each doing one unit of work. Each reads an
[ml_collections](https://github.com/google/ml_collections) config from `configs/`, and any
field can be overridden with `--config.<field>=<value>`. The training fields and their
defaults are in `runs.train_config()`.

| Script | Unit |
|---|---|
| `src/train.py` | one training run, with any optax optimizer by name |
| `src/sharpness.py` | the sharpness of one run's weights |
| `src/interpolation.py` | loss and accuracy between two runs' weights |
| `src/visualization.py` | one table or figure, from finished runs |

Networks: `mlp-mnist`, `convnet-cifar10`, `convnet-cifar100`, `vgg-cifar10`,
`vgg-cifar100`.

A unit's id is a hash of its config, e.g. `artifacts/train/3f9a1c07b2e4/`, and the script
prints it. Rerunning a finished config is a no-op, and changing any field makes a new
unit, so any command can be killed and rerun. The config is the unit's metadata: it is in
the folder's `config.json` and on its trackio run.

Sharpness, interpolation and the figures pick training runs by that metadata, with a
selector: `--config.train.<field>=<value>` for sharpness, `--config.small.`/`.large.` for
pairs, `--config.runs.`/`.source.` for the sweeps. A field left out takes its training
default, so a selector names exactly one run. A figure that aggregates leaves one field
free: the seed for the tables, the batch size for the sweep, the warm-start epoch for the
warm starts.

Everything a run produces lives under `artifacts/`, never in git. Copy the folder to move
results to another machine.

    artifacts/
      trackio/              trackio's per-epoch and sharpness metrics
      figures/              PNGs
      train/<id>/           config.json, start.eqx, final.eqx, iterate-<e>.eqx, history.json
      sharpness/<id>/       config.json, result.json
      interpolation/<id>/   config.json, linear.npy, curvilinear.npy

A unit's `config.json` is written last, so a folder without one is a killed attempt and is
redone. Weights are equinox's own format (`eqx.tree_serialise_leaves`). Per-epoch metrics
go to a local [trackio](https://github.com/gradio-app/trackio) dashboard, which can be
published as a static Hugging Face Space (it has to be public, and carries the metrics
only).

<details>
<summary>Setup, a first run and the dashboard</summary>

From this folder. `JAX_MPS_ASYNC_DISPATCH=1` in the shell is faster on Apple Silicon.

```sh
uv sync
uv run src/train.py --config.network=mlp-mnist --config.batch_size=256
uv run src/train.py --config.network=mlp-mnist --config.batch_size=256 \
    --config.optimizer=sgd --config.learning_rate=0.1
TRACKIO_DIR=artifacts/trackio uv run trackio show --project large-batch-training
TRACKIO_DIR=artifacts/trackio uv run trackio sync --project large-batch-training \
    --space-id <user>/<space> --sdk static
```

</details>

## Experiments

The recipes run in order: later ones reuse earlier runs. The small batch is always 256 and
the large batch 10% of the training set, 6000 for `mlp-mnist` and 5000 for the CIFAR
networks. Every recipe assumes these shell variables:

<details>
<summary>Shell variables</summary>

```sh
NET=mlp-mnist LARGE=6000
TRAIN="uv run src/train.py --config.network=$NET"
SHARPNESS="uv run src/sharpness.py --config.train.network=$NET"
DRAW="uv run src/visualization.py --config=configs/visualization.py"
PAIR="--config.small.network=$NET --config.small.batch_size=256 \
  --config.large.network=$NET --config.large.batch_size=$LARGE"
```

</details>

### Generalization gap

Five seeds; the small- and large-batch runs of a seed start from the same initial
weights. The table also compares how far each travelled from them.

<details>
<summary>Commands</summary>

```sh
for s in {0..4}; do
  $TRAIN --config.batch_size=256 --config.seed=$s
  $TRAIN --config.batch_size=$LARGE --config.seed=$s
done
$DRAW:generalization $PAIR
$DRAW:training-curves $PAIR
```

</details>

### Sharpness

In the full weight space and in a random 100-dimensional subspace, for every run of the
generalization gap.

<details>
<summary>Commands</summary>

```sh
for s in {0..4}; do for b in 256 $LARGE; do for eps in 1e-3 5e-4; do
  for space in full random; do
    $SHARPNESS --config.train.batch_size=$b --config.train.seed=$s \
        --config.epsilon=$eps --config.space=$space
  done
done; done; done
for space in full random; do $DRAW:sharpness --config.space=$space $PAIR; done
```

</details>

### Interpolation

Loss along the line and the arc between one seed's two solutions.

<details>
<summary>Commands</summary>

```sh
uv run src/interpolation.py $PAIR
$DRAW:interpolation $PAIR
```

</details>

### Remedy: data augmentation

Both batch sizes train on augmented data (CIFAR networks only), and the large-batch runs
get their sharpness measured.

<details>
<summary>Commands</summary>

```sh
for s in {0..4}; do
  $TRAIN --config.batch_size=256 --config.seed=$s --config.augment
  $TRAIN --config.batch_size=$LARGE --config.seed=$s --config.augment
  for eps in 1e-3 5e-4; do
    $SHARPNESS --config.train.batch_size=$LARGE --config.train.seed=$s \
        --config.train.augment=True --config.epsilon=$eps
  done
done
$DRAW:remedy $PAIR --config.small.augment=True --config.large.augment=True
```

</details>

### Remedy: proximal training

Each large batch gets `proximal_steps` (3) optimizer steps on its loss plus
`proximal_weight` (1e-3) / 2 times the squared distance back to the weights it started
from. Either can be varied with `--config.proximal_steps` / `--config.proximal_weight`.
The small-batch side reuses the generalization-gap runs.

<details>
<summary>Commands</summary>

```sh
for s in {0..4}; do
  $TRAIN --config.batch_size=$LARGE --config.seed=$s --config.proximal
  for eps in 1e-3 5e-4; do
    $SHARPNESS --config.train.batch_size=$LARGE --config.train.seed=$s \
        --config.train.proximal=True --config.epsilon=$eps
  done
done
$DRAW:remedy $PAIR --config.large.proximal=True
```

</details>

### Batch-size sweep

Exactly 100 epochs at each of eight batch sizes on `convnet-cifar10`, with the sharpness
of each.

<details>
<summary>Commands</summary>

```sh
NET=convnet-cifar10
for b in 128 256 512 1000 2000 3000 4000 5000; do
  $TRAIN --config.batch_size=$b --config.early_stopping=False
  for eps in 1e-3 5e-4; do
    $SHARPNESS --config.train.batch_size=$b --config.train.early_stopping=False \
        --config.epsilon=$eps
  done
done
$DRAW:batch-sweep --config.runs.network=$NET --config.runs.early_stopping=False
```

</details>

### Warm starts

Large-batch training started from each of the first 100 small-batch epochs. Every 10th
epoch, `{10..100..10}`, is a tenth of the cost. `train.py` prints the source run's id,
which the warm-started runs record.

<details>
<summary>Commands</summary>

```sh
SMALL=$($TRAIN --config.batch_size=256 --config.early_stopping=False \
    --config.keep_iterates | tail -1)
WARM="--config.batch_size=5000 --config.early_stopping=False --config.warm_start_run=$SMALL"
for e in {1..100}; do
  $TRAIN $WARM --config.warm_start_epoch=$e
  for eps in 1e-3 5e-4; do
    $SHARPNESS --config.train.batch_size=5000 --config.train.early_stopping=False \
        --config.train.warm_start_run=$SMALL --config.train.warm_start_epoch=$e \
        --config.epsilon=$eps
  done
done
$DRAW:warm-start --config.source.network=$NET --config.source.batch_size=256 \
    --config.source.early_stopping=False --config.source.keep_iterates=True \
    --config.runs.network=$NET --config.runs.batch_size=5000 \
    --config.runs.early_stopping=False
```

</details>

### Sharpness along training

Sharpness against training loss at every epoch of a small- and a large-batch run.
`--config.stride` on the figure draws every k-th epoch if only those were measured.

<details>
<summary>Commands</summary>

```sh
for b in 256 5000; do
  $TRAIN --config.batch_size=$b --config.early_stopping=False --config.keep_iterates
  for e in {1..100}; do for eps in 1e-3 5e-4; do
    $SHARPNESS --config.train.batch_size=$b --config.train.early_stopping=False \
        --config.train.keep_iterates=True --config.iterate=$e --config.epsilon=$eps
  done; done
done
$DRAW:sharpness-vs-loss \
    --config.small.network=$NET --config.small.batch_size=256 \
    --config.small.early_stopping=False --config.small.keep_iterates=True \
    --config.large.network=$NET --config.large.batch_size=5000 \
    --config.large.early_stopping=False --config.large.keep_iterates=True
```

</details>

### Smoke tests

Any recipe runs cheaply on a 5000-example subset for 2 epochs, into a scratch artifacts
tree.

<details>
<summary>Commands</summary>

Prefix each command with `ARTIFACTS=<scratch dir>`, add these fields to every `train.py`
call, and the same fields to every selector (`--config.train.max_epochs=2 ...`):

```sh
--config.max_epochs=2 --config.train_subset=5000
```

</details>

## How it works

- Networks follow the reference code's `network_zoo.py`: an MLP for MNIST, a small
  convnet and a VGG-16 for CIFAR.
- Adam with Keras 1 defaults. Training stops after 10 epochs without a new best training
  loss, at most 100.
- BatchNorm always normalises with the current batch's statistics, as the reference code
  did, so the loss depends only on the weights. "The loss" of a set of weights is the mean
  cross-entropy over a dataset split, in fixed chunks of 5000, dropout off.
- Large batches are exact: no gradient accumulation, no ghost batch norm.
- Sharpness is the largest rise in training loss within a small box around the weights,
  found by 10 iterations of L-BFGS-B, with box sizes 1e-3 and 5e-4.
- Data comes from the authors' own Hub repos (`ylecun/mnist`, `uoft-cs/cifar10`,
  `uoft-cs/cifar100`) at pinned revisions, cached by Hugging Face under `HF_HOME`. The
  original CIFAR host serves about 33KB/s. All three match the original archives exactly.
- The paper's speech network (TIMIT) isn't included: the data is LDC-licensed.

## Cost

Large batches are exact, so memory grows with the large batch, and the VGGs' activations
at 5000 are about 10x the convnet's. The longest recipes are long because of how many
units they run:

| Experiment | Units |
|---|---|
| Batch-size sweep | 8 fixed 100-epoch runs plus 16 sharpness units |
| Warm starts | 100 warm-started 100-epoch large-batch runs plus 200 sharpness units |
| Sharpness along training | 400 sharpness units along two 100-epoch runs |

On jax-mps (Apple Silicon) the CIFAR networks' large batch fails outright: im2col for a
convolution's kernel gradient at 5000 asks Metal for one 8.2GB buffer, over its 4GB cap.

## Results

The paper's numbers beside ours, mean ± std over 5 seeds. Ours are TBD until the runs are done.

### Generalization gap

Accuracy (%) at the end of training. The paper also reports the small-batch runs travelling 3 to 10 times further from their initial weights.

| network | batch | train, paper | train, ours | test, paper | test, ours |
|---|---|---|---|---|---|
| `mlp-mnist` | small | 99.66 ± 0.05 | TBD | 98.03 ± 0.07 | TBD |
| `mlp-mnist` | large | 99.92 ± 0.01 | TBD | 97.81 ± 0.07 | TBD |
| `convnet-cifar10` | small | 99.89 ± 0.02 | TBD | 80.04 ± 0.12 | TBD |
| `convnet-cifar10` | large | 99.66 ± 0.2 | TBD | 77.26 ± 0.42 | TBD |
| `vgg-cifar10` | small | 99.99 ± 0.04 | TBD | 89.24 ± 0.12 | TBD |
| `vgg-cifar10` | large | 99.99 ± 0.01 | TBD | 87.26 ± 0.07 | TBD |
| `convnet-cifar100` | small | 99.56 ± 0.44 | TBD | 49.58 ± 0.39 | TBD |
| `convnet-cifar100` | large | 99.88 ± 0.30 | TBD | 46.45 ± 0.43 | TBD |
| `vgg-cifar100` | small | 99.10 ± 1.23 | TBD | 63.08 ± 0.5 | TBD |
| `vgg-cifar100` | large | 99.57 ± 1.84 | TBD | 57.81 ± 0.17 | TBD |

### Sharpness, full space

| network | batch | ε=1e-3, paper | ε=1e-3, ours | ε=5e-4, paper | ε=5e-4, ours |
|---|---|---|---|---|---|
| `mlp-mnist` | small | 1.23 ± 0.83 | TBD | 0.61 ± 0.27 | TBD |
| `mlp-mnist` | large | 205.14 ± 69.52 | TBD | 42.90 ± 17.14 | TBD |
| `convnet-cifar10` | small | 28.58 ± 3.13 | TBD | 7.08 ± 0.88 | TBD |
| `convnet-cifar10` | large | 707.23 ± 43.04 | TBD | 227.31 ± 23.23 | TBD |
| `vgg-cifar10` | small | 8.68 ± 1.32 | TBD | 2.07 ± 0.86 | TBD |
| `vgg-cifar10` | large | 925.32 ± 38.29 | TBD | 175.31 ± 18.28 | TBD |
| `convnet-cifar100` | small | 29.85 ± 5.98 | TBD | 8.56 ± 0.99 | TBD |
| `convnet-cifar100` | large | 258.75 ± 8.96 | TBD | 105.11 ± 13.22 | TBD |
| `vgg-cifar100` | small | 12.83 ± 3.84 | TBD | 4.07 ± 0.87 | TBD |
| `vgg-cifar100` | large | 421.84 ± 36.97 | TBD | 109.35 ± 16.57 | TBD |

### Sharpness, random 100-dimensional subspace

| network | batch | ε=1e-3, paper | ε=1e-3, ours | ε=5e-4, paper | ε=5e-4, ours |
|---|---|---|---|---|---|
| `mlp-mnist` | small | 0.11 ± 0.00 | TBD | 0.05 ± 0.00 | TBD |
| `mlp-mnist` | large | 9.22 ± 0.56 | TBD | 9.17 ± 0.14 | TBD |
| `convnet-cifar10` | small | 2.18 ± 0.23 | TBD | 0.71 ± 0.15 | TBD |
| `convnet-cifar10` | large | 137.25 ± 21.60 | TBD | 29.50 ± 7.48 | TBD |
| `vgg-cifar10` | small | 0.95 ± 0.34 | TBD | 0.31 ± 0.08 | TBD |
| `vgg-cifar10` | large | 25.09 ± 2.61 | TBD | 5.82 ± 0.52 | TBD |
| `convnet-cifar100` | small | 17.02 ± 2.20 | TBD | 4.03 ± 1.45 | TBD |
| `convnet-cifar100` | large | 236.03 ± 31.26 | TBD | 86.96 ± 27.39 | TBD |
| `vgg-cifar100` | small | 6.05 ± 1.13 | TBD | 1.89 ± 0.33 | TBD |
| `vgg-cifar100` | large | 72.99 ± 10.96 | TBD | 19.85 ± 4.12 | TBD |

### Remedy: data augmentation

Both batch sizes train with `--config.augment`. The paper reports sharpness for the large batch only.

| network | batch | test, paper | test, ours | ε=1e-3 sharpness, paper | ε=1e-3 sharpness, ours | ε=5e-4 sharpness, paper | ε=5e-4 sharpness, ours |
|---|---|---|---|---|---|---|---|
| `convnet-cifar10` | small | 83.63 ± 0.14 | TBD |  |  |  |  |
| `convnet-cifar10` | large | 82.50 ± 0.67 | TBD | 231.77 ± 30.50 | TBD | 45.89 ± 3.83 | TBD |
| `vgg-cifar10` | small | 89.82 ± 0.12 | TBD |  |  |  |  |
| `vgg-cifar10` | large | 90.26 ± 1.15 | TBD | 468.65 ± 47.86 | TBD | 105.22 ± 19.57 | TBD |
| `convnet-cifar100` | small | 54.55 ± 0.44 | TBD |  |  |  |  |
| `convnet-cifar100` | large | 53.03 ± 0.33 | TBD | 103.68 ± 11.93 | TBD | 37.67 ± 3.46 | TBD |
| `vgg-cifar100` | small | 63.05 ± 0.5 | TBD |  |  |  |  |
| `vgg-cifar100` | large | 65.88 ± 0.13 | TBD | 271.06 ± 29.69 | TBD | 45.31 ± 5.93 | TBD |

### Remedy: proximal steps

Plain small-batch runs against `--config.proximal` large-batch runs. The paper reports sharpness for the large batch only.

| network | batch | test, paper | test, ours | ε=1e-3 sharpness, paper | ε=1e-3 sharpness, ours | ε=5e-4 sharpness, paper | ε=5e-4 sharpness, ours |
|---|---|---|---|---|---|---|---|
| `mlp-mnist` | small | 98.03 ± 0.07 | TBD |  |  |  |  |
| `mlp-mnist` | large | 98.12 ± 0.01 | TBD | 232.25 ± 63.81 | TBD | 46.02 ± 12.58 | TBD |
| `convnet-cifar10` | small | 80.04 ± 0.12 | TBD |  |  |  |  |
| `convnet-cifar10` | large | 78.41 ± 0.22 | TBD | 520.34 ± 34.91 | TBD | 171.19 ± 15.13 | TBD |
| `vgg-cifar10` | small | 89.24 ± 0.05 | TBD |  |  |  |  |
| `vgg-cifar10` | large | 88.495 ± 0.63 | TBD | 632.01 ± 208.01 | TBD | 108.88 ± 47.36 | TBD |
| `convnet-cifar100` | small | 49.58 ± 0.39 | TBD |  |  |  |  |
| `convnet-cifar100` | large | 45.98 ± 0.54 | TBD | 337.92 ± 33.09 | TBD | 110.69 ± 3.88 | TBD |
| `vgg-cifar100` | small | 63.08 ± 0.10 | TBD |  |  |  |  |
| `vgg-cifar100` | large | 62.51 ± 0.67 | TBD | 354.94 ± 20.23 | TBD | 68.76 ± 16.29 | TBD |

## Against the paper

| Here | Paper |
|---|---|
| `mlp-mnist`, `convnet-cifar10`, `vgg-cifar10`, `convnet-cifar100`, `vgg-cifar100` | F1, C1, C2, C3, C4 |
| `generalization`, `training-curves` | Table 2, Figure 2 |
| `sharpness --space full` / `random` | Tables 3 / 4 |
| `interpolation` | Figures 3 (linear) and 7 (curvilinear) |
| `batch-sweep`, `warm-start`, `sharpness-vs-loss` | Figures 4, 5, 6 |
| `remedy --remedy augmentation` / `proximal` | Tables 6 / 7 ("conservative training") |
