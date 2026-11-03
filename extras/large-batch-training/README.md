Reproducibility study of Keskar et al., *On Large-Batch Training for Deep Learning:
Generalization Gap and Sharp Minima* (ICLR 2017,
[arXiv:1609.04836](https://arxiv.org/abs/1609.04836)), in JAX. 

* [original code](https://github.com/keskarnitish/large-batch-training)

## Scripts

From this folder, in one bash shell. `train.py` prints its run's name; `--config.<field>` overrides any field in `configs/common.py`.

```sh
# setup, once
uv sync && uv run hf auth login

# shared by everything below; set MODEL/DATA/CONFIG/LARGE per setup
# (mlp mnist 6000; convnet or vgg on cifar10/cifar100 5000; vgg uses CONFIG=configs/vgg.py)
MODEL=mlp DATA=mnist CONFIG=configs/common.py LARGE=6000
train() { uv run scripts/train.py --config=$CONFIG --config.model_name=$MODEL --config.dataset=$DATA "$@" | tail -1; }
DRAW="uv run scripts/visualization.py"
names() { local IFS=,; echo "$*"; }

# generalization gap: 5 seeds per batch size, fills the generalization and sharpness tables
SMALL=() BIG=()
for s in {0..4}; do
  SMALL+=($(train --config.batch_size=256 --config.seed=$s))
  BIG+=($(train --config.batch_size=$LARGE --config.seed=$s))
done
$DRAW --figure=results --runs=$(names ${SMALL[@]} ${BIG[@]})

# training curves of one seed
$DRAW --figure=training-curves --runs=${SMALL[0]},${BIG[0]}

# loss along the line and arc between one seed's two solutions
$DRAW --figure=interpolation --runs=${SMALL[0]},${BIG[0]}

# remedy, data augmentation (CIFAR only): fills the augmentation table
AUG_SMALL=() AUG_BIG=()
for s in {0..4}; do
  AUG_SMALL+=($(train --config.batch_size=256 --config.seed=$s --config.augment))
  AUG_BIG+=($(train --config.batch_size=$LARGE --config.seed=$s --config.augment))
done
$DRAW --figure=results --runs=$(names ${AUG_SMALL[@]} ${AUG_BIG[@]})

# remedy, proximal large batches against the plain small ones: fills the proximal table
PROX=()
for s in {0..4}; do
  PROX+=($(train --config.batch_size=$LARGE --config.seed=$s --config.proximal))
done
$DRAW --figure=results --runs=$(names ${SMALL[@]} ${PROX[@]})

# the figures below train exactly 100 epochs and plot full-space sharpness only
FIXED="--config.epochs=100 --config.sharpness_spaces=('full',)"

# batch-size sweep, convnet on cifar10
MODEL=convnet DATA=cifar10 SWEEP=()
for b in 128 256 512 1000 2000 3000 4000 5000; do
  SWEEP+=($(train --config.batch_size=$b $FIXED))
done
$DRAW --figure=batch-sweep --runs=$(names ${SWEEP[@]})

# warm starts: large batch from each of the first 100 small-batch epochs
SOURCE=$(train --config.batch_size=256 $FIXED --config.keep_iterates)
WARM=()
for e in {1..100}; do
  WARM+=($(train --config.batch_size=5000 $FIXED \
      --config.warm_start_run=$SOURCE --config.warm_start_epoch=$e))
done
$DRAW --figure=warm-start --runs=$(names ${WARM[@]})

# full-space sharpness against training loss at every epoch
SMALL_TRACE=$(train --config.batch_size=256 $FIXED --config.sharpness_every=1)
LARGE_TRACE=$(train --config.batch_size=5000 $FIXED --config.sharpness_every=1)
$DRAW --figure=sharpness-vs-loss --runs=$SMALL_TRACE,$LARGE_TRACE
```

## Results

The paper's numbers beside ours, mean ± std over 5 seeds. `--figure=results` fills the "ours" cells.

### Generalization gap

Accuracy (%) at the end of training, and the distance from the initial weights. The paper reports no distances, only that the small-batch runs travel 3 to 10 times further.

<!-- results: generalization -->
| model | dataset | batch | train, paper | train, ours | test, paper | test, ours | distance, ours |
|---|---|---|---|---|---|---|---|
| `mlp` | `mnist` | small | 99.66 ± 0.05 | TBD | 98.03 ± 0.07 | TBD | TBD |
| `mlp` | `mnist` | large | 99.92 ± 0.01 | TBD | 97.81 ± 0.07 | TBD | TBD |
| `convnet` | `cifar10` | small | 99.89 ± 0.02 | TBD | 80.04 ± 0.12 | TBD | TBD |
| `convnet` | `cifar10` | large | 99.66 ± 0.2 | TBD | 77.26 ± 0.42 | TBD | TBD |
| `vgg` | `cifar10` | small | 99.99 ± 0.04 | TBD | 89.24 ± 0.12 | TBD | TBD |
| `vgg` | `cifar10` | large | 99.99 ± 0.01 | TBD | 87.26 ± 0.07 | TBD | TBD |
| `convnet` | `cifar100` | small | 99.56 ± 0.44 | TBD | 49.58 ± 0.39 | TBD | TBD |
| `convnet` | `cifar100` | large | 99.88 ± 0.30 | TBD | 46.45 ± 0.43 | TBD | TBD |
| `vgg` | `cifar100` | small | 99.10 ± 1.23 | TBD | 63.08 ± 0.5 | TBD | TBD |
| `vgg` | `cifar100` | large | 99.57 ± 1.84 | TBD | 57.81 ± 0.17 | TBD | TBD |

### Sharpness, full space

<!-- results: sharpness-full -->
| model | dataset | batch | ε=1e-3, paper | ε=1e-3, ours | ε=5e-4, paper | ε=5e-4, ours |
|---|---|---|---|---|---|---|
| `mlp` | `mnist` | small | 1.23 ± 0.83 | TBD | 0.61 ± 0.27 | TBD |
| `mlp` | `mnist` | large | 205.14 ± 69.52 | TBD | 42.90 ± 17.14 | TBD |
| `convnet` | `cifar10` | small | 28.58 ± 3.13 | TBD | 7.08 ± 0.88 | TBD |
| `convnet` | `cifar10` | large | 707.23 ± 43.04 | TBD | 227.31 ± 23.23 | TBD |
| `vgg` | `cifar10` | small | 8.68 ± 1.32 | TBD | 2.07 ± 0.86 | TBD |
| `vgg` | `cifar10` | large | 925.32 ± 38.29 | TBD | 175.31 ± 18.28 | TBD |
| `convnet` | `cifar100` | small | 29.85 ± 5.98 | TBD | 8.56 ± 0.99 | TBD |
| `convnet` | `cifar100` | large | 258.75 ± 8.96 | TBD | 105.11 ± 13.22 | TBD |
| `vgg` | `cifar100` | small | 12.83 ± 3.84 | TBD | 4.07 ± 0.87 | TBD |
| `vgg` | `cifar100` | large | 421.84 ± 36.97 | TBD | 109.35 ± 16.57 | TBD |

### Sharpness, random 100-dimensional subspace

<!-- results: sharpness-random -->
| model | dataset | batch | ε=1e-3, paper | ε=1e-3, ours | ε=5e-4, paper | ε=5e-4, ours |
|---|---|---|---|---|---|---|
| `mlp` | `mnist` | small | 0.11 ± 0.00 | TBD | 0.05 ± 0.00 | TBD |
| `mlp` | `mnist` | large | 9.22 ± 0.56 | TBD | 9.17 ± 0.14 | TBD |
| `convnet` | `cifar10` | small | 2.18 ± 0.23 | TBD | 0.71 ± 0.15 | TBD |
| `convnet` | `cifar10` | large | 137.25 ± 21.60 | TBD | 29.50 ± 7.48 | TBD |
| `vgg` | `cifar10` | small | 0.95 ± 0.34 | TBD | 0.31 ± 0.08 | TBD |
| `vgg` | `cifar10` | large | 25.09 ± 2.61 | TBD | 5.82 ± 0.52 | TBD |
| `convnet` | `cifar100` | small | 17.02 ± 2.20 | TBD | 4.03 ± 1.45 | TBD |
| `convnet` | `cifar100` | large | 236.03 ± 31.26 | TBD | 86.96 ± 27.39 | TBD |
| `vgg` | `cifar100` | small | 6.05 ± 1.13 | TBD | 1.89 ± 0.33 | TBD |
| `vgg` | `cifar100` | large | 72.99 ± 10.96 | TBD | 19.85 ± 4.12 | TBD |

### Remedy: data augmentation

Both batch sizes train with `--config.augment`. The paper reports sharpness for the large batch only.

<!-- results: augmentation -->
| model | dataset | batch | test, paper | test, ours | ε=1e-3 sharpness, paper | ε=1e-3 sharpness, ours | ε=5e-4 sharpness, paper | ε=5e-4 sharpness, ours |
|---|---|---|---|---|---|---|---|---|
| `convnet` | `cifar10` | small | 83.63 ± 0.14 | TBD |  |  |  |  |
| `convnet` | `cifar10` | large | 82.50 ± 0.67 | TBD | 231.77 ± 30.50 | TBD | 45.89 ± 3.83 | TBD |
| `vgg` | `cifar10` | small | 89.82 ± 0.12 | TBD |  |  |  |  |
| `vgg` | `cifar10` | large | 90.26 ± 1.15 | TBD | 468.65 ± 47.86 | TBD | 105.22 ± 19.57 | TBD |
| `convnet` | `cifar100` | small | 54.55 ± 0.44 | TBD |  |  |  |  |
| `convnet` | `cifar100` | large | 53.03 ± 0.33 | TBD | 103.68 ± 11.93 | TBD | 37.67 ± 3.46 | TBD |
| `vgg` | `cifar100` | small | 63.05 ± 0.5 | TBD |  |  |  |  |
| `vgg` | `cifar100` | large | 65.88 ± 0.13 | TBD | 271.06 ± 29.69 | TBD | 45.31 ± 5.93 | TBD |

### Remedy: proximal steps

Plain small-batch runs against `--config.proximal` large-batch runs. The paper reports sharpness for the large batch only.

<!-- results: proximal -->
| model | dataset | batch | test, paper | test, ours | ε=1e-3 sharpness, paper | ε=1e-3 sharpness, ours | ε=5e-4 sharpness, paper | ε=5e-4 sharpness, ours |
|---|---|---|---|---|---|---|---|---|
| `mlp` | `mnist` | small | 98.03 ± 0.07 | TBD |  |  |  |  |
| `mlp` | `mnist` | large | 98.12 ± 0.01 | TBD | 232.25 ± 63.81 | TBD | 46.02 ± 12.58 | TBD |
| `convnet` | `cifar10` | small | 80.04 ± 0.12 | TBD |  |  |  |  |
| `convnet` | `cifar10` | large | 78.41 ± 0.22 | TBD | 520.34 ± 34.91 | TBD | 171.19 ± 15.13 | TBD |
| `vgg` | `cifar10` | small | 89.24 ± 0.05 | TBD |  |  |  |  |
| `vgg` | `cifar10` | large | 88.495 ± 0.63 | TBD | 632.01 ± 208.01 | TBD | 108.88 ± 47.36 | TBD |
| `convnet` | `cifar100` | small | 49.58 ± 0.39 | TBD |  |  |  |  |
| `convnet` | `cifar100` | large | 45.98 ± 0.54 | TBD | 337.92 ± 33.09 | TBD | 110.69 ± 3.88 | TBD |
| `vgg` | `cifar100` | small | 63.08 ± 0.10 | TBD |  |  |  |  |
| `vgg` | `cifar100` | large | 62.51 ± 0.67 | TBD | 354.94 ± 20.23 | TBD | 68.76 ± 16.29 | TBD |

## References

```bibtex
@misc{keskar2017largebatchtrainingdeeplearning,
      title={On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima}, 
      author={Nitish Shirish Keskar and Dheevatsa Mudigere and Jorge Nocedal and Mikhail Smelyanskiy and Ping Tak Peter Tang},
      year={2017},
      eprint={1609.04836},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/1609.04836}, 
}
```
