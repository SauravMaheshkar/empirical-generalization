# AGENTS.md: large-batch-training

Recreates Keskar et al., *On Large-Batch Training for Deep Learning* (ICLR 2017,
arXiv:1609.04836) in JAX: the essence, not a pedantic copy. Reference code:
github.com/keskarnitish/large-batch-training (Keras 1 `network_zoo.py`,
`plot_parametric_plot.py`). README.md describes the project and holds every run recipe.

## Scope

This folder is its own uv project. Never import from, or edit, anything outside it.

## Names

- Plain names, never the paper's shorthand: networks are `mlp-mnist`, `convnet-cifar10`,
  `vgg-cifar100`..., batches are "small" and "large", the training loss is "the loss".
- Paper numbering belongs only in README.md's "Against the paper" table, and the paper's
  reported numbers only in its Results tables. Neither goes in code.

## Commands (run from this folder)

    uv sync
    uv run ruff check . && uv run ruff format .

## Conventions

- Networks are equinox modules written the documented way: `MLP`, `ConvNet` and `VGG`
  act on one example, are built with `eqx.nn.make_with_state`, and run batched through
  `networks.forward`, a `jax.vmap` with `axis_name="batch"` that `eqx.nn.BatchNorm`
  reduces over. `forward(..., key=None)` evaluates under `eqx.nn.inference_mode`. Train
  with `eqx.filter_jit`/`eqx.filter_grad`, hand optax `eqx.filter(model,
  eqx.is_inexact_array)`, and use `eqx.partition`/`eqx.combine` wherever a flat weight
  vector is needed.
- optax for Adam, grain for data, scipy for L-BFGS-B, matplotlib's object API (`Figure`,
  never pyplot).
- Only `tracking.py` imports trackio, and trackio only logs a unit's scalar metrics;
  figures and tables are files and stdout. It sets `TRACKIO_DIR` to `artifacts/trackio`
  before the import; `ARTIFACTS` moves the whole tree.
- A script is one unit of work: a frozen config dataclass, `run(config) -> id` built on
  `tracking.execute`, and a `main(config: ConfigDict)` that builds the dataclass. Defaults
  live only in `configs/<script>.py` (ml_collections); the training fields once, in
  `runs.train_config()`, which every config that selects training runs reuses.
- Define the `--config` flag under `__main__`: absl flags are global, so a module defining
  one at import breaks every importer.
- Orchestration (seeds, sweeps, which table needs which units) lives in README.md's
  recipes, not in code.
- A unit's id is `tracking.unit_id(config)`, a hash of its config, and its results are
  files in `artifacts/<kind>/<id>/`. Never name units by hand: the config is the metadata.
- Training runs are picked by selectors (a training config with defaults for unset
  fields): `runs.run_id` for exactly one, `runs.select(fields, vary)` for every finished
  run that differs only in `vary`.
- `runs.py` alone writes and reads a training run's folder (`runs.write`, `runs.load_*`);
  a run's per-epoch record is the typed `History`, read from `history.json`.
  `sharpness.read` and `interpolation.tables` own theirs.

## Invariants

- BatchNorm always normalises with batch statistics, as Keras 1 `mode=2` did: every call
  passes `inference=False`, so the running statistics in `eqx.nn.State` are never read and
  the loss depends only on the trainable weights. Checkpoints store the weights alone.
- The loss is defined once (`networks.evaluate`, `networks.value_and_grad`): mean
  cross-entropy, dropout off, examples in dataset order, BN statistics per chunk of 5000.
  Splits must be multiples of 5000.
- Large batches are exact. Never add gradient accumulation or ghost batch norm. A network
  whose large batch doesn't fit is deferred instead.
- Small- and large-batch runs of one seed start from the same initial weights,
  `seed_keys(seed).init`; training noise and the random subspace draw from the seed's
  other two streams.
- A unit is done when its folder has `config.json`, written last by `tracking.execute`.
  A folder without `config.json`, and any trackio run of the same id, is a dead attempt
  and is deleted when the unit reruns.

## Verification

No committed tests, by decision. Run the affected script on a subset with a scratch
artifacts tree, passing the same two fields to every selector
(`--config.train.max_epochs=2 ...`):

    ARTIFACTS=<scratch dir> uv run src/train.py --config.network=mlp-mnist \
        --config.batch_size=256 --config.max_epochs=2 --config.train_subset=5000

## Execution

- Run experiments one at a time, never in parallel.
- Ask the user before starting anything expected to run longer than 5 minutes.
- When an experiment finishes, fill in its "ours" cells in README.md's Results tables.
