import contextlib
import hashlib
import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Literal

Kind = Literal["train", "sharpness", "interpolation"]
Config = dict[str, object]

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path(os.environ.get("ARTIFACTS", ROOT / "artifacts"))
FIGURES = ARTIFACTS / "figures"
# trackio reads TRACKIO_DIR once, at import.
os.environ["TRACKIO_DIR"] = str(ARTIFACTS / "trackio")

import trackio  # noqa: E402

PROJECT = "large-batch-training"


def directory(kind: Kind, name: str) -> Path:
    return ARTIFACTS / kind / name


def unit_id(config: Config) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def stored_config(kind: Kind, name: str) -> Config:
    path = directory(kind, name) / "config.json"
    if not path.exists():
        raise LookupError(f"no finished {kind} unit named {name}")
    return json.loads(path.read_text())


def execute(kind: Kind, config: Config, work: Callable[[Path], None]) -> str:
    config = json.loads(json.dumps(config))
    name = unit_id(config)
    folder = directory(kind, name)
    if (folder / "config.json").exists():
        return name
    # A folder without its config.json is an attempt killed before finishing, and so is any
    # trackio run of the same name; without deleting it every rerun adds a same-named run.
    # trackio raises ValueError for a project that has no runs yet.
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    with contextlib.suppress(ValueError):
        for previous in trackio.Api().runs(PROJECT):
            if previous.name == name:
                previous.delete()
    trackio.init(project=PROJECT, name=name, group=kind, config=config, embed=False)
    try:
        work(folder)
    finally:
        trackio.finish()
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    return name


def log(metrics: dict[str, float | int], step: int | None = None) -> None:
    trackio.log(metrics, step=step)
