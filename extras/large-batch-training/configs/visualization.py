from ml_collections import ConfigDict

from runs import train_config

SELECTORS = {
    "generalization": ("small", "large"),
    "sharpness": ("small", "large"),
    "remedy": ("small", "large"),
    "training-curves": ("small", "large"),
    "interpolation": ("small", "large"),
    "batch-sweep": ("runs",),
    "warm-start": ("source", "runs"),
    "sharpness-vs-loss": ("small", "large"),
}
SETTINGS: dict[str, dict[str, object]] = {
    "sharpness": {"space": "full"},
    "sharpness-vs-loss": {"stride": 1},
}


def get_config(figure: str) -> ConfigDict:
    if figure not in SELECTORS:
        raise ValueError(f"unknown figure {figure!r}; one of {sorted(SELECTORS)}")
    config = ConfigDict({"figure": figure, **SETTINGS.get(figure, {})})
    for selector in SELECTORS[figure]:
        config[selector] = train_config()
    return config
