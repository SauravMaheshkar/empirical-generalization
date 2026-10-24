from ml_collections import ConfigDict

from runs import train_config


def get_config() -> ConfigDict:
    return ConfigDict({"small": train_config(), "large": train_config()})
