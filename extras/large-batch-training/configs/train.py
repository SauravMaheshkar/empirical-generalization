from ml_collections import ConfigDict

from runs import train_config


def get_config() -> ConfigDict:
    return train_config()
