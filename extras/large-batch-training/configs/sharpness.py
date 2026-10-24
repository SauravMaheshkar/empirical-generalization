from ml_collections import ConfigDict, config_dict

from runs import train_config


def get_config() -> ConfigDict:
    config = ConfigDict()
    config.train = train_config()
    config.epsilon = 1e-3
    config.space = "full"
    config.iterate = config_dict.placeholder(int)
    return config
