from ml_collections import ConfigDict

from configs import common


def get_config() -> ConfigDict:
    config = common.get_config()
    config.model_name = "vgg"

    # (filters, convolutions, dropout rate) per stack, from the reference code's
    # `network_zoo.deepnet`.
    config.model_config.stacks = (
        (64, 2, 0.3),
        (128, 2, 0.4),
        (256, 3, 0.4),
        (512, 3, 0.4),
        (512, 3, 0.4),
    )

    return config
