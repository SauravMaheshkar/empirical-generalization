from ml_collections import ConfigDict, config_dict


def get_config() -> ConfigDict:
    config = ConfigDict()

    config.project = "large-batch-training"
    config.space_id = "SauravMaheshkar/large-batch-training-trackio"

    config.model_name = config_dict.placeholder(str)
    config.model_config = ConfigDict({"bn_epsilon": 1e-3})
    config.dataset = config_dict.placeholder(str)
    config.batch_size = config_dict.placeholder(int)
    config.seed = 0

    config.epochs = config_dict.placeholder(int)
    config.patience = 10
    config.optimizer = "adam"
    config.learning_rate = 1e-3
    config.proximal = False
    config.proximal_steps = 3
    config.proximal_weight = 1e-3
    config.augment = False

    # The paper's Keras ImageDataGenerator(rotation_range=10, width_shift_range=0.2,
    # height_shift_range=0.2, horizontal_flip=True), fill_mode="nearest".
    config.augment_config = ConfigDict({"rotation_degrees": 10.0, "shift_fraction": 0.2})
    config.keep_iterates = False
    config.warm_start_run = config_dict.placeholder(str)
    config.warm_start_epoch = config_dict.placeholder(int)

    # BatchNorm normalises per chunk, so the chunk size is part of what the loss means. 5000
    # divides every dataset: 60000, 50000, 10000.
    config.eval_chunk = 5000

    # Sharpness (Metric 2.1) of the final weights at each epsilon in each space, as in the
    # paper's Tables 3 and 4. sharpness_every=k also measures every k-th epoch, for the
    # sharpness-along-training figure; each measurement costs about 15 passes over the data.
    config.sharpness_epsilons = (1e-3, 5e-4)
    config.sharpness_spaces = ("full", "random")
    config.sharpness_every = 0

    return config
