from scaffold_codec.config import load_config as load_codec_config
from scaffold_viewfree_mlp.config import disable_distance_inputs


def load_config(path, overrides=()):
    cfg = load_codec_config(path, overrides)
    disable_distance_inputs(cfg.model)
    return cfg
