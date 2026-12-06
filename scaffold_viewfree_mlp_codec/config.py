from dataclasses import dataclass

from scaffold_codec.config import ExperimentConfig, TrainConfig
from scaffold_viewfree_mlp.config import disable_distance_inputs


@dataclass
class ViewFreeMLPTrainConfig(TrainConfig):
    post_prune_attr_lr_final_factor: float = 1.0


def load_config(path, overrides=()):
    cfg = ExperimentConfig(train=ViewFreeMLPTrainConfig())
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    disable_distance_inputs(cfg.model)
    return cfg
