from scaffold.config import load_config as load_scaffold_config


def disable_distance_inputs(cfg):
    if cfg.add_opacity_dist or cfg.add_cov_dist or cfg.add_color_dist:
        print("Warning: view-independent MLPs do not use camera distance. "
              "Setting add_opacity_dist, add_cov_dist, and add_color_dist to False.")
        cfg.add_opacity_dist = cfg.add_cov_dist = cfg.add_color_dist = False


def load_config(path, overrides=()):
    cfg = load_scaffold_config(path, overrides)
    disable_distance_inputs(cfg.model)
    return cfg
