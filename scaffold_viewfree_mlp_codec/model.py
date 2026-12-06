from scaffold_codec.model import CompressedGaussianModel
from scaffold_viewfree_mlp.attributes import expand_gaussians, make_attribute_heads


class CompressedScaffoldViewFreeMLP(CompressedGaussianModel):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.mlp_opacity, self.mlp_cov, self.mlp_color = make_attribute_heads(cfg.anchor_feat_channels, cfg.n_offsets)

    def update_learning_rate(self, iteration, rd_iteration):
        super().update_learning_rate(iteration, rd_iteration)
        first_step = self.train_cfg.offset_mask_prune_iterations[-1] + 1
        if iteration > first_step:
            progress = (iteration - first_step) / (self.train_cfg.iterations - first_step)
            factor = self.train_cfg.post_prune_attr_lr_final_factor ** progress
            for group in self.optimizer.param_groups:
                if group["name"] in ("feat", "offset", "position_scaling", "gaussian_scaling"):
                    group["lr"] *= factor

    def expand(self, anchors, attrs=None):
        if attrs is None:
            attrs = self.raw_attrs()
        feat, offsets, log_position_scaling, log_gaussian_scaling = (x[anchors] for x in attrs)
        xyz, mask = self.anchor[anchors], self.offset_mask()[anchors]
        return expand_gaussians(self, xyz, feat, offsets, log_position_scaling.exp(),
                                log_gaussian_scaling.exp(), mask, self.training)
